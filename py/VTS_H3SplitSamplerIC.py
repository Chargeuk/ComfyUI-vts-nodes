"""Split H3 sampler with an optional internal IC upscale/refinement pass."""

import logging
import os
import sys
import time

import comfy.samplers
import folder_paths
import nodes
from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel

_node_dir = os.path.dirname(__file__)
if _node_dir not in sys.path:
    sys.path.append(_node_dir)
_utils = os.path.join(_node_dir, "vtsUtils")
if _utils not in sys.path:
    sys.path.append(_utils)
from vts_latent_nodes import disk_latent_node
from vts_h3_ic import preflight, refine
from vts_h3_ic_time import select_sigmas
from VTS_H3SplitSampler import VTSMiniMaxH3SplitSampler, _av_samples


_ACCEL = ["Published recipe — HyperFlow", "No additional HyperFlow — experimental"]
_SCHEDULE = ["Built-in IC — 3 steps", "Built-in IC — 4 steps", "Custom — SIGMAS input"]


@disk_latent_node(inputs=("latent_image",), outputs=(0,), prefix="Split_Sampler_IC_VTS",
                  separate_output=(1, 0, "Split_Sampler_IC_VTS_Upscaled"))
class VTSMiniMaxH3SplitSamplerIC:
    @classmethod
    def INPUT_TYPES(cls):
        original = VTSMiniMaxH3SplitSampler.INPUT_TYPES()
        required = dict(original["required"])
        required["upscale_and_refine"] = ("BOOLEAN", {"default": False,
            "tooltip": "Run learned latent upscale and IC refinement after the two-stage draft."})
        files = ["None"] + folder_paths.get_filename_list("loras")
        optional = {name: original["optional"][name] for name in ("stage_1_lora_stack", "stage_2_lora_stack")}
        optional.update({
            "clip": ("CLIP", {"tooltip": "H3 Qwen vision/text encoder; required for IC refinement."}),
            "video_vae": ("VAE", {"tooltip": "H3 video VAE used to decode the completed draft for vision conditioning."}),
            "audio_vae": ("VAE", {"tooltip": "Optional H3 audio VAE used to encode silence if the supplied silent latent is too short."}),
            "upscale_model": ("LATENT_UPSCALE_MODEL", {"tooltip": "Learned H3 latent upscaler; required for IC refinement."}),
            "upscale_width": ("INT", {"default": 2560, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32}),
            "upscale_height": ("INT", {"default": 1440, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32}),
            "ic_lora": (files, {"tooltip": "IC adapter in the configured LoRA directory."}),
            "hyperflow_lora": (files, {"tooltip": "HyperFlow adapter used only by the published recipe."}),
            "lms_lora": (files, {"tooltip": "LMS detail adapter in the configured LoRA directory."}),
            "strength_ic": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            "strength_lms": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            "additional_ic_acceleration": (_ACCEL, {"default": _ACCEL[0], "tooltip":
                "Use the published recipe for standard non-Turbo models; it may also be best for Turbo models. "
                "Baked Turbo does not necessarily replace HyperFlow. Compare no additional HyperFlow on your model; "
                "the published option applies both HyperFlow weights and its matching endpoint time handling, "
                "while the experimental option omits both and does not remove baked-in Turbo."}),
            "refinement_sigma_schedule": (_SCHEDULE, {"default": _SCHEDULE[0], "tooltip":
                "Built-in IC schedules use the last 4 or 5 values of the published shift-12 grid, for 3 or 4 Euler steps. "
                "Custom uses the connected SIGMAS only; steps equal its length minus one. IC refinement uses Euler and CFG 1. "
                "Other computable schedules are experimental and may affect quality."}),
            "refine_sigmas": ("SIGMAS", {"tooltip": "Used only when Custom — SIGMAS input is selected."}),
            "refine_seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff}),
            "refine_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional description added to the IC video enhancement instruction."}),
            "silence_path": ("STRING", {"default": "", "tooltip": "Path to the official silent-audio latent safetensors file."}),
            "timestep_source": ("STRING", {"default": "", "tooltip": "Original reference transformer shard directory, index or prepared pack; optional with a matching completed cache."}),
            "timestep_cache": ("STRING", {"default": "", "tooltip": "Prepared timestep cache directory for the HyperFlow recipe."}),
            "canonical_basis_path": ("STRING", {"default": "", "tooltip": "Safetensors file containing the canonical H3 AdaLN table used by LMS curve weights."}),
        })
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("original_latent", "upscaled_latent")
    FUNCTION = "sample"
    CATEGORY = "VTS/sampling"
    DESCRIPTION = "Two-stage H3 sampling with optional IC video-only upscale and refinement."

    def sample(self, model, positive, negative, latent_image, sampler, sigmas, split_step, seed, cfg,
               upscale_and_refine, stage_1_lora_stack=None, stage_2_lora_stack=None, clip=None, video_vae=None,
               upscale_model=None, upscale_width=2560, upscale_height=1440, ic_lora="None", hyperflow_lora="None",
               lms_lora="None", strength_ic=1.0, strength_lms=1.0,
               additional_ic_acceleration=_ACCEL[0], refinement_sigma_schedule=_SCHEDULE[0], refine_sigmas=None,
               refine_seed=-1, refine_prompt="", silence_path="", timestep_source="", timestep_cache="",
               canonical_basis_path="", audio_vae=None):
        started = time.monotonic()
        if upscale_and_refine:
            if upscale_model is None or clip is None or video_vae is None:
                raise ValueError("IC refinement requires an upscaler, CLIP and video VAE")
            if upscale_width <= 0 or upscale_height <= 0 or upscale_width % 32 or upscale_height % 32:
                raise ValueError("IC upscale width and height must be positive multiples of 32 pixels")
            schedule = {_SCHEDULE[0]: "up3", _SCHEDULE[1]: "up4", _SCHEDULE[2]: "custom"}.get(refinement_sigma_schedule)
            if schedule is None:
                raise ValueError(f"Unknown IC sigma schedule {refinement_sigma_schedule!r}")
            if schedule == "custom":
                logging.warning("[VTS IC] Custom sigma schedules have unverified IC quality")
            ic_sigmas = select_sigmas(schedule, refine_sigmas if schedule == "custom" else None)
            preflight(ic_lora, hyperflow_lora, lms_lora, strength_ic, strength_lms,
                      additional_ic_acceleration, silence_path, timestep_source, timestep_cache)
        logging.info("[VTS IC] Starting two-stage draft sampling; switch after step %d", split_step)
        first_pass = VTSMiniMaxH3SplitSampler.sample._vts_latent_original
        original, _ = first_pass(self, model, positive, negative, latent_image, sampler, sigmas, split_step,
                                 seed, cfg, False, stage_1_lora_stack=stage_1_lora_stack,
                                 stage_2_lora_stack=stage_2_lora_stack)
        if not upscale_and_refine:
            logging.info("[VTS IC] Draft complete in %.1fs; IC disabled", time.monotonic() - started)
            return original, None
        logging.info("[VTS IC] Draft complete; applying learned latent upscaler")
        upscaled = MiniMaxH3LatentUpscaleWithModel.execute(upscale_model, original, upscale_width, upscale_height)[0]
        _av_samples(upscaled)
        out = refine(model, original, upscaled, clip, video_vae, ic_lora, hyperflow_lora, lms_lora,
                     strength_ic, strength_lms, additional_ic_acceleration, ic_sigmas,
                     seed if refine_seed == -1 else refine_seed, refine_prompt, silence_path,
                     timestep_source, timestep_cache, canonical_basis_path, audio_vae)
        logging.info("[VTS IC] Draft and refinement complete in %.1fs", time.monotonic() - started)
        return original, out


NODE_CLASS_MAPPINGS = {"VTSMiniMaxH3SplitSamplerIC": VTSMiniMaxH3SplitSamplerIC}
NODE_DISPLAY_NAME_MAPPINGS = {"VTSMiniMaxH3SplitSamplerIC": "Split Sampler IC VTS (MiniMax H3)"}
