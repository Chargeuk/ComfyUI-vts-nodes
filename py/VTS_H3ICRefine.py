"""Refine an existing video and soundtrack using the native H3 IC pipeline."""

from collections.abc import Mapping
import logging
import os
import random
import sys

import torch
import comfy.nested_tensor
import nodes
from comfy_extras.nodes_minimax_h3 import (
    MiniMaxH3LatentUpscaleWithModel, _encode_ref_audio, temporal_shape,
)

_node_dir = os.path.dirname(__file__)
if _node_dir not in sys.path:
    sys.path.append(_node_dir)
_utils = os.path.join(_node_dir, "vtsUtils")
if _utils not in sys.path:
    sys.path.append(_utils)
from vtsUtils import DiskImage
from vts_disk_audio import materialize_audio
from vts_latent_nodes import disk_latent_node
from vts_disk_latent import materialize_latents
from VTS_H3SplitSampler import _av_samples
from VTS_H3SplitSamplerIC import VTSMiniMaxH3SplitSamplerIC, _ACCEL, _SCHEDULE, prepare_ic_options
from vts_h3_ic import AUDIO_MODES, refine
from vts_h3_ic_time import adjustable_sigmas, select_sigmas

_REFERENCE_CHOICES = ["Input images", "Last used images", "Last generated latent images"]


def _load_images(images):
    """Load a padded DiskImage in bounded chunks to avoid a second full clip."""
    if not isinstance(images, DiskImage):
        return images
    count = images.number_of_images
    if not isinstance(count, int) or count < 1 or temporal_shape(count)[0] == count:
        return images.materialize()
    first = images.materialize(0, 1)
    if not isinstance(first, torch.Tensor) or first.ndim != 4 or first.shape[0] != 1 or first.shape[-1] != 3:
        raise ValueError("IC Refine requires nonempty RGB IMAGE frames [frames, height, width, 3]")
    aligned = temporal_shape(count)[0]
    result = first.new_empty((aligned, *first.shape[1:]))
    result[:1].copy_(first)
    for start in range(1, count, 8):
        end = min(start + 8, count)
        chunk = images.materialize(start, end - start)
        if (not isinstance(chunk, torch.Tensor) or chunk.ndim != 4
                or chunk.shape[0] != end - start or tuple(chunk.shape[1:]) != tuple(first.shape[1:])):
            raise ValueError("IC Refine DiskImage frames must have matching RGB dimensions")
        result[start:end].copy_(chunk)
    result[count:].copy_(result[count - 1:count].expand(aligned - count, -1, -1, -1))
    return result


@disk_latent_node(outputs=(0,), prefix="IC_Refine_VTS_Original",
                  separate_output=(1, 0, "IC_Refine_VTS_Refined"))
class VTSMiniMaxH3ICRefine:
    _STAGE_WIDGETS = ("refine_passes", "refine_steps", "refine_start", "refine_reference",
                      "upscale_refine_passes", "upscale_refine_steps", "upscale_refine_start", "upscale_refine_reference")
    VTS_LATENT_WIDGETS_LAST = _STAGE_WIDGETS + ("randomize_pass_seeds",)
    VTS_AUDIO_WIDGETS_LAST = _STAGE_WIDGETS + ("randomize_pass_seeds",)

    @classmethod
    def INPUT_TYPES(cls):
        existing = VTSMiniMaxH3SplitSamplerIC.INPUT_TYPES()["optional"]
        names = ("upscale_model", "upscale_width", "upscale_height", "ic_lora", "hyperflow_lora",
                 "lms_lora", "strength_ic", "strength_lms", "additional_ic_acceleration",
                 "refine_sigmas", "refine_prompt", "silence_path",
                 "timestep_source", "timestep_cache", "canonical_basis_path")
        optional = {name: existing[name] for name in names}
        optional["refine_sigmas"] = ("SIGMAS", {"tooltip": "Optional custom SIGMAS override for the original-size stage; otherwise its steps and start controls are used."})
        optional["refine_seed"] = ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                                           "control_after_generate": True, "tooltip": "Independent IC sampling seed."})
        optional["latent_device_policy"] = (["Original", "CPU", "Specified"], {"default": "Original",
            "tooltip": "Device for returned Tensor latents; DiskLatent keeps its standard storage behavior."})
        optional["latent_device"] = ("STRING", {"default": "cpu", "tooltip": "Target device when device policy is Specified."})
        optional["upscale_refine_sigmas"] = ("SIGMAS", {"tooltip": "Optional custom SIGMAS override for the upscaled stage; otherwise its steps and start controls are used."})
        for prefix, default_passes, label in (("refine", 1, "Original-size"), ("upscale_refine", 0, "Upscaled")):
            optional[prefix + "_passes"] = ("INT", {"default": default_passes, "min": 0, "step": 1,
                "tooltip": f"{label} refinement passes; 0 disables this stage."})
            optional[prefix + "_steps"] = ("INT", {"default": 3, "min": 1, "step": 1,
                "tooltip": f"Model evaluations per {label.lower()} pass, unless custom SIGMAS are connected."})
            optional[prefix + "_start"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider",
                "tooltip": f"Starting position on the raw IC tail for the {label.lower()} schedule; ignored when custom SIGMAS are connected."})
            optional[prefix + "_reference"] = (_REFERENCE_CHOICES, {"default": _REFERENCE_CHOICES[0],
                "tooltip": f"Reference used by every {label.lower()} pass. History carries across stages; before the first pass all choices use input images."})
        optional["randomize_pass_seeds"] = ("BOOLEAN", {"default": False,
            "tooltip": "Use a reproducible unique seed for each refinement pass, starting with refine_seed."})
        return {"required": {
            "model": ("MODEL", {"tooltip": "MiniMax H3 model for the IC refinement pass."}),
            "clip": ("CLIP", {"tooltip": "H3 Qwen vision/text encoder for reference conditioning."}),
            "video_vae": ("VAE", {"tooltip": "H3 video VAE with encoder and decoder."}),
            "audio_vae": ("VAE", {"tooltip": "H3 audio VAE used to encode the supplied soundtrack."}),
            "images": ("IMAGE", {"tooltip": "Ordered video frames at 24 fps. The final frame is repeated as needed to reach the native H3 frame count; original_frame_count allows trimming after decoding. DiskImage is supported."}),
            "audio": ("AUDIO", {"tooltip": "Soundtrack to encode and retain in both outputs. DiskAudio is supported."}),
            "audio_mode": (["Silence", "Input Audio"], {"default": "Silence", "tooltip": "Sampling context only; both outputs retain the supplied encoded audio."}),
        }, "optional": optional}

    RETURN_TYPES = ("LATENT", "LATENT", "INT")
    RETURN_NAMES = ("original_latent", "refined_latent", "original_frame_count")
    OUTPUT_TOOLTIPS = ("Encoded input video and audio before refinement.",
                       "Refined video and the same encoded input audio.",
                       "Number of supplied frames before any padding; use to trim decoded video.")
    FUNCTION = "execute"
    CATEGORY = "VTS/sampling"
    DESCRIPTION = "Encode an existing H3 video and soundtrack, then run IC refinement."

    def execute(self, model, clip, video_vae, audio_vae, images, audio, audio_mode="Silence",
                upscale_model=None, upscale_width=2560, upscale_height=1440, ic_lora="None",
                hyperflow_lora="None", lms_lora="None", strength_ic=1.0, strength_lms=1.0,
                additional_ic_acceleration=_ACCEL[0], refine_sigmas=None, upscale_refine_sigmas=None,
                refine_seed=0, refine_prompt="", silence_path="", timestep_source="", timestep_cache="",
                canonical_basis_path="", latent_device_policy="Original", latent_device="cpu",
                refine_passes=1, refine_steps=3, refine_start=1.0, refine_reference="Input images",
                upscale_refine_passes=0, upscale_refine_steps=3, upscale_refine_start=1.0,
                upscale_refine_reference="Input images", randomize_pass_seeds=False):
        for name, passes in (("refine_passes", refine_passes), ("upscale_refine_passes", upscale_refine_passes)):
            if isinstance(passes, bool) or not isinstance(passes, int) or passes < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if audio_mode not in ("Silence", "Input Audio"):
            raise ValueError(f"Unknown IC audio mode {audio_mode!r}")
        helper_audio_mode = AUDIO_MODES[0 if audio_mode == "Silence" else 1]
        stages = []
        for passes, steps, start, reference, custom in (
                (refine_passes, refine_steps, refine_start, refine_reference, refine_sigmas),
                (upscale_refine_passes, upscale_refine_steps, upscale_refine_start, upscale_refine_reference, upscale_refine_sigmas)):
            if reference not in _REFERENCE_CHOICES:
                raise ValueError(f"Unknown IC reference selection {reference!r}")
            sigmas = (select_sigmas("custom", custom) if custom is not None else adjustable_sigmas(steps, start)) if passes else None
            stages.append((passes, reference, sigmas))
        if upscale_refine_passes:
            if upscale_model is None:
                raise ValueError("Upscaled refinement requires a latent upscale model")
            if upscale_width <= 0 or upscale_height <= 0 or upscale_width % 32 or upscale_height % 32:
                raise ValueError("IC upscale width and height must be positive multiples of 32 pixels")
        if refine_passes or upscale_refine_passes:
            _, silence_path, timestep_source, timestep_cache, canonical_basis_path = prepare_ic_options(
                _SCHEDULE[0], None, helper_audio_mode, silence_path, additional_ic_acceleration,
                timestep_source, timestep_cache, strength_lms, canonical_basis_path, ic_lora, hyperflow_lora,
                lms_lora, strength_ic)
        disk_count = images.number_of_images if isinstance(images, DiskImage) else None
        images = _load_images(images)
        audio = materialize_audio(audio)
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0 or images.shape[-1] != 3:
            raise ValueError("IC Refine requires nonempty RGB IMAGE frames [frames, height, width, 3]")
        loaded_count, height, width, _ = images.shape
        count = disk_count if isinstance(disk_count, int) and disk_count > 0 else loaded_count
        aligned, expected_t, _ = temporal_shape(count)
        if height < 32 or width < 32 or height % 32 or width % 32:
            raise ValueError("IC Refine input width and height must be positive multiples of 32 pixels")
        if any(not torch.isfinite(frame).all() for frame in images):
            raise ValueError("IC Refine images contain non-finite values")
        if not isinstance(audio, Mapping) or not isinstance(audio.get("waveform"), torch.Tensor):
            raise ValueError("IC Refine requires AUDIO with a waveform tensor and sample rate")
        wave = audio["waveform"]
        if wave.ndim != 3 or wave.shape[0] != 1 or wave.shape[1] not in (1, 2) or wave.shape[2] == 0 or not torch.isfinite(wave).all():
            raise ValueError("IC Refine audio must be finite [1, 1 or 2 channels, samples] with nonempty samples")
        if not isinstance(audio.get("sample_rate"), int) or audio["sample_rate"] <= 0:
            raise ValueError("IC Refine audio sample_rate must be a positive integer")
        if count != aligned:
            logging.info("[VTS IC] Repeating final frame to pad %d input frames to %d", count, aligned)
            # DiskImage was loaded directly into its padded destination.
            if loaded_count == count:
                images = torch.cat((images, images[-1:].expand(aligned - count, -1, -1, -1)), dim=0)
        # The native H3 encoders allocate their own normalized/padded inputs.
        video = video_vae.encode(images)
        sound, _ = _encode_ref_audio(audio_vae, audio)
        if not isinstance(video, torch.Tensor) or tuple(video.shape) != (1, 24, expected_t, height // 16, width // 16):
            raise ValueError(f"Video VAE returned incompatible H3 latent shape {getattr(video, 'shape', None)}; expected (1, 24, {expected_t}, {height // 16}, {width // 16})")
        if not isinstance(sound, torch.Tensor) or sound.ndim != 4 or tuple(sound.shape[:3]) != (1, 32, 2) or sound.shape[-1] == 0:
            raise ValueError(f"Audio VAE returned incompatible H3 latent shape {getattr(sound, 'shape', None)}")
        original = {"samples": comfy.nested_tensor.NestedTensor((video, sound))}
        # Keep input and reference latents private from in-place sampler/upscaler mutations.
        def private_latent(latent):
            v, a = latent["samples"].tensors
            return {**latent, "samples": comfy.nested_tensor.NestedTensor((v.clone(), a.clone()))}

        def pass_seed_stream():
            yield refine_seed
            seen = {refine_seed}
            rng = random.Random(refine_seed)
            while True:
                candidate = rng.getrandbits(64)
                if candidate not in seen:
                    seen.add(candidate)
                    yield candidate

        seeds = pass_seed_stream() if randomize_pass_seeds and (refine_passes or upscale_refine_passes) else None
        seed_for_pass = (lambda: next(seeds)) if seeds is not None else None
        current = private_latent(original)
        last_used = (original, images)
        last_generated = None
        for stage_index, (passes, reference, sigmas) in enumerate(stages):
            if not passes:
                continue
            if stage_index == 1:
                current = MiniMaxH3LatentUpscaleWithModel.execute(
                    upscale_model, private_latent(current), upscale_width, upscale_height)[0]
                _av_samples(current)
            if reference == "Input images":
                ref_latent, ref_frames = original, images
            elif reference == "Last used images":
                ref_latent, ref_frames = last_used
            elif last_generated is None:
                ref_latent, ref_frames = original, images
            else:
                ref_latent = last_generated
                ref_frames = video_vae.decode_tiled(ref_latent["samples"].tensors[0], tile_x=64, tile_y=64, overlap=16)
                if ref_frames.ndim == 5 and ref_frames.shape[0] == 1:
                    ref_frames = ref_frames[0]
            last_used = (ref_latent, ref_frames)

            def feedback_reference(generated_video):
                nonlocal last_used
                # Retain a matched latent/decoded-frame pair independent of the next sample.
                ref = {"samples": comfy.nested_tensor.NestedTensor((generated_video.clone(), sound))}
                frames = video_vae.decode_tiled(ref["samples"].tensors[0], tile_x=64, tile_y=64, overlap=16)
                if frames.ndim == 5 and frames.shape[0] == 1:
                    frames = frames[0]
                last_used = (ref, frames)
                return last_used

            feedback = feedback_reference if reference == "Last generated latent images" else None
            current = refine(model, ref_latent, private_latent(current), clip, video_vae,
                ic_lora, hyperflow_lora, lms_lora, strength_ic, strength_lms, additional_ic_acceleration,
                sigmas, refine_seed, refine_prompt, silence_path, timestep_source, timestep_cache,
                canonical_basis_path, audio_vae, helper_audio_mode, iterations=passes,
                reference_frames=ref_frames, feedback=feedback, seed_for_pass=seed_for_pass)
            last_generated = current
        result = current
        return (materialize_latents(original, latent_device_policy, latent_device),
                materialize_latents(result, latent_device_policy, latent_device), count)


NODE_CLASS_MAPPINGS = {"VTSMiniMaxH3ICRefine": VTSMiniMaxH3ICRefine}
NODE_DISPLAY_NAME_MAPPINGS = {"VTSMiniMaxH3ICRefine": "IC Refine VTS (MiniMax H3)"}
