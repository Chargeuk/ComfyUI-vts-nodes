"""Native ComfyUI runtime for the optional H3 IC refinement pass."""

import logging
import hashlib
import math
import os
import re
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
import folder_paths
import latent_preview
import node_helpers
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, MiniMaxH3SigmaShift, _encode_ref_audio
from comfy.ldm.minimax.model import FRAME_PER_TOKEN

from vts_h3_ic_adapters import diffusers_hooks, native_lora_hooks, patcher_adapters
from vts_h3_ic_projection import ICProjectionHooks
from vts_h3_ic_time import prepare_timestep_data, select_sigmas
from vts_h3_ic_paths import file_options, resolve_file
from vts_filecache_access import cached_path
from vts_stage_lora import _CurveTimeHook

_CURVE = re.compile(r"^(?:transformer\.transformer_blocks\.(\d+)\.adaln_proj\.linear\.curve_([AB])|diffusion_model\.blocks\.(\d+)\.adaln_proj\.linear\.lora_([AB]))\.weight$")
_CURVE_ALPHA = re.compile(r"^diffusion_model\.blocks\.(\d+)\.adaln_proj\.linear\.alpha$")
_CANONICAL_TABLE_SHA256 = "c02a6c11888297688c1e6278185ea1f947023acfc69f9003bbcdcec9a229a8e7"


class _CurveDelta:
    def __init__(self, module, weight, strength, time_state):
        self.module, self.weight, self.strength, self.time_state = module, weight, strength, time_state
        self.original = None

    def inject(self):
        self.had_forward = "forward" in self.module.__dict__
        self.forward_value = self.module.__dict__.get("forward")
        self.had_force = "comfy_force_forward" in self.module.__dict__
        self.force_value = self.module.__dict__.get("comfy_force_forward")
        self.original = self.module.forward
        self.module.comfy_force_forward = True
        self.module.forward = self.forward

    def forward(self, x, *args, **kwargs):
        output = self.original(x, *args, **kwargs)
        coords = self.time_state.coords(x)
        delta = F.linear(coords, self.weight.to(device=coords.device, dtype=torch.float32))
        return output + (delta * self.strength).to(output.dtype)

    def eject(self):
        if self.original is None:
            return
        if self.had_forward:
            self.module.forward = self.forward_value
        else:
            del self.module.forward
        if self.had_force:
            self.module.comfy_force_forward = self.force_value
        else:
            del self.module.comfy_force_forward
        self.original = self.forward_value = self.force_value = None


def _path(name):
    if not name or name == "None":
        raise ValueError("IC refinement requires the selected adapter file")
    return resolve_file("loras", name)


AUDIO_MODES = ("Silence", "Original draft audio")


def _validate_audio_mode(audio_mode):
    if audio_mode not in AUDIO_MODES:
        raise ValueError(f"Unknown IC refinement audio setting {audio_mode!r}")


def preflight(ic_lora, hyperflow_lora, lms_lora, strength_ic, strength_lms, acceleration,
              silence_path, timestep_source, timestep_cache, audio_mode=AUDIO_MODES[0]):
    """Check only required paths before the expensive, otherwise unchanged draft."""
    _validate_audio_mode(audio_mode)
    if not all(math.isfinite(float(v)) for v in (strength_ic, strength_lms)):
        raise ValueError("IC and LMS strengths must be finite")
    if strength_ic:
        _path(ic_lora)
    if strength_lms:
        _path(lms_lora)
    if audio_mode == AUDIO_MODES[0] and (not silence_path or not os.path.isfile(silence_path)):
        raise ValueError("IC refinement requires the official silent-audio latent safetensors file")
    if acceleration == "Published recipe — HyperFlow":
        _path(hyperflow_lora)
        if not timestep_cache:
            raise ValueError("HyperFlow refinement requires a timestep cache directory")
        if os.path.exists(timestep_cache) and not os.path.isdir(timestep_cache):
            raise ValueError("HyperFlow timestep cache must be a directory")
        if timestep_source and not os.path.exists(timestep_source):
            raise ValueError("HyperFlow timestep reference source does not exist")
        if not timestep_source and not os.path.isdir(timestep_cache):
            raise ValueError("HyperFlow requires a reference source or an existing prepared timestep cache directory")
    elif acceleration != "No additional HyperFlow — experimental":
        raise ValueError(f"Unknown IC acceleration setting {acceleration!r}")


def _load_adapter(path):
    logging.info("[VTS IC] Loading adapter file %s", os.path.basename(path))
    with safe_open(str(cached_path(path)), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    if not tensors:
        raise ValueError(f"Adapter file {os.path.basename(path)!r} is empty")
    return tensors, metadata


def _diffusers_pairs(tensors, *, hyperflow=False):
    ordinary = {}
    ignored_time = ("transformer.time_embedder.", "transformer.endpoint_time_embedder.")
    for name, value in tensors.items():
        if hyperflow and name.startswith(ignored_time):
            continue
        ordinary[name] = value
    return ordinary


def _basis_table(basis_path):
    if basis_path:
        candidates = [basis_path]
        automatic = False
    else:
        candidates = []
        for name in file_options("diffusion_models"):
            if "ref2va" not in name.lower() or not name.lower().endswith(".safetensors"):
                continue
            try:
                candidates.append(resolve_file("diffusion_models", name))
            except (OSError, ValueError):
                continue
        automatic = True
    for path in candidates:
        if not os.path.isfile(path):
            if not automatic:
                raise ValueError("The supplied canonical H3 basis file does not exist")
            continue
        try:
            with safe_open(str(cached_path(path, allow_copy=False)), framework="pt", device="cpu") as handle:
                keys = [k for k in handle.keys() if k.endswith("adaln_t_table")]
                if len(keys) != 1:
                    if not automatic:
                        raise ValueError("Canonical basis file must contain one adaln_t_table tensor")
                    continue
                table = handle.get_tensor(keys[0]).float().contiguous()
            if table.ndim != 2 or table.shape[0] < 2 or table.shape[1] != 8 or not torch.isfinite(table).all():
                if not automatic:
                    raise ValueError("Canonical H3 basis must be a finite [grid,8] table")
                continue
            digest = hashlib.sha256(table.numpy().tobytes()).hexdigest()
            if automatic and digest != _CANONICAL_TABLE_SHA256:
                continue
            if digest != _CANONICAL_TABLE_SHA256:
                logging.warning("[VTS IC] Using a custom LMS basis; verify it uses the adapter's canonical coordinates")
            else:
                logging.info("[VTS IC] Using registered canonical LMS reference basis %s", os.path.basename(path))
            return table
        except (OSError, RuntimeError) as exc:
            if not automatic:
                raise ValueError(f"Cannot read canonical LMS basis: {path}") from exc
    raise ValueError("LMS AdaLN curves need canonical reference coordinates; register the stock Ref2VA basis or set canonical_basis_path")


def _curve_hooks(model, tensors, strength, basis_path):
    if not tensors or strength == 0:
        return []
    table = _basis_table(basis_path)
    dm = model.model.diffusion_model
    if not callable(getattr(dm, "_time_embedding", None)) or getattr(dm, "blocks", None) is None:
        raise ValueError("LMS AdaLN curves require H3 model time capture and block projections")
    state = _CurveTimeHook(dm, table)
    pairs = {}
    for key, tensor in tensors.items():
        match = _CURVE.fullmatch(key)
        alpha_match = _CURVE_ALPHA.fullmatch(key)
        if alpha_match:
            pairs.setdefault(int(alpha_match.group(1)), {})["alpha"] = tensor
            continue
        if not match:
            raise ValueError(f"Unsupported LMS curve tensor {key}")
        index = int(match.group(1) or match.group(3))
        side = match.group(2) or match.group(4)
        if side in pairs.setdefault(index, {}):
            raise ValueError(f"LMS curve block {index} has duplicate {side} factors")
        pairs[index][side] = tensor
    hooks = [state]
    for index, pair in sorted(pairs.items()):
        if index >= len(dm.blocks) or not {"A", "B"}.issubset(pair):
            raise ValueError(f"LMS curve block {index} is missing a factor or model target")
        a, b = pair["A"], pair["B"]
        module = dm.blocks[index].adaln_proj.linear
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or a.shape[1] != 8 or b.shape[1] != a.shape[0] or b.shape[0] != module.out_features:
            raise ValueError(f"LMS curve block {index} has incompatible dimensions")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"LMS curve block {index} contains non-finite values")
        alpha = pair.get("alpha")
        if alpha is not None:
            if alpha.numel() != 1 or not torch.isfinite(alpha).all():
                raise ValueError(f"LMS curve block {index} has an invalid alpha")
            scale = float(alpha.item()) / a.shape[0]
        else:
            scale = 1.0
        hooks.append(_CurveDelta(module, b.float() @ a.float(), strength * scale, state))
    return hooks


def _silence(path, audio, audio_vae=None):
    if not path or not os.path.isfile(path):
        raise ValueError("IC refinement requires the official silent-audio latent safetensors file")
    with safe_open(str(cached_path(path)), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if "audio_latents" in keys:
            key = "audio_latents"
        elif len(keys) == 1:
            key = keys[0]
        else:
            compatible = []
            for candidate in keys:
                shape = tuple(handle.get_slice(candidate).get_shape())
                if ((len(shape) == 3 and shape[:2] == (2, 32)) or
                        (len(shape) == 4 and (shape[1:3] == (32, 2) or shape[-2:] == (2, 32)))):
                    compatible.append(candidate)
            if len(compatible) != 1:
                raise ValueError("IC silent-audio file needs audio_latents or one unambiguous compatible tensor")
            key = compatible[0]
        value = handle.get_tensor(key)
    if value.ndim == 3 and value.shape[:2] == (2, 32):
        value = value.permute(1, 0, 2).unsqueeze(0)
    elif value.ndim == 4 and value.shape[1] == 32 and value.shape[2] == 2:
        pass
    elif value.ndim == 4 and value.shape[-1] == 32 and value.shape[-2] == 2:
        value = value.permute(0, 3, 2, 1)
    else:
        raise ValueError("IC silence latent must have shape [2,32,T], [1,32,2,T] or [1,T,2,32]")
    if value.shape[0] != 1 or value.shape[-1] < 1 or not torch.isfinite(value).all():
        raise ValueError("IC silence latent has invalid batch, duration or values")
    if value.shape[-1] < audio.shape[-1]:
        if audio_vae is None:
            raise ValueError("The supplied IC silent-audio latent is too short; connect an audio VAE to encode longer silence")
        logging.info("[VTS IC] Encoding a longer silent-audio latent")
        rate = getattr(audio_vae, "audio_sample_rate", 32000)
        samples = math.ceil((audio.shape[-1] + 4) * rate / 40)
        waveform = torch.zeros(1, 2, samples, dtype=torch.float32)
        value, _ = _encode_ref_audio(audio_vae, {"waveform": waveform, "sample_rate": rate})
        if (value.ndim != 4 or value.shape[:3] != (1, 32, 2) or value.shape[-1] < audio.shape[-1]
                or not torch.isfinite(value).all()):
            raise ValueError("Audio VAE could not encode a compatible silent latent of the required duration")
    return value[..., :audio.shape[-1]].to(device=audio.device, dtype=audio.dtype).contiguous()


def _reference(clip, vae, draft, width, height, prompt, reference_frames=None):
    video, audio = draft["samples"].tensors
    if video.shape[0] != 1:
        raise ValueError("Native MiniMax H3 IC reference conditioning supports batch size 1")
    length = sum(FRAME_PER_TOKEN[i % len(FRAME_PER_TOKEN)] for i in range(video.shape[2]))
    if length > 124:
        logging.warning("[VTS IC] %d frames exceed the published 124-frame IC reference context; attempting the full sequence", length)
    frames = reference_frames if reference_frames is not None else vae.decode_tiled(
        video, tile_x=64, tile_y=64, overlap=16)
    if frames.ndim == 5 and frames.shape[0] == 1:
        frames = frames[0]
    if frames.ndim != 4 or frames.shape[0] != length:
        raise ValueError(f"Video VAE returned {tuple(frames.shape)}; expected {length} full reference frames")
    instruction = "Enhance <Video 1> while preserving the same video."
    if prompt and prompt.strip():
        instruction += " " + prompt.strip()
    conditioning = MiniMaxH3ReferenceToVideo.execute(clip, instruction, width, height, length,
                                                     ref_videos={"ref_video_1": frames}, vae=None)[0]
    ref = {"kind": "video", "latent_t": video.shape[2], "latent_h": video.shape[3],
           "latent_w": video.shape[4], "ref_audio_t": 0, "latent": video}
    return node_helpers.conditioning_set_values(conditioning, {"minimax_refs": [ref],
                                                                "minimax_visual_cond_noise_aug": 0.999})


def refine(model, draft, upscaled, clip, vae, ic_lora, hyperflow_lora, lms_lora,
           strength_ic, strength_lms, acceleration, sigmas, seed, prompt,
           silence_path, timestep_source, timestep_cache, canonical_basis_path, audio_vae=None,
           audio_mode=AUDIO_MODES[0], *, iterations=1, reference_frames=None, feedback=None, seed_for_pass=None):
    _validate_audio_mode(audio_mode)
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError("IC iterations must be a positive integer")
    started = time.monotonic()
    video, audio = draft["samples"].tensors
    if video.shape[0] != 1:
        raise ValueError("Native MiniMax H3 supports batch size 1 for IC refinement")
    if video.shape[1] != 24 or audio.shape[1:3] != (32, 2):
        raise ValueError("IC refinement requires H3 video [1,24,T,H,W] and audio [1,32,2,T] latents")
    if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
        raise ValueError("IC refinement cannot use a draft containing non-finite latent values")
    if clip is None or vae is None:
        raise ValueError("IC refinement requires a CLIP and video VAE")
    if not all(math.isfinite(float(v)) for v in (strength_ic, strength_lms)):
        raise ValueError("IC and LMS strengths must be finite")
    logging.info("[VTS IC] Preparing draft reference conditioning")
    target_video = upscaled["samples"].tensors[0]
    if (target_video.ndim != 5 or target_video.shape[:3] != video.shape[:3]
            or not torch.isfinite(target_video).all()):
        raise ValueError("IC upscaled video must preserve draft batch, channels and frame count and contain finite values")
    reference_args = (clip, vae, draft, target_video.shape[-1] * 16, target_video.shape[-2] * 16, prompt)
    conditioning = (_reference(*reference_args) if reference_frames is None else
                    _reference(*reference_args, reference_frames=reference_frames))
    # The sampler may write in-place; never expose the draft soundtrack to it.
    audio_context = _silence(silence_path, audio, audio_vae) if audio_mode == AUDIO_MODES[0] else audio
    # Clones share the underlying model and object-patch backup dictionary.
    # Preserve the incoming state, which may already include a sampling patch.
    original_sampling = model.model.model_sampling
    missing_backup = object()
    incoming_backups = getattr(model, "object_patches_backup", {})
    original_sampling_backup = incoming_backups.get("model_sampling", missing_backup)
    original_patches = dict(getattr(model, "object_patches", {}))
    original_transformer_options = dict(getattr(model, "model_options", {}).get("transformer_options", {}))
    refined_model = MiniMaxH3SigmaShift.execute(model, 12.0, 12.0)[0]
    hooks = []
    projection = None
    try:
        dm = refined_model.model.diffusion_model
        if acceleration == "Published recipe — HyperFlow":
            hf_path = _path(hyperflow_lora)
            if not timestep_cache:
                raise ValueError("HyperFlow refinement requires a timestep cache directory")
            logging.info("[VTS IC] Preparing HyperFlow timestep data")
            provider = prepare_timestep_data(sigmas, hf_path, timestep_source or None, timestep_cache)
            logging.info("[VTS IC] Timestep cache %s", "hit" if provider.cache_hit else "prepared")
            projection = ICProjectionHooks(dm, provider)
            hooks.append(projection)
            logging.info("[VTS IC] Loading and mapping HyperFlow adapter")
            hf, meta = _load_adapter(hf_path)
            try:
                alpha, rank = float(meta["lora_alpha"]), float(meta["lora_rank"])
            except (KeyError, ValueError) as exc:
                raise ValueError("HyperFlow adapter metadata requires lora_alpha and lora_rank") from exc
            if not math.isfinite(alpha) or not math.isfinite(rank) or rank <= 0:
                raise ValueError("Invalid HyperFlow LoRA rank or alpha")
            hooks.extend(diffusers_hooks(dm, _diffusers_pairs(hf, hyperflow=True), alpha=alpha))
            del hf
        elif acceleration != "No additional HyperFlow — experimental":
            raise ValueError(f"Unknown IC acceleration setting {acceleration!r}")
        if strength_ic:
            logging.info("[VTS IC] Loading and mapping IC adapter")
            ic, _ = _load_adapter(_path(ic_lora))
            hooks.extend(diffusers_hooks(dm, _diffusers_pairs(ic), strength_ic))
            del ic
        else:
            logging.warning("[VTS IC] IC adapter strength is zero; this explicitly disables the adapter during refinement")
        if strength_lms:
            logging.info("[VTS IC] Loading and mapping LMS adapter")
            lms, _ = _load_adapter(_path(lms_lora))
            curves = {k: v for k, v in lms.items() if _CURVE.fullmatch(k) or _CURVE_ALPHA.fullmatch(k)}
            ordinary = {k: v for k, v in lms.items() if k not in curves}
            curve_hooks = _curve_hooks(refined_model, curves, strength_lms, canonical_basis_path)
            if projection is not None and curve_hooks:
                projection.curve_states.append(curve_hooks[0])
            hooks.extend(curve_hooks)
            if ordinary:
                hooks.extend(native_lora_hooks(refined_model, ordinary, strength_lms))
            del lms, curves, ordinary, curve_hooks
        preview = latent_preview.prepare_callback(refined_model, len(sigmas) - 1)
        # Identity upscaling can leave target and fixed reference sharing storage.
        shares_reference = (target_video.device == video.device and
                            target_video.untyped_storage().data_ptr() == video.untyped_storage().data_ptr())
        current_video = target_video.clone() if shares_reference else target_video

        def callback(index, x0, x, total):
            logging.info("[VTS IC] Refinement step %d/%d", index + 1, total)
            preview(index, x0, x, total)
            if projection is not None and index + 1 < len(sigmas) - 1:
                projection.set_step(index + 1)

        with patcher_adapters(refined_model, hooks, list(dm.blocks) + list(dm.token_refiner.blocks)):
            for iteration in range(iterations):
                logging.info("[VTS IC] Refinement pass %d/%d; %d steps", iteration + 1, iterations, len(sigmas) - 1)
                if projection is not None:
                    projection.set_step(0)
                # Samplers may mutate both streams; start each pass with private audio.
                sampling_audio = audio_context.clone()
                samples = comfy.nested_tensor.NestedTensor((current_video, sampling_audio))
                pass_seed = seed_for_pass() if seed_for_pass is not None else seed
                noise = comfy.sample.prepare_noise(samples, pass_seed, upscaled.get("batch_index"))
                noise = comfy.nested_tensor.NestedTensor((noise.tensors[0], torch.zeros_like(noise.tensors[1])))
                mask = comfy.nested_tensor.NestedTensor((torch.ones_like(current_video[:, :1]),
                                                         torch.zeros_like(sampling_audio[:, :1])))
                result = comfy.sample.sample_custom(
                    refined_model, noise, 1.0, comfy.samplers.sampler_object("euler"), sigmas,
                    conditioning, conditioning, samples, noise_mask=mask, callback=callback,
                    disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=pass_seed)
                if not isinstance(result, comfy.nested_tensor.NestedTensor) or len(result.tensors) != 2:
                    raise ValueError("IC sampler returned an invalid H3 audio/video latent")
                if result.tensors[0].shape != target_video.shape or not torch.isfinite(result.tensors[0]).all():
                    raise ValueError("IC sampler returned an incompatible or non-finite video latent")
                current_video = result.tensors[0]
                if feedback is not None and iteration + 1 < iterations:
                    next_reference, next_frames = feedback(current_video)
                    conditioning = _reference(clip, vae, next_reference,
                                              target_video.shape[-1] * 16, target_video.shape[-2] * 16,
                                              prompt, reference_frames=next_frames)
                    # Conditioning may retain its reference tensor across in-place sampling.
                    current_video = current_video.clone()
        out = upscaled.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((current_video, audio))
        return out
    finally:
        if projection is not None:
            projection.curve_states.clear()
        hooks.clear()
        # Comfy may retain the clone after sampling. Restore only this temporary
        # object patch, without unloading weights or changing unrelated patches.
        backups = getattr(refined_model, "object_patches_backup", {})
        refined_model.model.model_sampling = original_sampling
        if original_sampling_backup is missing_backup:
            backups.pop("model_sampling", None)
        else:
            backups["model_sampling"] = original_sampling_backup
        patches = getattr(refined_model, "object_patches", None)
        if patches is not None:
            if "model_sampling" in original_patches:
                patches["model_sampling"] = original_patches["model_sampling"]
            else:
                patches.pop("model_sampling", None)
        options = getattr(refined_model, "model_options", {}).get("transformer_options", {})
        for key in ("minimax_h3_sigma_shift_video", "minimax_h3_sigma_shift_audio"):
            if key in original_transformer_options:
                options[key] = original_transformer_options[key]
            else:
                options.pop(key, None)
        logging.info("[VTS IC] Cleanup complete; refinement elapsed %.1fs", time.monotonic() - started)
