#!/usr/bin/env python3
"""Measure full IC refinement on zero draft latents; draft generation is skipped."""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent.parent
FLAGS = ["--bf16-vae", "--enable-dynamic-vram", "--fp16-intermediates",
         "--async-offload", "2", "--fast", "--reserve-vram", "8"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
output = args.output.expanduser().resolve()
if output == REPO or REPO in output.parents or not output.parent.is_dir():
    parser.error("--output must be outside the VTS checkout with an existing parent")
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(REPO / "py"), str(REPO / "py/vtsUtils")]
sys.argv = [sys.argv[0], *FLAGS]
import comfy.options
comfy.options.enable_args_parsing()
import torch
from comfy.cli_args import args as comfy_args
import comfy_aimdo.control

# Match main.py: initialize the allocator before model_management initializes CUDA.
headroom = None if comfy_args.reserve_vram is None else int(comfy_args.reserve_vram * 1024**3)
comfy_aimdo.control.init(simple_vram_headroom=headroom, nvml_pressure=not comfy_args.disable_nvml_pressure)

import folder_paths
import comfy.model_management as mm
import comfy.memory_management
import comfy.model_patcher

try:
    aimdo_initialized = comfy_aimdo.control.init_devices(
        (device.index, int(comfy_args.vram_headroom * 1024**3)) for device in mm.get_all_torch_devices())
except TypeError:
    # Match main.py's compatibility with the 0.4.9 protocol.
    aimdo_initialized = comfy_aimdo.control.init_devices(device.index for device in mm.get_all_torch_devices())
if aimdo_initialized:
    comfy_aimdo.control.set_log_info()
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True

import comfy.sample
import comfy.ldm.modules.attention as attention
from comfy.ldm.minimax.model import PackedLayout
from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV, MiniMaxH3LatentUpscaleWithModel, MiniMaxH3SigmaShift, temporal_shape
from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
from comfy_extras.nodes_model_advanced import ModelAttentionBackend
from comfy_extras.nodes_sparse_attention import BlockSparseAttention
from utils.extra_config import load_extra_path_config
import nodes
import vts_h3_ic as ic
import vts_h3_ic_paths as paths
from vts_h3_ic_time import select_sigmas

spec = importlib.util.spec_from_file_location("kj_minimax_nodes", ROOT / "custom_nodes/comfyui-kjnodes/nodes/minimax_nodes.py")
kj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kj)
load_extra_path_config(str(ROOT / "extra_model_paths.yaml"))
paths.register_paths()

def selection(category, basename):
    matches = [name.replace(os.sep, "/") for name in folder_paths.get_filename_list(category)
               if os.path.basename(name).lower() == basename.lower()
               and (category != "loras" or name.replace(os.sep, "/").startswith("minimax-h3/"))]
    if len(matches) != 1:
        raise ValueError(f"Expected one registered minimax-h3/{basename} in {category}; got {matches}")
    return matches[0]

def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()

def memory():
    return {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}

config = {
    "draft": "deterministic zero AV latents; six-step draft generation skipped",
    "draft_pixels": [864, 736], "target_pixels": [1472, 1248], "frames": 243,
    "schedule": "up3", "steps": 3, "sampler": "euler", "cfg": 1.0, "seed": 123,
    "prompt": "", "ic_strength": 1.0, "hyperflow_strength": 1.0, "lms_strength": 1.0,
    "base_loras": [["minimax_h3_taomate_3step_lora_avg_rank_19_bf16.safetensors", 0.5],
                   ["pika_h3_flex_ref2va_v1_bf16.safetensors", 1.0]],
    "attention": "comfy kitchen attention",
    "sparse_attention": {"selection": "sol-attn", "tau": 1.3, "start_percent": 0.2,
                         "end_percent": 1.0, "min_tokens": 12288, "extra_tokens": 256,
                         "sink_conditioning": "exact_kv_and_rows"},
    "feedforward": {"chunks": 2, "seq_threshold": 4096},
    "base_sigma_shift": [12.0, 3.0], "internal_ic_sigma_shift": [12.0, 12.0],
    "comfy_flags": FLAGS, "preview": "headless default NoPreviews; differs from UI Auto",
    "timestep_source": "Auto",
    "timestep_cache": "default", "canonical_basis": "Auto"}
result = {"status": "running", "config": config, "timings_seconds": {}, "steps": [],
          "adapter_scope_factor_cleanup": "not exposed by the current refine API"}
started = time.monotonic()
original_reference = ic._reference
original_sample = comfy.sample.sample_custom

def capture_reference(clip, vae, draft, width, height, prompt):
    conditioning = original_reference(clip, vae, draft, width, height, prompt)
    video, audio = draft["samples"].tensors
    target_h, target_w = height // 16, width // 16
    layouts = []
    for cond, values in conditioning:
        layout = PackedLayout(cond.shape[1], video.shape[2], (target_h + 1) // 2 * 2,
                              (target_w + 1) // 2 * 2, audio.shape[-1],
                              keyframes=values.get("minimax_keyframes"), refs=values.get("minimax_refs"))
        rows = {}
        for first, last, kind in layout.segments:
            rows[kind] = rows.get(kind, 0) + last - first
        layouts.append({"total": layout.seq_len, "rows": rows})
    result["context_layouts"] = layouts
    return conditioning

def timed_sample(*sample_args, **sample_kwargs):
    torch.cuda.synchronize()
    result["memory_before_sampling"] = memory()
    torch.cuda.reset_peak_memory_stats()
    sample_start = time.monotonic()
    last = sample_start
    callback = sample_kwargs["callback"]
    result["timings_seconds"]["refinement_preparation"] = sample_start - result["_refine_started"]
    def timed_callback(index, x0, x, total):
        nonlocal last
        torch.cuda.synchronize()
        now = time.monotonic()
        result["steps"].append({"step": index + 1, "total": total,
                                "seconds_since_previous_callback": now - last,
                                "seconds_since_sample_start": now - sample_start})
        last = now
        callback(index, x0, x, total)
    sample_kwargs["callback"] = timed_callback
    try:
        return original_sample(*sample_args, **sample_kwargs)
    finally:
        torch.cuda.synchronize()
        result["timings_seconds"]["sampling"] = time.monotonic() - sample_start
        result["memory_sampling"] = memory()

model = clip = vae = audio_vae = upscaler = draft = upscaled = refined = None
try:
    result["dynamic_vram"] = {"init_devices": bool(aimdo_initialized),
                              "aimdo_enabled": bool(comfy.memory_management.aimdo_enabled)}
    if not aimdo_initialized or not comfy.memory_management.aimdo_enabled:
        raise RuntimeError("Dynamic VRAM initialization failed; refusing legacy patcher")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this proof")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    result["gpu_baseline"] = {"free_bytes": free_bytes, "total_bytes": total_bytes,
                              "minimum_free_bytes": 28 * 1024**3}
    result["inference_context"] = {"inference_mode": torch.is_inference_mode_enabled(),
                                   "grad_enabled": torch.is_grad_enabled()}
    if free_bytes < result["gpu_baseline"]["minimum_free_bytes"]:
        raise RuntimeError("Benchmark requires at least 28 GiB free GPU memory at startup")
    if not result["inference_context"]["inference_mode"] or result["inference_context"]["grad_enabled"]:
        raise RuntimeError("Launch under torch.inference_mode() to match ComfyUI execution")
    result["versions"] = {"comfyui_git": revision(ROOT), "vts_git": revision(REPO),
                          "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                          "gpu": torch.cuda.get_device_name()}
    torch.cuda.reset_peak_memory_stats()
    prepare_started = time.monotonic()
    assets = {
        "unet": selection("diffusion_models", "dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_int8_row-wise_convrot_runtime_mixed.safetensors"),
        "clip": selection("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        "video_vae": selection("vae", "minimax_h3_video_vae_int8_convrot_comfyui.safetensors"),
        "audio_vae": selection("vae", "minimax_h3_audio_vae_fp32.safetensors"),
        "upscaler": selection("latent_upscale_models", "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"),
        "ic": selection("loras", "open_h3_regenerate_2k_ic_lora.safetensors"),
        "hyperflow": selection("loras", "minimax_h3_hyperflow_8step_v1.0.safetensors"),
        "lms": selection("loras", "minimax_h3_lms_v1.0_r64.safetensors"),
        "taomate": selection("loras", config["base_loras"][0][0]),
        "pika": selection("loras", config["base_loras"][1][0])}
    result["assets"] = assets
    silence = paths.resolve_file(paths.SILENCE, "silence_audio_124f.safetensors")
    cache = paths.resolve_directory(paths.TIMESTEPS, "default")
    acceleration = "Published recipe \u2014 HyperFlow"
    sigmas = select_sigmas("up3", None)
    ic.preflight(assets["ic"], assets["hyperflow"], assets["lms"], 1.0, 1.0, acceleration, silence, "", cache)
    if not attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE:
        raise RuntimeError("Comfy Kitchen attention unavailable; refusing PyTorch fallback")
    model = nodes.UNETLoader().load_unet(assets["unet"], "default")[0]
    result["dynamic_vram"]["loaded_model_type"] = f"{type(model).__module__}.{type(model).__qualname__}"
    result["dynamic_vram"]["is_dynamic_patcher"] = isinstance(model, comfy.model_patcher.ModelPatcherDynamic)
    if not result["dynamic_vram"]["is_dynamic_patcher"]:
        raise RuntimeError("UNET loader did not return a dynamic model patcher")
    for key, strength in (("taomate", 0.5), ("pika", 1.0)):
        model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, assets[key], strength)[0]
    model = ModelAttentionBackend.execute(model, "comfy kitchen attention")[0]
    model = BlockSparseAttention.execute(model, {"selection": "sol-attn", "tau": 1.3},
                                         0.2, 1.0, "", 12288, 256, "exact_kv_and_rows")[0]
    model = kj.MiniMaxChunkFeedForward.execute(model, 2, 4096)[0]
    model = MiniMaxH3SigmaShift.execute(model, 12.0, 3.0)[0]
    clip = nodes.CLIPLoader().load_clip(assets["clip"], "minimax")[0]
    vae = nodes.VAELoader().load_vae(assets["video_vae"])[0]
    audio_vae = nodes.VAELoader().load_vae(assets["audio_vae"])[0]
    upscaler = LatentUpscaleModelLoader.execute(assets["upscaler"])[0]
    frame_count, video_t, audio_t = temporal_shape(243)
    if (frame_count, video_t) != (243, 72):
        raise ValueError(f"Unexpected native temporal shape: {(frame_count, video_t, audio_t)}")
    draft = EmptyMiniMaxH3LatentAV.execute(864, 736, 243)[0]
    result["draft_shapes"] = [list(t.shape) for t in draft["samples"].tensors]
    result["native_temporal_shape"] = [frame_count, video_t, audio_t]
    result["timings_seconds"]["asset_loading_and_draft"] = time.monotonic() - prepare_started
    upscale_started = time.monotonic()
    upscaled = MiniMaxH3LatentUpscaleWithModel.execute(upscaler, draft, 1472, 1248)[0]
    result["timings_seconds"]["learned_upscale"] = time.monotonic() - upscale_started
    result["upscaled_shapes"] = [list(t.shape) for t in upscaled["samples"].tensors]
    result["sigmas"] = sigmas.tolist()
    ic._reference = capture_reference
    comfy.sample.sample_custom = timed_sample
    result["_refine_started"] = time.monotonic()
    try:
        refined = ic.refine(model, draft, upscaled, clip, vae, assets["ic"], assets["hyperflow"],
                            assets["lms"], 1.0, 1.0, acceleration, sigmas, 123, "",
                            silence, "", cache, "", audio_vae)
    finally:
        result["timings_seconds"]["refinement_total"] = time.monotonic() - result.pop("_refine_started")
    video, audio = refined["samples"].tensors
    result["output_shapes"] = [list(video.shape), list(audio.shape)]
    result["finite_video"] = bool(torch.isfinite(video).all().item())
    result["original_audio_identity"] = audio is draft["samples"].tensors[1]
    if not result["finite_video"] or not result["original_audio_identity"] or len(result["steps"]) != 3:
        raise RuntimeError("Refinement output failed finiteness, audio identity, or step count")
    result["status"] = "passed"
except BaseException as exc:
    result["status"] = "failed"
    result["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    raise
finally:
    ic._reference = original_reference
    comfy.sample.sample_custom = original_sample
    if torch.cuda.is_available():
        result["memory_before_cleanup"] = memory()
        phases = [result["memory_before_cleanup"]]
        if "memory_before_sampling" in result:
            phases.append(result["memory_before_sampling"])
        result["process_peak_bytes"] = {
            key: max(phase[key] for phase in phases)
            for key in ("peak_allocated_bytes", "peak_reserved_bytes")}
    model = clip = vae = audio_vae = upscaler = draft = upscaled = refined = None
    video = audio = None
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    if torch.cuda.is_available():
        result["memory_after_cleanup"] = memory()
    result["timings_seconds"]["total"] = time.monotonic() - started
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
