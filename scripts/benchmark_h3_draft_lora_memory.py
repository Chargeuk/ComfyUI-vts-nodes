#!/usr/bin/env python3
"""Before/after native H3 split-sampler benchmark on neutral synthetic inputs."""
import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent.parent
BASE = "2629bbc1bbd3aa7067dc9d70c04985a0fb3a2dca"
STAGE_FILE = "py/vtsUtils/vts_stage_lora.py"
FLAGS = ["--bf16-vae", "--enable-dynamic-vram", "--fp16-intermediates",
         "--async-offload", "2", "--fast", "--reserve-vram", "8"]
parser = argparse.ArgumentParser(description=__doc__)
commands = parser.add_subparsers(dest="command", required=True)
run_parser = commands.add_parser("run", help="run one variant in a fresh process")
run_parser.add_argument("--variant", choices=("baseline", "fixed"), required=True)
run_parser.add_argument("--stage1", required=True, help="registered ordinary, unsliced LoRA name")
run_parser.add_argument("--stage2", required=True, help="different registered ordinary, unsliced LoRA name")
run_parser.add_argument("--strength1", type=float, default=1.0)
run_parser.add_argument("--strength2", type=float, default=1.0)
run_parser.add_argument("--output", type=Path, required=True, help="JSON report outside repository")
run_parser.add_argument("--latents", type=Path, required=True, help="output safetensors outside repository")
diagnostic_parser = commands.add_parser("diagnostic", help="bounded exact CUDA stage-hook parity")
diagnostic_parser.add_argument("--stage1", required=True, help="registered ordinary LoRA name")
diagnostic_parser.add_argument("--stage2", required=True, help="different registered ordinary LoRA name")
diagnostic_parser.add_argument("--strength1", type=float, default=1.0)
diagnostic_parser.add_argument("--strength2", type=float, default=1.0)
diagnostic_parser.add_argument("--output", type=Path, required=True, help="JSON report outside repository")
compare_parser = commands.add_parser("compare", help="compare two completed reports and output latents on CPU")
compare_parser.add_argument("baseline", type=Path)
compare_parser.add_argument("fixed", type=Path)
compare_parser.add_argument("--atol", type=float, default=1e-3)
compare_parser.add_argument("--rtol", type=float, default=1e-3)
args = parser.parse_args()

if args.command == "compare":
    import torch
    from safetensors.torch import load_file
    before = json.loads(args.baseline.read_text())
    after = json.loads(args.fixed.read_text())
    if before["status"] != "passed" or after["status"] != "passed":
        raise SystemExit("Both runs must pass before numerical comparison")
    if before["variant"] != "baseline" or after["variant"] != "fixed":
        raise SystemExit("Supply baseline first and fixed second")
    if before["comparison_config"] != after["comparison_config"]:
        raise SystemExit("Run configurations or asset identities differ; refusing comparison")
    left = load_file(before["latents"], device="cpu")
    right = load_file(after["latents"], device="cpu")
    comparison = {}
    for name in ("video", "audio"):
        a, b = left[name].float(), right[name].float()
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise SystemExit(f"{name} has mismatched shapes or non-finite values")
        delta = (a - b).abs()
        comparison[name] = {"shape": list(a.shape), "max_abs": delta.max().item(),
                            "mean_abs": delta.mean().item(),
                            "allclose": bool(torch.allclose(a, b, atol=args.atol, rtol=args.rtol))}
    print(json.dumps({"atol": args.atol, "rtol": args.rtol, "outputs": comparison}, indent=2))
    raise SystemExit(0 if all(item["allclose"] for item in comparison.values()) else 1)

output = args.output.expanduser().resolve()
latents = args.latents.expanduser().resolve() if args.command == "run" else None
for path in (output, latents) if latents is not None else (output,):
    if path == REPO or REPO in path.parents or not path.parent.is_dir():
        parser.error("Artifacts must be outside the VTS checkout with existing parent directories")
if (latents is not None and output == latents) or args.stage1 == args.stage2 or not args.strength1 or not args.strength2 or not math.isfinite(args.strength1) or not math.isfinite(args.strength2):
    parser.error("Use distinct artifacts and distinct, nonzero stage LoRAs")

os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(REPO / "py"), str(REPO / "py/vtsUtils")]
sys.argv = [sys.argv[0], *FLAGS]
import comfy.options
comfy.options.enable_args_parsing()
import torch
from comfy.cli_args import args as comfy_args
import comfy_aimdo.control

headroom = None if comfy_args.reserve_vram is None else int(comfy_args.reserve_vram * 1024**3)
comfy_aimdo.control.init(simple_vram_headroom=headroom, nvml_pressure=not comfy_args.disable_nvml_pressure)
import folder_paths
import comfy.model_management as mm
import comfy.memory_management
import comfy.model_patcher
try:
    aimdo_ok = comfy_aimdo.control.init_devices(
        (d.index, int(comfy_args.vram_headroom * 1024**3)) for d in mm.get_all_torch_devices())
except TypeError:
    aimdo_ok = comfy_aimdo.control.init_devices(d.index for d in mm.get_all_torch_devices())
if aimdo_ok:
    comfy_aimdo.control.set_log_info()
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True

import comfy.sample
import comfy.samplers
import comfy.ldm.modules.attention as attention
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, temporal_shape
from comfy_extras.nodes_model_advanced import ModelAttentionBackend
from comfy_extras.nodes_sparse_attention import BlockSparseAttention
from comfy_extras.nodes_custom_sampler import BasicScheduler
from safetensors import safe_open
from safetensors.torch import save_file
from utils.extra_config import load_extra_path_config
import nodes

load_extra_path_config(str(ROOT / "extra_model_paths.yaml"))

if args.command == "diagnostic":
    import comfy.lora
    import comfy.ops
    import comfy.patcher_extension as ext

    report = {"status": "running", "mode": "bounded_exact_stage_parity",
              "scope": "one unquantized Comfy MixedPrecisionOps.Linear with real LoRA factors; no full H3 model",
              "dynamic_vram": {"init_devices": bool(aimdo_ok),
                               "aimdo_enabled": bool(comfy.memory_management.aimdo_enabled)}}
    original_keys = comfy.lora.model_lora_keys_unet
    original_load = comfy.utils.load_torch_file
    try:
        if not aimdo_ok or not comfy.memory_management.aimdo_enabled:
            raise RuntimeError("Dynamic VRAM initialization failed")
        if not torch.cuda.is_available() or not torch.is_inference_mode_enabled() or torch.is_grad_enabled():
            raise RuntimeError("CUDA and a launcher-owned torch.inference_mode() context are required")
        free, total = torch.cuda.mem_get_info()
        report["gpu_baseline"] = {"free_bytes": free, "total_bytes": total}
        if free < 4 * 1024**3:
            raise RuntimeError("Diagnostic requires at least 4 GiB free GPU memory")
        paths = [folder_paths.get_full_path_or_raise("loras", name) for name in (args.stage1, args.stage2)]
        if os.path.realpath(paths[0]) == os.path.realpath(paths[1]):
            raise ValueError("LoRA stages must refer to distinct files")

        # Header-only discovery chooses a shared matrix shape; only those four
        # actual adapter tensors and optional alpha scalars are read into memory.
        formats = ((".lora_up.weight", ".lora_down.weight"),
                   (".lora_B.weight", ".lora_A.weight"),
                   (".lora.up.weight", ".lora.down.weight"),
                   (".lora_B.default.weight", ".lora_A.default.weight"))
        choices = []
        for path in paths:
            available = {}
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for up_suffix, down_suffix in formats:
                    for up_key in sorted(k for k in keys if k.endswith(up_suffix)):
                        prefix = up_key[:-len(up_suffix)]
                        down_key = prefix + down_suffix
                        if down_key not in keys or any(prefix + suffix in keys for suffix in
                                (".dora_scale", ".lora_mid.weight", ".reshape_weight")):
                            continue
                        up_shape = f.get_slice(up_key).get_shape()
                        down_shape = f.get_slice(down_key).get_shape()
                        if (len(up_shape) != 2 or len(down_shape) != 2 or
                                up_shape[1] != down_shape[0] or min(*up_shape, *down_shape) < 1):
                            continue
                        shape = (up_shape[0], down_shape[1])
                        if shape[0] * shape[1] > 100_000_000:
                            continue
                        available.setdefault(shape, (prefix, up_key, down_key))
            choices.append(available)
        common = sorted(set(choices[0]) & set(choices[1]), key=lambda x: (x[0] * x[1], x))
        if not common:
            raise ValueError("No compatible ordinary 2D LoRA factor pairs share a bounded projection shape")
        out_features, in_features = common[0]
        selected = []
        tensors = {}
        for path, options in zip(paths, choices):
            prefix, up_key, down_key = options[(out_features, in_features)]
            with safe_open(path, framework="pt", device="cpu") as f:
                data = {"probe.lora_up.weight": f.get_tensor(up_key).clone(),
                        "probe.lora_down.weight": f.get_tensor(down_key).clone()}
                if prefix + ".alpha" in f.keys():
                    data["probe.alpha"] = f.get_tensor(prefix + ".alpha").clone()
            tensors[os.path.realpath(path)] = data
            selected.append({"path": os.path.realpath(path), "prefix": prefix,
                             "up_key": up_key, "down_key": down_key,
                             "up_shape": list(data["probe.lora_up.weight"].shape),
                             "down_shape": list(data["probe.lora_down.weight"].shape),
                             "alpha": data["probe.alpha"].item() if "probe.alpha" in data else None})
        report["selected_factors"] = selected
        report["strengths"] = [args.strength1, args.strength2]
        report["module_shape"] = [out_features, in_features]

        def bounded_load(path, *a, **kw):
            return {key: value.clone() for key, value in tensors[os.path.realpath(path)].items()}
        comfy.utils.load_torch_file = bounded_load
        comfy.lora.model_lora_keys_unet = lambda model, keys: {"probe": "proj.weight"}

        class TinyModel:
            def __init__(self, module):
                self.model = torch.nn.Module()
                self.model.add_module("proj", module)
                self.model_options = {}
            def clone(self):
                clone = TinyModel.__new__(TinyModel)
                clone.model = self.model
                clone.model_options = {}
                return clone

        def devices(hooks):
            values = []
            for hook in hooks:
                weights = hook.adapter.weights
                weights = weights if isinstance(weights, (tuple, list)) else (weights,)
                values.append({"stage": hook.stage,
                               "tensor_devices": [str(w.device) for w in weights if isinstance(w, torch.Tensor)]})
            return values

        def execute_variant(label, source):
            module_source = types.ModuleType("vts_stage_lora_" + label)
            module_source.__file__ = str(REPO / STAGE_FILE)
            exec(compile(source, module_source.__file__, "exec"), module_source.__dict__)
            report.setdefault("source_sha256", {})[label] = hashlib.sha256(source).hexdigest()
            linear = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16).Linear(
                in_features, out_features, bias=False, device="cuda")
            # Identical deterministic unquantized base weights on both runs.
            linear.weight = torch.nn.Parameter(torch.zeros(out_features, in_features, dtype=torch.bfloat16, device="cuda"), requires_grad=False)
            model = TinyModel(linear)
            hooks = []
            original_init = module_source._StageHook.__init__
            def collect(hook, *a, **kw):
                original_init(hook, *a, **kw)
                hooks.append(hook)
            module_source._StageHook.__init__ = collect
            patched, switch = module_source.prepare_stage_loras(
                model, [(args.stage1, args.strength1, 0.0)], [(args.stage2, args.strength2, 0.0)], switch_stages=True)
            if len(hooks) != 2 or switch is None:
                raise RuntimeError("Expected exactly one real adapter hook per stage")
            switch(0)
            wrappers = ext.get_all_wrappers(ext.WrappersMP.SAMPLER_SAMPLE, patched.model_options, is_model_options=True)
            if len(wrappers) != 1:
                raise RuntimeError("Expected native sampler wrapper")
            inputs = torch.linspace(-0.75, 0.75, steps=2 * in_features, device="cuda", dtype=torch.float32).to(torch.bfloat16).reshape(2, in_features)
            observed = []
            output_tensors = []
            original_forward = linear.forward
            original_force = getattr(linear, "comfy_force_forward", False)
            def target():
                for index in (0, 1, 0):
                    switch(index)
                    observed.append({"active_stage": index, "residency": devices(hooks),
                                     "comfy_force_forward": bool(linear.comfy_force_forward)})
                    output_tensors.append(linear(inputs).detach().cpu())
            ext.WrapperExecutor.new_executor(target, wrappers).execute()
            torch.cuda.synchronize()
            cleanup = {"residency": devices(hooks),
                       "forward_restored": linear.forward == original_forward,
                       "comfy_force_forward_restored": getattr(linear, "comfy_force_forward", False) == original_force}
            return output_tensors, {"observations": observed, "cleanup": cleanup}

        base = subprocess.check_output(["git", "-C", str(REPO), "show", BASE + ":" + STAGE_FILE])
        fixed = (REPO / STAGE_FILE).read_bytes()
        before, report["baseline"] = execute_variant("baseline", base)
        after, report["fixed"] = execute_variant("fixed", fixed)
        report["outputs"] = []
        for step, (left, right) in enumerate(zip(before, after)):
            difference = (left.float() - right.float()).abs()
            report["outputs"].append({"active_stage": (0, 1, 0)[step], "exact": bool(torch.equal(left, right)),
                                      "max_abs": difference.max().item(),
                                      "finite": bool(torch.isfinite(left).all() and torch.isfinite(right).all())})
        for event in report["fixed"]["observations"]:
            for hook in event["residency"]:
                expected = "cuda" if hook["stage"] == event["active_stage"] else "cpu"
                if not hook["tensor_devices"] or any(not d.startswith(expected) for d in hook["tensor_devices"]):
                    raise RuntimeError("Fixed adapter residency did not match the active stage")
        for hook in report["fixed"]["cleanup"]["residency"]:
            if not hook["tensor_devices"] or any(not d.startswith("cpu") for d in hook["tensor_devices"]):
                raise RuntimeError("Fixed adapter tensors did not return to CPU on cleanup")
        if (not all(item["exact"] and item["finite"] for item in report["outputs"])
                or not all(event["comfy_force_forward"] for variant in ("baseline", "fixed")
                           for event in report[variant]["observations"])
                or not all(report[variant]["cleanup"]["forward_restored"] and
                           report[variant]["cleanup"]["comfy_force_forward_restored"]
                           for variant in ("baseline", "fixed"))):
            raise RuntimeError("Exact parity or wrapper flag cleanup failed")
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        comfy.lora.model_lora_keys_unet = original_keys
        comfy.utils.load_torch_file = original_load
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0)

spec = importlib.util.spec_from_file_location("kj_minimax_nodes", ROOT / "custom_nodes/comfyui-kjnodes/nodes/minimax_nodes.py")
kj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kj)

def asset(category, name):
    matches = [n.replace(os.sep, "/") for n in folder_paths.get_filename_list(category)
               if n.replace(os.sep, "/") == name or os.path.basename(n) == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one {category} asset for {name!r}, found {matches}")
    path = Path(folder_paths.get_full_path_or_raise(category, matches[0])).resolve()
    st = path.stat()
    return matches[0], {"path": str(path), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}

def lora_header(identity):
    with safe_open(identity["path"], framework="pt", device="cpu") as f:
        names = list(f.keys())
    return {"tensor_keys": len(names), "keys_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}

def mem():
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
            "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}

def checkpoint(label):
    torch.cuda.synchronize()
    return {"label": label, "time_seconds": time.monotonic() - started, "memory": mem()}

result = {"status": "running", "variant": args.variant, "events": [], "callbacks": [],
          "hook_observation": {"scope": "_StageHook method calls only; host durations and observed tensor device transitions",
                               "inject_calls": 0, "inject_seconds": 0.0, "eject_calls": 0, "eject_seconds": 0.0,
                               "move_calls": 0, "move_seconds": 0.0, "cpu_to_cuda_tensors": 0,
                               "cpu_to_cuda_bytes": 0},
          "latents": str(latents)}
started = time.monotonic()
model = clip = cond = latent = output_latent = None
original_sample = comfy.sample.sample_custom
try:
    result["dynamic_vram"] = {"init_devices": bool(aimdo_ok),
                              "aimdo_enabled": bool(comfy.memory_management.aimdo_enabled)}
    if not aimdo_ok or not comfy.memory_management.aimdo_enabled:
        raise RuntimeError("Dynamic VRAM is unavailable")
    if not torch.is_inference_mode_enabled() or torch.is_grad_enabled():
        raise RuntimeError("Launch under torch.inference_mode() to match ComfyUI execution")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    free, total = torch.cuda.mem_get_info()
    result["gpu_baseline"] = {"free_bytes": free, "total_bytes": total, "minimum_free_bytes": 28 * 1024**3}
    if free < 28 * 1024**3:
        raise RuntimeError("Benchmark requires at least 28 GiB free GPU memory")
    result["inference_context"] = {"inference_mode": torch.is_inference_mode_enabled(),
                                   "grad_enabled": torch.is_grad_enabled()}
    if not attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE:
        raise RuntimeError("Comfy Kitchen attention unavailable")
    torch.cuda.reset_peak_memory_stats()
    source = (subprocess.check_output(["git", "-C", str(REPO), "show", BASE + ":" + STAGE_FILE])
              if args.variant == "baseline" else (REPO / STAGE_FILE).read_bytes())
    stage_module = types.ModuleType("vts_stage_lora")
    stage_module.__file__ = str(REPO / STAGE_FILE)
    sys.modules["vts_stage_lora"] = stage_module
    exec(compile(source, stage_module.__file__, "exec"), stage_module.__dict__)
    result["stage_source_sha256"] = hashlib.sha256(source).hexdigest()
    sampler_module = importlib.import_module("VTS_H3SplitSampler")
    original_prepare = sampler_module.prepare_stage_loras

    # Count only calls made through the stage hook; implementations without this
    # hook or transfer method are reported as unavailable, never as zero copies.
    observations = result["hook_observation"]
    observations["by_hook_stage"] = {}
    def hook_stage(hook):
        stage = getattr(hook, "stage", None)
        key = str(stage + 1) if stage in (0, 1) else "unclassified"
        return observations["by_hook_stage"].setdefault(
            key, {"inject_calls": 0, "inject_seconds": 0.0, "eject_calls": 0,
                  "eject_seconds": 0.0, "move_calls": 0, "move_seconds": 0.0,
                  "cpu_to_cuda_tensors": 0, "cpu_to_cuda_bytes": 0})
    hook_cls = getattr(stage_module, "_StageHook", None)
    observations["stage_hook_available"] = hook_cls is not None
    if hook_cls is not None:
        for method_name in ("inject", "eject"):
            original = getattr(hook_cls, method_name)
            def wrapped(self, *a, _original=original, _name=method_name, **kw):
                t = time.monotonic()
                try:
                    return _original(self, *a, **kw)
                finally:
                    elapsed = time.monotonic() - t
                    for counter in (observations, hook_stage(self)):
                        counter[_name + "_calls"] += 1
                        counter[_name + "_seconds"] += elapsed
            setattr(hook_cls, method_name, wrapped)
        move = getattr(hook_cls, "_move_adapter_weights_to_device", None)
        observations["move_method_available"] = move is not None
        if move is not None:
            def moved(self, *a, **kw):
                weights = getattr(self.adapter, "weights", ())
                weights = weights if isinstance(weights, (tuple, list)) else (weights,)
                cpu = [(i, w.numel() * w.element_size()) for i, w in enumerate(weights)
                       if isinstance(w, torch.Tensor) and w.device.type == "cpu"]
                t = time.monotonic()
                try:
                    return move(self, *a, **kw)
                finally:
                    elapsed = time.monotonic() - t
                    for counter in (observations, hook_stage(self)):
                        counter["move_calls"] += 1
                        counter["move_seconds"] += elapsed
                    current = getattr(self.adapter, "weights", ())
                    current = current if isinstance(current, (tuple, list)) else (current,)
                    for i, size in cpu:
                        if i < len(current) and isinstance(current[i], torch.Tensor) and current[i].device.type == "cuda":
                            for counter in (observations, hook_stage(self)):
                                counter["cpu_to_cuda_tensors"] += 1
                                counter["cpu_to_cuda_bytes"] += size
            hook_cls._move_adapter_weights_to_device = moved

    def prepare(*a, **kw):
        t = time.monotonic()
        prepared, switch = original_prepare(*a, **kw)
        result["stage_prepare_seconds"] = time.monotonic() - t
        result["events"].append(checkpoint("stage_hooks_prepared"))
        if switch is None:
            raise RuntimeError("Stage stacks did not produce a switch")
        def timed_switch(index):
            result["events"].append(checkpoint(f"stage_{index}_switch_before"))
            if index == 1:
                result["stage1_peak"] = result["events"][-1]["memory"].copy()
                torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            try:
                return switch(index)
            finally:
                result["events"].append(checkpoint(f"stage_{index}_switch_after"))
                result["events"][-1]["switch_seconds"] = time.monotonic() - t
                if index == 1:
                    result["switch_peak"] = result["events"][-1]["memory"].copy()
                    torch.cuda.reset_peak_memory_stats()
        return prepared, timed_switch
    sampler_module.prepare_stage_loras = prepare

    def timed_sample(*a, **kw):
        callback = kw["callback"]
        torch.cuda.synchronize()
        result["events"].append(checkpoint("sample_before"))
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        def observed_callback(i, x0, x, total):
            before = checkpoint(f"step_{i + 1}_callback_before")
            callback(i, x0, x, total)
            after = checkpoint(f"step_{i + 1}_callback_after")
            result["callbacks"].append({"step": i + 1, "total": total, "before": before, "after": after})
        kw["callback"] = observed_callback
        try:
            return original_sample(*a, **kw)
        finally:
            torch.cuda.synchronize()
            result["sample_seconds"] = time.monotonic() - t
            result["stage2_peak"] = mem()
            peaks = [result[key] for key in ("stage1_peak", "switch_peak", "stage2_peak") if key in result]
            result["whole_sampling_peak"] = {
                key: max(peak[key] for peak in peaks)
                for key in ("peak_allocated", "peak_reserved")}
            result["events"].append(checkpoint("sample_after_cleanup"))
    comfy.sample.sample_custom = timed_sample

    unet, unet_id = asset("diffusion_models", "dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_int8_row-wise_convrot_runtime_mixed.safetensors")
    clip_name, clip_id = asset("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    first, first_id = asset("loras", args.stage1)
    second, second_id = asset("loras", args.stage2)
    if first_id["path"] == second_id["path"]:
        raise ValueError("Stage LoRAs resolve to the same file")
    first_id["header"] = lora_header(first_id)
    second_id["header"] = lora_header(second_id)
    result["comparison_config"] = {
        "assets": {"unet": unet_id, "clip": clip_id, "stage1": first_id, "stage2": second_id},
        "stage_strengths": [args.strength1, args.strength2], "geometry": [864, 736, 243],
        "draft": "zero AV latents and neutral text conditioning", "prompt": "A neutral abstract pattern.",
        "steps": 6, "split_step": 2, "sampler": "res_multistep", "scheduler": "simple",
        "seed": 123, "cfg": 1.0, "flags": FLAGS, "preview": "NoPreviews, unlike UI Auto",
        "attention": "comfy kitchen attention", "sparse": ["sol-attn", 1.3, 0.2, 1.0, 12288, 256, "exact_kv_and_rows"],
        "ffn": [2, 4096], "sigma_shift": [12.0, 3.0],
        "comfyui_git": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name()}
    prep_start = time.monotonic()
    model = nodes.UNETLoader().load_unet(unet, "default")[0]
    result["dynamic_vram"]["model_type"] = f"{type(model).__module__}.{type(model).__qualname__}"
    if not isinstance(model, comfy.model_patcher.ModelPatcherDynamic):
        raise RuntimeError("UNET is not using ModelPatcherDynamic")
    model = ModelAttentionBackend.execute(model, "comfy kitchen attention")[0]
    model = BlockSparseAttention.execute(model, {"selection": "sol-attn", "tau": 1.3},
                                         0.2, 1.0, "", 12288, 256, "exact_kv_and_rows")[0]
    model = kj.MiniMaxChunkFeedForward.execute(model, 2, 4096)[0]
    model = MiniMaxH3SigmaShift.execute(model, 12.0, 3.0)[0]
    clip = nodes.CLIPLoader().load_clip(clip_name, "minimax")[0]
    cond, latent = MiniMaxH3ImageToVideo.execute(clip, None, "A neutral abstract pattern.", 864, 736, 243)
    frame_count, video_t, audio_t = temporal_shape(243)
    if (frame_count, video_t) != (243, 72):
        raise ValueError("Unexpected native temporal shape")
    result["latent_shapes"] = [list(t.shape) for t in latent["samples"].tensors]
    result["temporal_shape"] = [frame_count, video_t, audio_t]
    sigmas = BasicScheduler.execute(model, "simple", 6, 1.0)[0]
    result["sigmas"] = sigmas.tolist()
    result["comparison_config"]["sigmas"] = result["sigmas"]
    result["preparation_seconds"] = time.monotonic() - prep_start
    result["events"].append(checkpoint("model_and_conditioning_prepared"))
    sampler = comfy.samplers.sampler_object("res_multistep")
    native = sampler_module.VTSMiniMaxH3SplitSampler.sample._vts_latent_original
    output_latent, _ = native(sampler_module.VTSMiniMaxH3SplitSampler(), model, cond, cond, latent,
                              sampler, sigmas, 2, 123, 1.0, False,
                              stage_1_lora_stack=[(first, args.strength1, 0.0)],
                              stage_2_lora_stack=[(second, args.strength2, 0.0)])
    video, audio = output_latent["samples"].tensors
    if len(result["callbacks"]) != 6 or not torch.isfinite(video).all() or not torch.isfinite(audio).all():
        raise RuntimeError("Invalid output or callback count")
    save_file({"video": video.detach().cpu().contiguous(), "audio": audio.detach().cpu().contiguous()}, str(latents))
    result["output_shapes"] = [list(video.shape), list(audio.shape)]
    result["status"] = "passed"
except BaseException as exc:
    result["status"] = "failed"
    result["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    raise
finally:
    comfy.sample.sample_custom = original_sample
    if torch.cuda.is_available():
        result["events"].append(checkpoint("before_model_cleanup"))
    model = clip = cond = latent = output_latent = None
    video = audio = None
    cleanup = time.monotonic()
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    if torch.cuda.is_available():
        result["events"].append(checkpoint("after_model_cleanup"))
    result["cleanup_seconds"] = time.monotonic() - cleanup
    result["total_seconds"] = time.monotonic() - started
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
