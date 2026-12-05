#!/usr/bin/env python3
"""Compare the committed H3 adapter implementation with the current one on CUDA.

Synthetic QKV or FC1 adapter updates only; no model, conditioning, or full MLP.
Run on an idle GPU after focused correctness checks. Both modes require ample
GPU and host memory and abort before allocation when their safety budget fails.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "a62329ddeb8f2786d31dbb6b61ef7c1ba4f9530c"
ADAPTER_PATH = "py/vtsUtils/vts_h3_ic_adapters.py"
REPORT = {"status": "started", "baseline_commit": BASELINE}
sys.path.insert(0, str(ROOT / "py" / "vtsUtils"))
from vts_h3_ic_adapters import BlockAdapterScope, LinearDelta, run_with_hooks


class SyntheticLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x):
        return x.new_zeros((x.shape[0], self.out_features))


class Block(nn.Module):
    def __init__(self, layer, calls):
        super().__init__()
        self.layer, self.calls = layer, calls

    def forward(self, x):
        output = None
        for _ in range(self.calls):
            # A consumed sparse producer result is not kept during the next call.
            output = None
            output = self.layer(x)
        return output


def baseline_module():
    source = subprocess.check_output(["git", "show", f"{BASELINE}:{ADAPTER_PATH}"], cwd=ROOT)
    module = types.ModuleType("h3_ic_baseline_a62329d")
    exec(compile(source, f"{BASELINE}:{ADAPTER_PATH}", "exec"), module.__dict__)
    return module


def available_host_memory():
    with open("/proc/meminfo", encoding="ascii") as info:
        for line in info:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot determine available host memory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("qkv", "mlp"), default="qkv",
                        help="qkv: seven real-shaped updates; mlp: single IC FC1 update only")
    parser.add_argument("--rows", type=int, default=512,
                        help="QKV: up to 4096; FC1: up to 87000")
    parser.add_argument("--calls", type=int, default=1,
                        help="QKV: up to 64 producer calls; FC1: exactly one")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    REPORT.update(case=args.case, rows=args.rows, calls=args.calls, device=args.device)
    if args.case == "qkv":
        if not (1 <= args.rows <= 4096 and 1 <= args.calls <= 64):
            parser.error("qkv requires rows 1..4096 and calls 1..64")
    elif not (1 <= args.rows <= 87000 and args.calls == 1):
        parser.error("mlp requires rows 1..87000 and calls 1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.device)
    free, total = torch.cuda.mem_get_info()
    width = 5376
    out_width = 21504 if args.case == "qkv" else 28672
    input_bytes = args.rows * width * 2
    output_bytes = args.rows * out_width * 2
    # Reserve four full outputs and input plus substantial space for factors,
    # rank intermediates, kernel workspaces, fragmentation, and runtime overhead.
    required_gpu = input_bytes + 4 * output_bytes + 6 * 1024**3
    required_host = output_bytes + 6 * 1024**3
    host_free = available_host_memory()
    REPORT["budget"] = {"gpu_free": free, "gpu_total": total, "gpu_required": required_gpu,
                        "host_available": host_free, "host_required": required_host}
    if free < required_gpu or host_free < required_host:
        raise RuntimeError(f"Insufficient headroom: GPU {free}/{required_gpu} bytes; "
                           f"host {host_free}/{required_host} bytes")
    baseline = baseline_module()
    torch.manual_seed(204)
    device = torch.device("cuda", args.device)
    x = torch.randn(args.rows, width, device=device, dtype=torch.bfloat16)
    x.mul_(0.1)
    if args.case == "qkv":
        specs = [(256, torch.bfloat16, part, 7168, "hyperflow") for part in range(3)]
        specs += [(384, torch.float32, part, 7168, "ic") for part in range(3)]
        specs += [(64, torch.float16, None, 21504, "lms")]
    else:
        specs = [(384, torch.float32, None, 28672, "ic_fc1")]
    factors = [(torch.randn(rank, width, dtype=dtype).mul_(0.03),
                torch.randn(out, rank, dtype=dtype).mul_(0.03), part, label)
               for rank, dtype, part, out, label in specs]
    if args.case == "mlp":
        # IC maps Diffusers gate/value ordering to native H3 ordering at setup.
        down, up, part, label = factors[0]
        factors[0] = (down, torch.cat(up.chunk(2, dim=0)[::-1], dim=0), part, label)
    layer = SyntheticLinear(width, out_width)
    block = Block(layer, args.calls)
    old_hooks = [baseline.LinearDelta(layer, down, up, 1.0, part=part)
                 for down, up, part, _ in factors]
    new_hooks = [LinearDelta(layer, down, up, 1.0, part=part)
                 for down, up, part, _ in factors]
    scope = BlockAdapterScope([block], new_hooks)
    original_to = torch.Tensor.to
    counts = {"old": 0, "new": 0}
    REPORT["factor_conversions"] = counts
    phase = "old"
    factor_ids = {id(value) for down, up, _, _ in factors for value in (down, up)}
    def counted_to(value, *pos, **kw):
        if id(value) in factor_ids:
            counts[phase] += 1
        return original_to(value, *pos, **kw)
    def measure(label, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        reserved_before = torch.cuda.memory_reserved()
        start = time.perf_counter()
        try:
            return fn()
        finally:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            REPORT[label] = {"seconds": time.perf_counter() - start,
                             "baseline_allocated": before, "peak_allocated": peak,
                             "peak_allocated_delta": peak - before,
                             "baseline_reserved": reserved_before, "peak_reserved": reserved,
                             "peak_reserved_delta": reserved - reserved_before}
    torch.Tensor.to = counted_to
    try:
        old_gpu = measure("old", lambda: baseline.run_with_hooks(old_hooks, block, x))
        old_cpu = old_gpu.cpu()
        del old_gpu
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        phase = "new"
        new_gpu = measure("new", lambda: run_with_hooks([*new_hooks, scope], block, x))
    finally:
        torch.Tensor.to = original_to
    REPORT["old"]["factor_conversions"] = counts["old"]
    REPORT["new"]["factor_conversions"] = counts["new"]
    REPORT["updates"] = [{"adapter": label, "rank": rank, "dtype": str(dtype),
                           "qkv_part": part, "output_width": out, "strength": 1.0}
                          for rank, dtype, part, out, label in specs]
    expected_old = 2 * len(factors) * args.calls
    expected_new = 2 * len(factors)
    if counts != {"old": expected_old, "new": expected_new}:
        raise RuntimeError(f"Unexpected factor conversion counts: {counts}")
    if any(hook._cached_factors is not None or hook._scope for hook in new_hooks):
        raise RuntimeError("Adapter factors survived block scope")
    REPORT["factors_released"] = True
    memory_failure = None
    if args.case == "qkv":
        cached_bytes = sum((down.numel() + up.numel()) * 2 for down, up, _, _ in factors)
        # Allow the block's BF16 factors and 96 MiB for allocator/kernel variance.
        peak_limit = REPORT["old"]["peak_allocated_delta"] + cached_bytes + 96 * 1024**2
        REPORT["qkv_peak_limit"] = {"bytes": peak_limit, "cached_factor_bytes": cached_bytes}
        if REPORT["new"]["peak_allocated_delta"] > peak_limit:
            memory_failure = "QKV peak exceeds baseline plus scoped factors and allocator allowance"
    elif args.rows >= 32768 and REPORT["new"]["peak_allocated_delta"] >= REPORT["old"]["peak_allocated_delta"]:
        memory_failure = "Large FC1 update did not reduce peak allocated memory"
    REPORT["memory_budget_passed"] = memory_failure is None
    # Reference uses exactly the BF16 values consumed by the measured path, but
    # performs both projections and summation in FP32 without TF32 truncation.
    # BF16 unit roundoff is 2^-8. Two GEMMs plus one rounded add per update
    # motivate this conservative relative-L2 budget; max error is normalized
    # by oracle RMS to avoid meaningless ratios for near-zero elements.
    unit_roundoff = 2 ** -8
    l2_budget = max(0.02, (2 + len(factors)) * unit_roundoff)
    max_budget = 8 * l2_budget
    REPORT["oracle_budget"] = {"bf16_unit_roundoff": unit_roundoff,
                               "relative_l2": l2_budget, "max_error_over_rms": max_budget}
    previous_precision = torch.get_float32_matmul_precision()
    oracle_factors = []
    try:
        torch.set_float32_matmul_precision("highest")
        oracle_factors = [(down.to(device=device, dtype=torch.bfloat16).float(),
                           up.to(device=device, dtype=torch.bfloat16).float(), part, label)
                          for down, up, part, label in factors]
        metrics = {"old": {"squared_error": 0.0, "max_error": 0.0},
                   "new": {"squared_error": 0.0, "max_error": 0.0}}
        oracle_squared = 0.0
        count = 0
        old_new_squared = 0.0
        max_signal = 0.0
        for start in range(0, args.rows, 64):
            stop = min(start + 64, args.rows)
            rows32 = x[start:stop].float()
            oracle = torch.zeros((stop - start, out_width), dtype=torch.float32, device=device)
            for down, up, part, _ in oracle_factors:
                delta = F.linear(F.linear(rows32, down), up)
                if part is None:
                    oracle.add_(delta)
                else:
                    oracle[:, part * 7168:(part + 1) * 7168].add_(delta)
                del delta
            old = old_cpu[start:stop].to(device=device, dtype=torch.float32)
            new = new_gpu[start:stop].float()
            if not (torch.isfinite(oracle).all() and torch.isfinite(old).all() and torch.isfinite(new).all()):
                raise RuntimeError("Non-finite adapter output or FP32 oracle")
            oracle_squared += oracle.square().sum(dtype=torch.float64).item()
            max_signal = max(max_signal, oracle.abs().max().item())
            count += oracle.numel()
            old_new_squared += (old - new).square().sum(dtype=torch.float64).item()
            for label, value in (("old", old), ("new", new)):
                error = value - oracle
                metrics[label]["squared_error"] += error.square().sum(dtype=torch.float64).item()
                metrics[label]["max_error"] = max(metrics[label]["max_error"], error.abs().max().item())
            REPORT["oracle_progress"] = {"rows_checked": stop, "oracle_squared": oracle_squared,
                                         "old_error_squared": metrics["old"]["squared_error"],
                                         "new_error_squared": metrics["new"]["squared_error"]}
        if max_signal <= 0.001 or oracle_squared == 0:
            raise RuntimeError("Combined adapter signal is too small for a meaningful comparison")
        rms = (oracle_squared / count) ** 0.5
        results = {}
        for label, values in metrics.items():
            results[label] = {"relative_l2": (values["squared_error"] / oracle_squared) ** 0.5,
                              "rmse": (values["squared_error"] / count) ** 0.5,
                              "max_abs_error": values["max_error"],
                              "max_error_over_oracle_rms": values["max_error"] / rms}
        REPORT["fp32_oracle"] = {"signal_rms": rms, "max_abs_signal": max_signal,
                                 "old": results["old"], "new": results["new"],
                                 "old_new_relative_l2": (old_new_squared / oracle_squared) ** 0.5}
        for label in ("old", "new"):
            if results[label]["relative_l2"] > l2_budget or results[label]["max_error_over_oracle_rms"] > max_budget:
                raise RuntimeError(f"{label} error exceeds the BF16 FP32-oracle budget")
        if REPORT["fp32_oracle"]["old_new_relative_l2"] > 2 * l2_budget:
            raise RuntimeError("Old/new error exceeds the combined FP32-oracle budget")

        # Probe every update independently against the same FP32 mathematics.
        probe = x[:min(args.rows, 16)]
        individual = []
        REPORT["individual_updates"] = individual
        for (down, up, part, label), (down32, up32, _, _) in zip(factors, oracle_factors):
            old_hook = baseline.LinearDelta(layer, down, up, 1.0, part=part)
            new_hook = LinearDelta(layer, down, up, 1.0, part=part)
            old = baseline.run_with_hooks([old_hook], layer, probe).float()
            new = run_with_hooks([new_hook], layer, probe).float()
            expected_part = F.linear(F.linear(probe.float(), down32), up32)
            expected = torch.zeros_like(old)
            if part is None:
                expected.copy_(expected_part)
            else:
                expected[:, part * 7168:(part + 1) * 7168] = expected_part
            signal = expected.norm().item()
            peak = expected.abs().max().item()
            if peak <= 0.001 or signal == 0:
                raise RuntimeError(f"{label} adapter signal is too small for a meaningful comparison")
            oracle_rms = signal / expected.numel() ** 0.5
            effects = {}
            for side, value in (("old", old), ("new", new)):
                difference = value - expected
                effects[side] = {"relative_l2": difference.norm().item() / signal,
                                 "rmse": difference.norm().item() / expected.numel() ** 0.5,
                                 "max_error_over_oracle_rms": difference.abs().max().item() / oracle_rms}
            individual.append({"adapter": label, "qkv_part": part, "max_abs_signal": peak,
                               "signal_rms": oracle_rms, **effects})
            if any(values["relative_l2"] > l2_budget or values["max_error_over_oracle_rms"] > max_budget
                   for values in effects.values()):
                raise RuntimeError(f"{label} adapter exceeds the BF16 FP32-oracle budget")
    finally:
        oracle_factors.clear()
        torch.set_float32_matmul_precision(previous_precision)
    if memory_failure is not None:
        raise RuntimeError(memory_failure)
    REPORT["status"] = "passed"
    print(json.dumps(REPORT, indent=2))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.code == 0:
            raise
        REPORT.update(status="failed", validation_reason=f"{type(exc).__name__}: {exc}")
        print(json.dumps(REPORT, indent=2), flush=True)
        raise SystemExit(1) from exc
