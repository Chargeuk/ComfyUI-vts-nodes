# H3 IC memory validation

This report records focused correctness checks, synthetic adapter microbenchmarks, and one full-size real-assets neutral refinement run on 2026-12-05. The production fix revision was 4a8db7b54967cde538aa6cbc01bcf1bc1ef97b4c; ComfyUI was 00addd09968194f61ae81e94f91e0b9c7ec424fb.

## Validation summary

- Focused CPU suites: 93 passed, 1 CUDA oracle deselected, across test_h3_ic_adapters.py, test_h3_split_sampler_ic.py, test_h3_ic_native.py, and test_h3_ic_time.py. Four Triton deprecation warnings.
- Quantized fused-SwiGLU CUDA oracle: 1 passed using the real quantized fused path and committed baseline.
- Adapter microbenchmarks: QKV and IC FC1 passed output, FP32-oracle, individual-update, memory-budget, and scoped-factor release checks.
- Full neutral refinement: passed with ComfyUI dynamic VRAM initialized, the dynamic model patcher verified, all three refinement adapters active, and the output checks below passing.

The CPU tests cover grouped/scoped factor behavior, error-path cleanup, adapter injection, and native integration. See tests/test_h3_ic_adapters.py, tests/test_h3_split_sampler_ic.py, tests/test_h3_ic_native.py, and tests/test_h3_ic_time.py.

## Synthetic adapter microbenchmarks

These are synthetic single-layer adapter updates with real layer dimensions and adapter ranks. They do not load a model, conditioning, VAEs, or run a full workflow. Times are single-run measurements from the same RTX 5090.

| Case | Baseline to fixed time | Factor conversions | Peak allocated delta | Peak reserved delta |
|---|---:|---:|---:|---:|
| QKV, 4,096 rows, 43 producer calls, seven updates | 0.606 s to 0.149 s | 602 to 14 | 507.3 MiB to 585.7 MiB (+78.4 MiB) | 670 MiB to 654 MiB |
| IC FC1, 87,000 rows, one update | 0.313 s to 0.175 s | 2 to 2 | 14,299.9 MiB to 9,800.9 MiB (-4,499 MiB) | 14,412 MiB to 9,816 MiB (-4,596 MiB) |

The QKV peak increase is intentional: the scoped path retains about 49.2 MiB of converted factors for the block lifetime. The measured +78.4 MiB increase stayed within the benchmark allowance of cached factors plus allocator slack. Peak reserved memory decreased by 16 MiB.

The QKV updates used ranks 256 for three HyperFlow projections, 384 for three IC projections, and 64 for LMS. The FC1 case used the rank-384 IC update. In the QKV case, old and new outputs matched exactly. The FC1 case reduced peak allocated memory by 4,499 MiB while keeping the same two factor conversions.

The FP32 oracle starts with the exact BF16-rounded values consumed by the measured path, then computes projections and sums in FP32. The QKV combined relative L2 error was 0.0033775 for both implementations; the largest error divided by oracle RMS was 0.03549. The FC1 relative L2 errors were 0.0023473 old and 0.0023473 new; old/new relative L2 was 0.0003975. Nonzero errors reflect BF16 arithmetic rounding and were within the unit-roundoff-derived budgets. Individual adapter effects also passed their FP32-oracle checks.

The microbenchmark verified factor conversion counts and that scoped factors were released. The current refine API does not expose equivalent per-execution factor counters; its own allocator cleanup is measured in the full run below. Reproduce with scripts/benchmark_h3_ic_memory.py.

## Full real-assets neutral refinement

The proof used the production model, Qwen encoder, video/audio VAEs, latent upscaler, official IC/HyperFlow/LMS adapters, and the prepared up3 cache. The base TaoMate and Pika adapters were active at strengths 0.5 and 1.0; remaining base adapters were disabled. Refinement adapter strengths were all 1.0.

ComfyUI bootstrap initialized dynamic VRAM before model management and CUDA. The recorded values were init_devices=true, aimdo_enabled=true, and loaded model type comfy.model_patcher.ModelPatcherDynamic. The inference context was torch.inference_mode=true with gradients disabled. The proof began with 30.20 GiB free GPU memory and passed its 28 GiB startup guard.

The workload was a deterministic zero AV latent draft at 864x736 for 243 frames, upscaled to 1472x1248, then refined for three Euler up3 steps at CFG 1. The six-step draft generation was skipped. The prompt was empty and no user media was used. This was headless with NoPreviews; it does not reproduce the UI Auto preview setting.

The measured packed conditioning contained 181,629 rows: 6,939 text, 44,712 reference-image, 810 audio, and 129,168 video rows. All 243 frames were attempted despite exceeding the published 124-frame reference context.

| Phase | Time |
|---|---:|
| Asset loading and zero-draft setup | 35.63 s |
| Learned latent upscale | 5.91 s |
| IC refinement preparation | 205.12 s |
| Sampling, three steps | 444.07 s |
| Total refinement | 649.22 s |
| Total proof | 695.02 s |

| Step | Time since prior callback | Cumulative sampling time |
|---|---:|---:|
| 1 of 3 | 253.14 s | 253.14 s |
| 2 of 3 | 94.98 s | 348.12 s |
| 3 of 3 | 95.90 s | 444.02 s |

PyTorch allocator peaks are reported separately for sampling and preparation:

| Phase | Peak allocated | Peak reserved |
|---|---:|---:|
| Before sampling, preparation phase | 3.36 GiB | 5.29 GiB |
| Sampling | 13.76 GiB | 18.13 GiB |
| Current allocation after cleanup | 133.03 MiB | 286 MiB |

These PyTorch allocated/reserved measurements exclude allocations outside PyTorch, including native Dynamic VRAM allocator, display, and other-process allocations. They are not total-board VRAM usage or Windows shared-memory measurements.

The output video was finite, and the output audio was the original draft audio tensor by identity. The refined output shapes were video [1, 24, 72, 78, 92] and audio [1, 32, 2, 405]. Cleanup unloaded models and reduced the allocator from 147,378,688 allocated bytes and 19,469,959,168 reserved bytes to 139,491,328 allocated bytes and 299,892,736 reserved bytes.

This proves execution and memory behavior for the stated neutral, headless, three-step run. It does not establish visual quality, production prompt behavior, or performance for the omitted six-step draft or a complete user workflow.

## Reproduction

From the measured WSL checkout, using the ComfyUI Python environment, this launcher preserves the outer inference-mode context and writes the JSON result. The run used the headless default preview mode.

```bash
/home/d_a_s/comfyui-env-20260921/bin/python - /home/d_a_s/code/comfyui/custom_nodes/ComfyUI-vts-nodes/scripts/prove_h3_ic_refinement.py /tmp/h3-ic-refinement-proof-dynamic.json <<'PY' 2>&1 | tee /tmp/h3-ic-refinement-proof-dynamic.log
import runpy, sys, torch
script, output = sys.argv[1:]
sys.argv = [script, "--output", output]
with torch.inference_mode():
    runpy.run_path(script, run_name="__main__")
PY
```

The full-run harness is scripts/prove_h3_ic_refinement.py. The synthetic benchmark is scripts/benchmark_h3_ic_memory.py. The committed baseline used by the benchmark is a62329d; the fixed VTS revision measured here is 4a8db7b.
