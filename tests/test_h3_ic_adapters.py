"""CPU checks for the independent H3 adapter mapping and hook lifecycle."""

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn


_path = Path(__file__).resolve().parents[1] / "py" / "vtsUtils" / "vts_h3_ic_adapters.py"
_spec = importlib.util.spec_from_file_location("vts_h3_ic_adapters_test", _path)
adapters = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adapters)


def test_diffusers_names_map_to_native_fused_targets():
    assert adapters.map_diffusers_target("transformer.transformer_blocks.2.attn.to_k") == (
        "blocks.2.attn.qkv_proj", 1, False)
    assert adapters.map_diffusers_target("transformer.token_refiner.refiner_blocks.1.ff.net.0.proj") == (
        "token_refiner.blocks.1.mlp.fc1", None, True)
    with pytest.raises(ValueError, match="Unsupported"):
        adapters.map_diffusers_target("transformer.transformer_blocks.2.unrecognized")


def test_qkv_updates_only_selected_slice_and_restores_forward():
    layer = nn.Linear(2, 6, bias=False)
    x = torch.tensor([[2.0, 3.0]])
    original = layer(x).detach().clone()
    hook = adapters.LinearDelta(layer, torch.tensor([[1.0, 0.0]]), torch.tensor([[2.0], [3.0]]), part=1)
    actual = adapters.run_with_hooks([hook], layer, x)
    torch.testing.assert_close(actual - original, torch.tensor([[0.0, 0.0, 4.0, 6.0, 0.0, 0.0]]))
    torch.testing.assert_close(layer(x), original)
    assert "forward" not in layer.__dict__


def test_swiglu_swap_moves_value_and_gate_halves():
    layer = nn.Linear(1, 4, bias=False)
    x = torch.ones(1, 1)
    base = layer(x).detach().clone()
    hook = adapters.LinearDelta(layer, torch.ones(1, 1), torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
                                swap_halves=True)
    torch.testing.assert_close(adapters.run_with_hooks([hook], layer, x) - base,
                               torch.tensor([[3.0, 4.0, 1.0, 2.0]]))


def test_diffusers_factors_accumulate_without_mutating_base_weights():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Module()])
    model.blocks[0].attn = nn.Module()
    model.blocks[0].attn.qkv_proj = nn.Linear(2, 6, bias=False)
    layer = model.blocks[0].attn.qkv_proj
    before = layer.weight.detach().clone()
    x = torch.tensor([[1.0, 2.0]])
    base = layer(x).detach().clone()
    tensors = {
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.tensor([[1.0, 0.0]]),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.tensor([[1.0], [2.0]]),
        "transformer.transformer_blocks.0.attn.to_v.lora_A.weight": torch.tensor([[0.0, 1.0]]),
        "transformer.transformer_blocks.0.attn.to_v.lora_B.weight": torch.tensor([[3.0], [4.0]]),
    }
    hooks = adapters.diffusers_hooks(model, tensors, strength=0.5, alpha=2.0)
    result = adapters.run_with_hooks(hooks, layer, x)
    torch.testing.assert_close(result - base, torch.tensor([[1.0, 2.0, 0.0, 0.0, 6.0, 8.0]]))
    torch.testing.assert_close(layer.weight, before)
    torch.testing.assert_close(layer(x), base)


@pytest.mark.parametrize("exception", [RuntimeError("failure"), KeyboardInterrupt()])
def test_original_forward_restored_after_error_or_cancel(exception):
    layer = nn.Linear(1, 1)
    hook = adapters.LinearDelta(layer, torch.ones(1, 1), torch.ones(1, 1))

    def fail():
        raise exception

    with pytest.raises(type(exception)):
        adapters.run_with_hooks([hook], fail)
    assert "forward" not in layer.__dict__


def test_partial_injection_is_unwound():
    layer = nn.Linear(1, 1)
    first = adapters.LinearDelta(layer, torch.ones(1, 1), torch.ones(1, 1))

    class Failing:
        def inject(self):
            raise RuntimeError("inject failed")

        def eject(self):
            pass

    with pytest.raises(RuntimeError, match="inject failed"):
        adapters.run_with_hooks([first, Failing()], lambda: None)
    assert "forward" not in layer.__dict__


def test_rejects_nonfinite_and_incompatible_factors():
    layer = nn.Linear(2, 3)
    with pytest.raises(ValueError, match="non-finite"):
        adapters.LinearDelta(layer, torch.tensor([[float("nan"), 1.0]]), torch.ones(3, 1))
    with pytest.raises(ValueError, match="dimensions"):
        adapters.LinearDelta(layer, torch.ones(1, 3), torch.ones(3, 1))


def test_grouped_qkv_chunks_preserve_view_and_accumulate(monkeypatch):
    monkeypatch.setattr(adapters, "_ADAPTER_ROWS", 3)
    layer = nn.Linear(2, 6, bias=False)
    original = layer.forward
    saved = []
    def view_forward(x):
        values = original(x)
        owner = torch.cat((values, torch.ones_like(values)), dim=-1)
        saved.append((owner, owner.clone()))
        return owner[..., :6]
    layer.forward = view_forward
    x = torch.arange(14, dtype=torch.float32).reshape(7, 2)
    q = adapters.LinearDelta(layer, torch.tensor([[1.0, 2.0]]), torch.ones(2, 1), 0.5, part=0)
    v = adapters.LinearDelta(layer, torch.tensor([[2.0, -1.0]]), torch.ones(2, 1), -0.25, part=2)
    full = adapters.LinearDelta(layer, torch.tensor([[1.0, 1.0]]), torch.ones(6, 1), 0.125)
    base = original(x)
    expected = base.clone()
    expected[:, :2] += torch.nn.functional.linear(torch.nn.functional.linear(x, q.down), q.up) * q.strength
    expected[:, 4:] += torch.nn.functional.linear(torch.nn.functional.linear(x, v.down), v.up) * v.strength
    expected += torch.nn.functional.linear(torch.nn.functional.linear(x, full.down), full.up) * full.strength
    actual = adapters.run_with_hooks([q, v, full], layer, x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(saved[0][0], saved[0][1])
    assert layer.forward is view_forward
    assert q.group == [q]


@pytest.mark.parametrize("fails", [False, True])
def test_factor_cache_is_block_scoped_and_released(monkeypatch, fails):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(2, 2, bias=False)
        def forward(self, x):
            self.layer(x[:2])
            self.layer(x[2:])
            if fails:
                raise RuntimeError("block failed")
            return x
    block = Block()
    down, up = torch.ones(1, 2), torch.ones(2, 1)
    delta = adapters.LinearDelta(block.layer, down, up)
    scope = adapters.BlockAdapterScope([block], [delta])
    calls = []
    original_to = torch.Tensor.to
    def count_to(tensor, *args, **kwargs):
        if tensor is down or tensor is up:
            calls.append(tensor)
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", count_to)
    x = torch.ones(4, 2)
    if fails:
        with pytest.raises(RuntimeError, match="block failed"):
            adapters.run_with_hooks([delta, scope], block, x)
    else:
        adapters.run_with_hooks([delta, scope], block, x)
    assert len(calls) == 2
    assert delta._cached_factors is None and not delta._scope
    assert not block._forward_pre_hooks and not block._forward_hooks


def test_native_mlp_wrapper_bounds_rows_and_keeps_tail(monkeypatch):
    monkeypatch.setattr(adapters, "_ADAPTER_ROWS", 3)
    class NativeMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.rows = []
        def forward(self, x):
            self.rows.append(len(x))
            return x * 2
    NativeMLP.__module__ = "comfy.ldm.minimax.model"
    mlp = NativeMLP()
    x = torch.arange(14).reshape(7, 2).float()
    wrapped = adapters._bounded_mlp_forward(mlp, mlp.forward)
    torch.testing.assert_close(wrapped(x), x * 2)
    assert mlp.rows == [3, 3, 1]
    mlp.forward = lambda value: value + 1
    assert adapters._bounded_mlp_forward(mlp, mlp.forward) is None


@pytest.mark.parametrize("initially_injected", [False, True])
@pytest.mark.parametrize("failure", [None, RuntimeError, KeyboardInterrupt])
def test_native_patcher_injection_unwinds_before_foreign(initially_injected, failure):
    from comfy.model_patcher import ModelPatcher
    from comfy.patcher_extension import PatcherInjection

    model = nn.Module()
    model.layer = nn.Linear(1, 1, bias=False)
    model.layer.weight.data.fill_(1)
    patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    state = {}
    def foreign_inject(_patcher):
        state["forward"] = model.layer.forward
        state["force"] = getattr(model.layer, "comfy_force_forward", False)
        original = state["forward"]
        model.layer.forward = lambda x: original(x) + 2
        model.layer.comfy_force_forward = True
    def foreign_eject(_patcher):
        model.layer.forward = state.pop("forward")
        model.layer.comfy_force_forward = state.pop("force")
    foreign = PatcherInjection(foreign_inject, foreign_eject)
    patcher.set_injections("foreign", [foreign])
    registry = patcher.injections
    if initially_injected:
        patcher.inject_model()
    hook = adapters.LinearDelta(model.layer, torch.ones(1, 1), torch.ones(1, 1))
    def exercise():
        with adapters.patcher_adapters(patcher, [hook], []):
            patcher.inject_model()
            torch.testing.assert_close(model.layer(torch.ones(1, 1)), torch.full((1, 1), 4.0))
            # ModelPatcher ejects its injections in insertion order.
            patcher.eject_model()
            patcher.inject_model()
            torch.testing.assert_close(model.layer(torch.ones(1, 1)), torch.full((1, 1), 4.0))
            if failure:
                raise failure("failure")
    if failure:
        with pytest.raises(failure):
            exercise()
    else:
        exercise()
    assert patcher.injections is registry
    assert patcher.get_injections("foreign") == [foreign]
    assert patcher.is_injected is initially_injected
    assert not patcher.skip_injection
    assert hook.original is None and hook._cached_factors is None
    torch.testing.assert_close(model.layer(torch.ones(1, 1)), torch.full((1, 1), 3.0 if initially_injected else 1.0))
    if initially_injected:
        patcher.eject_model()
    assert not state


def test_fused_path_rejects_foreign_forward_and_force_flag(monkeypatch):
    import comfy.ops
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(2, 4, bias=False)
            self.fc2 = nn.Linear(2, 2, bias=False)
    mlp = MLP()
    original = mlp.fc2.forward
    mlp.fc2.forward = lambda x: original(x) + 1
    hook = adapters.LinearDelta(mlp.fc2, torch.ones(1, 2), torch.ones(2, 1))
    try:
        hook.inject()
        monkeypatch.setattr(comfy.ops, "_try_quantized_linear_input_act", lambda *a: pytest.fail("custom forward bypassed"))
        assert adapters._fused_mlp_chunk(mlp, torch.ones(3, 2), hook) is NotImplemented
    finally:
        hook.eject()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA INT8 kernels")
def test_real_quantized_fused_swiglu_keeps_adapter(monkeypatch):
    import subprocess
    import types
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor

    root = Path(__file__).resolve().parents[1]
    commit = "a62329ddeb8f2786d31dbb6b61ef7c1ba4f9530c"
    source = subprocess.check_output(["git", "show", f"{commit}:py/vtsUtils/vts_h3_ic_adapters.py"], cwd=root)
    baseline = types.ModuleType("h3_ic_baseline_a62329d")
    exec(compile(source, "a62329d:vts_h3_ic_adapters.py", "exec"), baseline.__dict__)
    torch.manual_seed(73)
    device = torch.device("cuda")
    mlp = nn.Module()
    mlp.fc1 = nn.Linear(256, 512, bias=False, device=device, dtype=torch.bfloat16)
    linear = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16).Linear(256, 32, bias=False, device=device)
    weight = torch.randn(32, 256, device=device, dtype=torch.bfloat16) * 0.05
    linear.weight = nn.Parameter(QuantizedTensor.from_float(weight, "TensorWiseINT8Layout"), requires_grad=False)
    linear.quant_format = "int8_tensorwise"
    linear.layout_type = linear.weight._layout_cls
    mlp.fc2 = linear
    x = torch.randn(8, 256, device=device, dtype=torch.bfloat16) * 0.5
    factors = [(torch.randn(rank, 256, dtype=dtype) * 0.1,
                torch.randn(32, rank, dtype=dtype) * 0.1)
               for rank, dtype in ((4, torch.bfloat16), (3, torch.float32), (2, torch.float16))]
    def unfused():
        return comfy.ops.linear_input_act(linear, mlp.fc1(x), "swiglu")
    base_fused = unfused()
    had_force = "comfy_force_forward" in linear.__dict__
    prior_force = linear.__dict__.get("comfy_force_forward")
    linear.comfy_force_forward = True
    try:
        base_unfused = unfused()
    finally:
        if had_force:
            linear.comfy_force_forward = prior_force
        else:
            del linear.comfy_force_forward
    old_hooks = [baseline.LinearDelta(linear, down, up) for down, up in factors]
    expected = baseline.run_with_hooks(old_hooks, unfused)
    hooks = [adapters.LinearDelta(linear, down, up) for down, up in factors]
    calls = []
    original = comfy.ops._try_quantized_linear_input_act
    def observe(*args, **kwargs):
        out = original(*args, **kwargs)
        calls.append(out is not NotImplemented)
        return out
    monkeypatch.setattr(comfy.ops, "_try_quantized_linear_input_act", observe)
    output = adapters.run_with_hooks(hooks, lambda: adapters._fused_mlp_chunk(mlp, x, hooks[0]))
    assert calls == [True] and output is not NotImplemented
    assert torch.isfinite(output).all()
    old_effect = expected.float() - base_unfused.float()
    new_effect = output.float() - base_fused.float()
    signal = old_effect.norm().item()
    assert old_effect.abs().max().item() > 0.001 and signal > 0
    # Separate baselines prevent the base kernel output from hiding adapter loss.
    effect_error = (new_effect - old_effect).norm().item() / signal
    assert effect_error <= 0.15
    # Fused and unfused INT8 kernels can quantize BF16 activations differently.
    torch.testing.assert_close(output, expected, rtol=0.06, atol=0.02)
    # Also verify each adapter alone, so cancellation or a larger factor cannot hide one loss.
    for down, up in factors:
        old_hook = baseline.LinearDelta(linear, down, up)
        new_hook = adapters.LinearDelta(linear, down, up)
        old_single = baseline.run_with_hooks([old_hook], unfused)
        new_single = adapters.run_with_hooks([new_hook], lambda: adapters._fused_mlp_chunk(mlp, x, new_hook))
        assert new_single is not NotImplemented and calls[-1]
        old_delta = old_single.float() - base_unfused.float()
        new_delta = new_single.float() - base_fused.float()
        single_signal = old_delta.norm().item()
        assert old_delta.abs().max().item() > 0.0001 and single_signal > 0
        assert (new_delta - old_delta).norm().item() / single_signal <= 0.2


def test_native_patcher_object_forward_survives_temporary_injection():
    from comfy.model_patcher import ModelPatcher
    model = nn.Module()
    model.layer = nn.Linear(1, 1, bias=False)
    model.layer.weight.data.fill_(1)
    patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    base = model.layer.forward
    def custom(x):
        return base(x) + 7
    patcher.add_object_patch("layer.forward", custom)
    patcher.patch_model(load_weights=False)
    hook = adapters.LinearDelta(model.layer, torch.ones(1, 1), torch.ones(1, 1))
    with adapters.patcher_adapters(patcher, [hook], []):
        patcher.inject_model()
        torch.testing.assert_close(model.layer(torch.ones(1, 1)), torch.full((1, 1), 9.0))
    assert model.layer.forward is custom
    assert patcher.object_patches["layer.forward"] is custom


def test_native_patcher_partial_injection_and_namespace_cleanup():
    from comfy.model_patcher import ModelPatcher
    from comfy.patcher_extension import PatcherInjection
    model = nn.Module()
    model.layer = nn.Linear(1, 1)
    patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    existing = PatcherInjection(lambda p: None, lambda p: None)
    patcher.set_injections("vts_h3_ic_adapters", [existing])
    registry = patcher.injections
    first = adapters.LinearDelta(model.layer, torch.ones(1, 1), torch.ones(1, 1))
    class Failed:
        def inject(self):
            raise RuntimeError("partial")
        def eject(self):
            pass
    with pytest.raises(RuntimeError, match="partial"):
        with adapters.patcher_adapters(patcher, [first, Failed()], []):
            patcher.inject_model()
    assert patcher.injections is registry
    assert patcher.get_injections("vts_h3_ic_adapters") == [existing]
    assert first.original is None and first._cached_factors is None
    assert "forward" not in model.layer.__dict__
    assert not patcher.is_injected and not patcher.skip_injection


def test_native_patcher_skip_injection_is_preserved():
    from comfy.model_patcher import ModelPatcher
    model = nn.Linear(1, 1)
    patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    patcher.skip_injection = True
    with pytest.raises(ValueError, match="injections"):
        with adapters.patcher_adapters(patcher, [], []):
            pass
    assert patcher.skip_injection and not patcher.is_injected and not patcher.injections


def test_unsupported_fused_path_reuses_fc1_and_keeps_all_adapters(monkeypatch):
    from contextlib import contextmanager
    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops

    class Linear(nn.Linear, comfy.ops.MixedPrecisionOp):
        _full_precision_mm = False

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(2, 4, bias=False)
            self.fc2 = Linear(2, 2, bias=False)
            self.calls = 0
        def forward(self, x):
            self.calls += 1
            return comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")

    MLP.__module__ = "comfy.ldm.minimax.model"
    mlp = MLP()
    mlp.fc1.weight.data.fill_(0.2)
    mlp.fc2.weight.data.fill_(0.3)
    x = torch.tensor([[0.4, -0.2], [0.8, 0.3], [-0.1, 0.5]])
    factors = [(torch.full((1, 2), value), torch.full((2, 1), value))
               for value in (0.25, -0.3, 0.4)]
    fc1_hook = adapters.LinearDelta(mlp.fc1, torch.ones(1, 2) * 0.15, torch.ones(4, 1) * 0.15)
    hooks = [fc1_hook] + [adapters.LinearDelta(mlp.fc2, down, up) for down, up in factors]
    hidden = F.linear(x, mlp.fc1.weight) + F.linear(F.linear(x, fc1_hook.down), fc1_hook.up)
    gate, value = hidden.chunk(2, dim=-1)
    activated = F.silu(gate) * value
    expected = F.linear(activated, mlp.fc2.weight)
    for down, up in factors:
        expected = expected + F.linear(F.linear(activated, down), up)
    @contextmanager
    def cast(*args, **kwargs):
        yield mlp.fc2.weight, None
    monkeypatch.setattr(comfy.quant_ops, "QuantizedTensor", torch.Tensor)
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    monkeypatch.setattr(comfy.ops, "run_every_op", lambda: None)
    monkeypatch.setattr(comfy.ops, "CastBiasWeightContext", cast)
    monkeypatch.setattr(comfy.ops, "_try_quantized_linear_input_act", lambda *a: NotImplemented)
    fc1_calls = []
    mlp.fc1.register_forward_hook(lambda *a: fc1_calls.append(1))
    def call():
        wrapped = adapters._bounded_mlp_forward(mlp, mlp.forward, hooks[1])
        return wrapped(x)
    result = adapters.run_with_hooks(hooks, call)
    assert len(fc1_calls) == 1
    # The recognized optimized wrapper avoids invoking the outer forward again.
    assert mlp.calls == 0
    torch.testing.assert_close(result, expected)


def test_adapter_delta_is_released_before_next_update(monkeypatch):
    import weakref
    layer = nn.Linear(2, 3, bias=False)
    hooks = [adapters.LinearDelta(layer, torch.ones(1, 2), torch.ones(3, 1), strength=0.5),
             adapters.LinearDelta(layer, torch.ones(1, 2), torch.ones(3, 1), strength=-0.25)]
    original_linear = adapters.F.linear
    calls, previous_delta = [], []
    def observe(x, weight, *args, **kwargs):
        if len(calls) == 2:
            assert previous_delta[0]() is None, "previous full-width delta was retained"
        value = original_linear(x, weight, *args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            previous_delta.append(weakref.ref(value))
        return value
    # The base is evaluated before observing the adapter-only linear calls.
    x = torch.ones(4, 2)
    base = layer(x)
    monkeypatch.setattr(adapters.F, "linear", observe)
    result = adapters.run_with_hooks(hooks, lambda: hooks[0].apply(base, x))
    torch.testing.assert_close(result, base + 0.5)
    assert len(calls) == 4
