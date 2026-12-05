"""CPU checks for the independent H3 adapter mapping and hook lifecycle."""

import importlib.util
from pathlib import Path

import pytest
import torch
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
