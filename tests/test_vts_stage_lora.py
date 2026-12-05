"""CPU regression coverage for stage-local standard and Sharp bypass hooks."""
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent.parent))
from comfy.cli_args import args
args.cpu = True
import comfy.model_management

spec = importlib.util.spec_from_file_location("vts_stage_lora_test", ROOT / "py/vtsUtils/vts_stage_lora.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class Diffusion(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.use_adaln_curves = True
        self.register_buffer("adaln_t_table", table)
        self.blocks = nn.ModuleList([nn.Module() for _ in range(2)])
        for block in self.blocks:
            block.adaln_proj = nn.Module()
            block.adaln_proj.linear = nn.Linear(8, 3, bias=False)

    def _time_embedding(self, unique_t, device, dtype):
        pos = torch.tensor(unique_t, dtype=torch.float32, device=device).clamp(0, 1) * 1024
        low = pos.floor().long().clamp(max=1023)
        return torch.lerp(self.adaln_t_table[low], self.adaln_t_table[low + 1], (pos - low).unsqueeze(-1))


class Model:
    def __init__(self, table):
        self.model = nn.Module()
        self.model.diffusion_model = Diffusion(table)
        self.model_options = {}

    def clone(self):
        clone = object.__new__(Model)
        clone.model = self.model
        clone.model_options = {}
        return clone


class StandardAdapter(stage.WeightAdapterBase):
    def __init__(self):
        self.weights = (torch.ones(3, 8),)

    def h(self, x, base_out):
        return torch.nn.functional.linear(x, self.weights[0]) * self.multiplier


@pytest.fixture
def setup(monkeypatch):
    table = torch.arange(1025 * 8, dtype=torch.float32).reshape(1025, 8) / 8192
    monkeypatch.setattr(stage, "_REFERENCE_TABLE_SHA256", hashlib.sha256(table.numpy().tobytes()).hexdigest())
    monkeypatch.setattr(stage.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stage.comfy.lora, "model_lora_keys_unet", lambda *args: {})
    monkeypatch.setattr(stage.comfy.lora_convert, "convert_lora", lambda x: x)
    monkeypatch.setattr(stage.comfy.lora, "load_lora", lambda tensors, keys: {
        "diffusion_model.blocks.0.adaln_proj.linear.weight": StandardAdapter()} if "standard" in tensors else {})
    monkeypatch.setattr(stage.folder_paths, "get_full_path_or_raise", lambda kind, name: name)
    monkeypatch.setattr(stage.comfy.patcher_extension, "add_wrapper_with_key",
                        lambda kind, key, wrapper, options, **kwargs: options.update(wrapper=wrapper))
    tensors = {}
    for index in range(2):
        prefix = f"transformer.transformer_blocks.{index}.adaln_proj.linear.curve_"
        tensors[prefix + "A.weight"] = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 10
        tensors[prefix + "B.weight"] = torch.tensor([[1., 2.], [-1., 3.], [2., -2.]])
    files = {"sharp": tensors, "normal": {"standard": torch.tensor(1)}}
    monkeypatch.setattr(stage.comfy.utils, "load_torch_file", lambda path, **kwargs: files[path])
    return table, files


def sample(model, executor):
    return model.model_options["wrapper"](executor)


def test_mixed_stages_math_and_cleanup(setup):
    table, files = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    weight = linear.weight.detach().clone()
    x = table[100:102]
    base = linear(x).detach()
    prepared, select = stage.prepare_stage_loras(model, [("normal", 0.5, 1), ("sharp", 0.25, 1)],
                                                 [("sharp", -0.5, 1)], switch_stages=True)
    prefix = "transformer.transformer_blocks.0.adaln_proj.linear.curve_"
    a, b = files["sharp"][prefix + "A.weight"], files["sharp"][prefix + "B.weight"]
    delta = x @ (b @ a).T
    def forward():
        assert linear.comfy_force_forward
        first = linear(x)
        select(1)
        second = linear(x)
        return first, second
    first, second = sample(prepared, forward)
    torch.testing.assert_close(first, base + 0.5 * x.sum(-1, keepdim=True) + 0.25 * delta)
    torch.testing.assert_close(second, base - 0.5 * delta)
    torch.testing.assert_close(linear(x), base)
    torch.testing.assert_close(linear.weight, weight)
    assert not linear.comfy_force_forward


def test_alternate_basis_uses_exact_model_time_and_restores(setup, monkeypatch):
    reference, files = setup
    monkeypatch.setattr(stage, "_reference_table", lambda name: reference)
    model = Model(reference.flip(0).clone())
    dm = model.model.diffusion_model
    linear = dm.blocks[0].adaln_proj.linear
    original = dm._time_embedding
    prepared, _ = stage.prepare_stage_loras(model, [("sharp", 0.5, 0)])
    times = [0.0, 0.12345, 1.0]
    own = original(times, torch.device("cpu"), torch.float32)
    base = linear(own).detach()
    p = "transformer.transformer_blocks.0.adaln_proj.linear.curve_"
    weight = files["sharp"][p + "B.weight"] @ files["sharp"][p + "A.weight"]
    def forward():
        x = dm._time_embedding(times, torch.device("cpu"), torch.float32)
        return linear(x)
    result = sample(prepared, forward)
    pos = torch.tensor(times) * 1024
    lo = pos.floor().long().clamp(max=1023)
    coords = torch.lerp(reference[lo], reference[lo + 1], (pos - lo).unsqueeze(-1))
    torch.testing.assert_close(result, base + 0.5 * (coords @ weight.T))
    assert dm._time_embedding == original
    with pytest.raises(ValueError, match="model times"):
        sample(prepared, lambda: linear(own))
    assert dm._time_embedding == original


@pytest.mark.parametrize("failure", [RuntimeError("sampling failed"), KeyboardInterrupt()])
def test_cleanup_on_errors_and_cancellation(setup, failure):
    table, _ = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    before = linear.forward
    prepared, _ = stage.prepare_stage_loras(model, [("normal", 1, 0), ("sharp", 1, 0)])
    def fail():
        raise failure
    with pytest.raises(type(failure)):
        sample(prepared, fail)
    assert linear.forward == before and not linear.comfy_force_forward


def test_partial_injection_cleanup(setup, monkeypatch):
    table, _ = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    before = linear.forward
    prepared, _ = stage.prepare_stage_loras(model, [("normal", 1, 0), ("sharp", 1, 0)])
    original = stage._CurveHook.inject
    def fail_after_injection(hook):
        original(hook)
        raise RuntimeError("partial injection")
    monkeypatch.setattr(stage._CurveHook, "inject", fail_after_injection)
    with pytest.raises(RuntimeError, match="partial injection"):
        sample(prepared, lambda: None)
    assert linear.forward == before and not linear.comfy_force_forward


@pytest.mark.parametrize("damage, message", [
    ("missing", "missing an A/B pair"), ("gap", "contiguous"),
    ("shape", "dimensions"), ("extra", "unexpected tensor"),
    ("full", "pruned H3"), ("basis", "8-dimensional"),
    ("strength", "finite strength"),
])
def test_rejects_bad_curve_before_injection(setup, damage, message):
    table, files = setup
    model = Model(table)
    tensors = files["sharp"]
    key = "transformer.transformer_blocks.0.adaln_proj.linear.curve_A.weight"
    strength = 1
    if damage == "missing": del tensors[key]
    elif damage == "gap":
        tensors.update({k.replace("blocks.1.", "blocks.3."): v for k, v in list(tensors.items()) if "blocks.1." in k})
        for k in list(tensors):
            if "blocks.1." in k: del tensors[k]
    elif damage == "shape": tensors[key] = torch.ones(2, 7)
    elif damage == "extra": tensors["unexpected"] = torch.ones(1)
    elif damage == "full": model.model.diffusion_model.use_adaln_curves = False
    elif damage == "basis": model.model.diffusion_model.adaln_t_table = torch.zeros(2, 8)
    elif damage == "strength": strength = float("nan")
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    before = linear.forward
    with pytest.raises(ValueError, match=message):
        stage.prepare_stage_loras(model, [("sharp", strength, 0)])
    assert linear.forward == before


def test_empty_zero_and_standard_paths(setup):
    table, _ = setup
    model = Model(table)
    assert stage.prepare_stage_loras(model, [("sharp", 0, 1)]) == (model, None)
    patched, selector = stage.prepare_stage_loras(model, [("normal", 1, 0)])
    assert selector is None
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    x = torch.ones(1, 8)
    base = linear(x)
    torch.testing.assert_close(sample(patched, lambda: linear(x)), base + 8)


def test_repeated_curve_and_existing_force_forward(setup):
    table, files = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    linear.comfy_force_forward = True
    x = table[5:6]
    base = linear(x)
    p = "transformer.transformer_blocks.0.adaln_proj.linear.curve_"
    delta = x @ (files["sharp"][p + "B.weight"] @ files["sharp"][p + "A.weight"]).T
    patched, _ = stage.prepare_stage_loras(model, [("sharp", 0.25, 0), ("sharp", 0.5, 0)])
    torch.testing.assert_close(sample(patched, lambda: linear(x)), base + 0.75 * delta)
    assert linear.comfy_force_forward is True


def test_reference_checkpoint_table_is_verified(setup, tmp_path, monkeypatch):
    table, _ = setup
    path = tmp_path / "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    save_file({"adaln_t_table": table}, str(path))
    monkeypatch.setattr(stage.folder_paths, "get_filename_list", lambda kind: ["h3/" + path.name])
    monkeypatch.setattr(stage.folder_paths, "get_full_path_or_raise", lambda kind, name: str(path))
    torch.testing.assert_close(stage._reference_table("sharp"), table)
    save_file({"adaln_t_table": table + 1}, str(path))
    with pytest.raises(ValueError, match="verified reference"):
        stage._reference_table("sharp")


def test_ordinary_unrecognized_format_keeps_existing_error(setup):
    table, files = setup
    files["unknown"] = {"unrecognized": torch.ones(1)}
    with pytest.raises(ValueError, match="no applicable model adapters"):
        stage.prepare_stage_loras(Model(table), [("unknown", 1, 0)])
