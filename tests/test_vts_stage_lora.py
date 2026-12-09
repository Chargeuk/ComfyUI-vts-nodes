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


def test_stage_residency_transfers_shared_once_and_preserves_order(setup, monkeypatch):
    table, files = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    x = torch.ones(1, 8)
    baseline = linear(x).detach()
    events, resident_ids, hooks = [], set(), []

    class OrderedAdapter(stage.WeightAdapterBase):
        def __init__(self, label):
            self.label = label
            self.weights = (torch.ones(3, 8),)
        def h(self, value, base_out):
            return torch.nn.functional.linear(value, self.weights[0]) * self.multiplier
        def g(self, value):
            return value * {"shared": 2, "first": 3, "second": 4}[self.label]

    for name in ("shared", "first", "second"):
        files[name] = {"name": name}
    def load(tensors, keys):
        return {"diffusion_model.blocks.0.adaln_proj.linear.weight": OrderedAdapter(tensors["name"])}
    monkeypatch.setattr(stage.comfy.lora, "load_lora", load)
    def move(hook, device, dtype=None):
        tensor = hook.adapter.weights[0]
        if id(tensor) in resident_ids:
            events.append(("reuse", hook.adapter.label, id(tensor)))
            return
        copied = tensor.clone()
        resident_ids.add(id(copied))
        hook.adapter.weights = (copied,)
        events.append(("upload", hook.adapter.label, id(copied)))
    monkeypatch.setattr(stage.BypassForwardHook, "_move_adapter_weights_to_device", move)
    original_inject, original_eject = stage._StageHook.inject, stage._StageHook.eject
    original_deactivate = stage._StageHook.deactivate
    def inject(hook):
        hooks.append(hook)
        original_inject(hook)
        events.append(("injected", hook.adapter.label))
    def eject(hook):
        original_eject(hook)
        events.append(("ejected", hook.adapter.label))
        assert hook.adapter.weights is hook._cpu_weights
    def deactivate(hook):
        original_deactivate(hook)
        events.append(("deactivated", hook.adapter.label))
        assert hook.adapter.weights is hook._cpu_weights
    monkeypatch.setattr(stage._StageHook, "inject", inject)
    monkeypatch.setattr(stage._StageHook, "eject", eject)
    monkeypatch.setattr(stage._StageHook, "deactivate", deactivate)
    prepared, select = stage.prepare_stage_loras(model, [("shared", 1, 0), ("first", 1, 0)],
                                                 [("second", 1, 0), ("shared", 0.5, 0)], switch_stages=True)
    def execute():
        assert [item[:2] for item in events if item[0] == "upload"] == [("upload", "shared"), ("upload", "first")]
        first = linear(x)
        select(1)
        second = linear(x)
        return first, second
    first, second = sample(prepared, execute)
    torch.testing.assert_close(first, ((baseline + 8) * 2 + 8) * 3)
    torch.testing.assert_close(second, ((baseline + 8) * 4 + 4) * 2)
    assert [item[:2] for item in events if item[0] == "upload"] == [
        ("upload", "shared"), ("upload", "first"), ("upload", "second")]
    shared_upload = next(item[2] for item in events if item[:2] == ("upload", "shared"))
    assert next(item[2] for item in events if item[:2] == ("reuse", "shared")) == shared_upload
    second_upload = next(i for i, event in enumerate(events) if event[:2] == ("upload", "second"))
    assert [event[:2] for event in events[:second_upload] if event[0] == "deactivated"] == [
        ("deactivated", "shared"), ("deactivated", "first")]
    assert not [event for event in events[:second_upload] if event[0] == "ejected"]
    assert all(hook.adapter.weights is hook._cpu_weights for hook in hooks)
    assert not getattr(linear, "comfy_force_forward", False)


@pytest.mark.parametrize("first,second", [([], [("normal", 1, 0)]), ([("normal", 1, 0)], [])])
def test_stage_residency_empty_side_and_cleanup(setup, first, second):
    table, _ = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    x = torch.ones(1, 8)
    base = linear(x).detach()
    prepared, select = stage.prepare_stage_loras(model, first, second, switch_stages=True)
    def execute():
        a = linear(x)
        select(1)
        b = linear(x)
        return a, b
    a, b = sample(prepared, execute)
    torch.testing.assert_close(a, base + (8 if first else 0))
    torch.testing.assert_close(b, base + (8 if second else 0))
    assert not getattr(linear, "comfy_force_forward", False)


def test_stage_residency_matching_duplicate_occurrences(setup, monkeypatch):
    table, files = setup
    files["other"] = {"standard": torch.tensor(1)}
    model = Model(table)
    seen = []
    original = stage._shared_weights
    def match(source, target):
        result = original(source, target)
        seen.append((source, target, result))
        return result
    monkeypatch.setattr(stage, "_shared_weights", match)
    prepared, select = stage.prepare_stage_loras(model,
        [("normal", 1, 0), ("normal", 1, 0), ("other", 1, 0)],
        [("normal", 1, 0), ("other", 1, 0), ("normal", 1, 0)], switch_stages=True)
    sample(prepared, lambda: select(1))
    assert len(seen) == 3
    assert len({id(source) for source, _, _ in seen}) == 3
    assert len({id(target) for _, target, _ in seen}) == 3
    assert all(result is not None for _, _, result in seen)


@pytest.mark.parametrize("failure", [RuntimeError("stage 2 failed"), KeyboardInterrupt()])
def test_stage_transition_failure_cleans_partial_stack(setup, monkeypatch, failure):
    table, files = setup
    files["second"] = {"standard": torch.tensor(1)}
    files["third"] = {"standard": torch.tensor(1)}
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    original = stage._StageHook.acquire
    count = [0]
    def acquire(hook):
        original(hook)
        count[0] += 1
        if count[0] == 2:
            raise failure
    monkeypatch.setattr(stage._StageHook, "acquire", acquire)
    prepared, select = stage.prepare_stage_loras(model, [("normal", 1, 0)],
                                                 [("second", 1, 0), ("third", 1, 0)], switch_stages=True)
    def execute():
        with pytest.raises(type(failure)):
            select(1)
        # Even if an executor catches the transition exception, no partial stack remains.
        assert not getattr(linear, "comfy_force_forward", False)
    sample(prepared, execute)
    assert not getattr(linear, "comfy_force_forward", False)


@pytest.mark.parametrize("failure", [RuntimeError("failed"), KeyboardInterrupt()])
@pytest.mark.parametrize("after_switch", [False, True])
def test_draft_failure_restores_weights_and_original_forward(setup, monkeypatch, failure, after_switch):
    table, files = setup
    files["second"] = {"standard": torch.tensor(1)}
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    original = linear.forward
    def custom(x):
        return original(x) + 1
    linear.forward = custom
    linear.comfy_force_forward = True
    seen = []
    initial = stage._StageHook.inject
    def inject(hook):
        seen.append(hook)
        return initial(hook)
    monkeypatch.setattr(stage._StageHook, "inject", inject)
    prepared, select = stage.prepare_stage_loras(model, [("normal", 1, 0)],
                                                 [("second", 1, 0)], switch_stages=True)
    def execute():
        if after_switch:
            select(1)
        raise failure
    with pytest.raises(type(failure)):
        sample(prepared, execute)
    assert linear.forward is custom and linear.comfy_force_forward is True
    assert all(hook.adapter.weights is hook._cpu_weights and hook.original_forward is None for hook in seen)


def test_draft_alternate_basis_curve_survives_stage_transition(setup, monkeypatch):
    reference, files = setup
    monkeypatch.setattr(stage, "_reference_table", lambda name: reference)
    model = Model(reference.flip(0).clone())
    dm = model.model.diffusion_model
    original = dm._time_embedding
    linear = dm.blocks[0].adaln_proj.linear
    times = [0.2, 0.6]
    own = original(times, torch.device("cpu"), torch.float32)
    base = linear(own).detach()
    p = "transformer.transformer_blocks.0.adaln_proj.linear.curve_"
    weight = files["sharp"][p + "B.weight"] @ files["sharp"][p + "A.weight"]
    pos = torch.tensor(times) * 1024
    lo = pos.floor().long().clamp(max=1023)
    coords = torch.lerp(reference[lo], reference[lo + 1], (pos - lo).unsqueeze(-1))
    delta = coords @ weight.T
    prepared, select = stage.prepare_stage_loras(model, [("sharp", 0.25, 0)],
                                                 [("sharp", 0.5, 0)], switch_stages=True)
    def execute():
        a = linear(dm._time_embedding(times, torch.device("cpu"), torch.float32))
        select(1)
        b = linear(dm._time_embedding(times, torch.device("cpu"), torch.float32))
        return a, b
    a, b = sample(prepared, execute)
    torch.testing.assert_close(a, base + 0.25 * delta)
    torch.testing.assert_close(b, base + 0.5 * delta)
    assert dm._time_embedding == original
    assert not getattr(linear, "comfy_force_forward", False)


def test_custom_bypass_adapter_remains_composed_across_stages(setup, monkeypatch):
    table, files = setup
    files["custom"] = {"custom": torch.ones(1)}
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    x = torch.ones(1, 8)
    base = linear(x).detach()
    class Custom(stage.WeightAdapterBase):
        def __init__(self):
            self.weights = (torch.ones(1),)
        def bypass_forward(self, original, value, *args, **kwargs):
            return original(value * 2, *args, **kwargs) + self.weights[0] * self.multiplier
    monkeypatch.setattr(stage.comfy.lora, "load_lora", lambda tensors, keys: {
        "diffusion_model.blocks.0.adaln_proj.linear.weight": Custom()} if "custom" in tensors else {
        "diffusion_model.blocks.0.adaln_proj.linear.weight": StandardAdapter()})
    prepared, select = stage.prepare_stage_loras(model, [("custom", 1, 0)],
                                                 [("normal", 0.5, 0)], switch_stages=True)
    def execute():
        a = linear(x)
        select(1)
        b = linear(x)
        return a, b
    a, b = sample(prepared, execute)
    torch.testing.assert_close(a, 2 * base + 1)
    torch.testing.assert_close(b, base + 4)


def test_equal_draft_stacks_restore_cpu_sources_without_stage_switch(setup, monkeypatch):
    table, _ = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    seen = []
    original = stage._StageHook.inject
    def inject(hook):
        seen.append(hook)
        return original(hook)
    monkeypatch.setattr(stage._StageHook, "inject", inject)
    stack = [("normal", 1, 0)]
    patched, select = stage.prepare_stage_loras(model, stack, stack, switch_stages=True)
    assert select is None
    sample(patched, lambda: linear(torch.ones(1, 8)))
    assert len(seen) == 1 and seen[0].adapter.weights is seen[0]._cpu_weights
    assert not getattr(linear, "comfy_force_forward", False)
    assert stage.prepare_stage_loras(model, [], [], switch_stages=True) == (model, None)


@pytest.mark.parametrize("curve", [False, True])
def test_draft_eject_never_copies_weights_to_cpu(setup, monkeypatch, curve):
    table, _ = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    if curve:
        hook = stage._CurveHook(linear, torch.ones(3, 8), 1, 0, [0], draft=True)
    else:
        hook = stage._StageHook(linear, StandardAdapter(), 1, 0, [0], draft=True)
    cpu_weights = hook.adapter.weights
    hook.inject()
    def no_transfer(*args, **kwargs):
        pytest.fail("adapter cleanup attempted a device transfer")
    monkeypatch.setattr(torch.Tensor, "to", no_transfer)
    hook.eject()
    assert hook.adapter.weights is cpu_weights
    assert not getattr(linear, "comfy_force_forward", False)


def test_draft_accepts_bypass_adapter_without_weight_container(setup, monkeypatch):
    table, files = setup
    files["weightless"] = {"weightless": torch.tensor(1)}
    model = Model(table)
    class Weightless(stage.WeightAdapterBase):
        def h(self, x, base_out):
            return torch.ones_like(base_out) * self.multiplier
    monkeypatch.setattr(stage.comfy.lora, "load_lora", lambda tensors, keys: {
        "diffusion_model.blocks.0.adaln_proj.linear.weight": Weightless()})
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    x = torch.ones(1, 8)
    base = linear(x).detach()
    prepared, select = stage.prepare_stage_loras(model, [("weightless", 1, 0)], [], switch_stages=True)
    def execute():
        first = linear(x)
        select(1)
        second = linear(x)
        return first, second
    first, second = sample(prepared, execute)
    torch.testing.assert_close(first, base + 1)
    torch.testing.assert_close(second, base)
    assert not getattr(linear, "comfy_force_forward", False)


def test_shared_single_tensor_weight_container(setup):
    table, _ = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    source, target = StandardAdapter(), StandardAdapter()
    source.weights = torch.ones(3, 8)
    target.weights = torch.ones(3, 8)
    first = stage._StageHook(linear, source, 1, 0, [0], draft=True)
    second = stage._StageHook(linear, target, 0.5, 1, [0], draft=True)
    resident = torch.ones(3, 8)
    source.weights = resident
    assert stage._shared_weights(first, second) is resident
    second.adapter.weights = torch.zeros(3, 8)
    target_original = second._cpu_weights
    second.eject()
    assert second.adapter.weights is target_original


@pytest.mark.parametrize("failure", [RuntimeError("upload failed"), KeyboardInterrupt()])
def test_draft_partial_upload_restores_original_cpu_weights(setup, monkeypatch, failure):
    table, files = setup
    files["other"] = {"standard": torch.tensor(1)}
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    seen = []
    def fail_move(hook, device, dtype=None):
        seen.append(hook)
        hook.adapter.weights = tuple(weight.clone() for weight in hook.adapter.weights)
        raise failure
    monkeypatch.setattr(stage._StageHook, "_move_adapter_weights_to_device", fail_move)
    prepared, _ = stage.prepare_stage_loras(model, [("normal", 1, 0)],
                                            [("other", 1, 0)], switch_stages=True)
    with pytest.raises(type(failure)):
        sample(prepared, lambda: pytest.fail("sampling started after upload failed"))
    assert seen[0].adapter.weights is seen[0]._cpu_weights
    assert seen[0].original_forward is None
    assert not getattr(linear, "comfy_force_forward", False)


def test_stage_selection_outside_sampling_does_not_inject(setup):
    table, _ = setup
    model = Model(table)
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    x = torch.ones(1, 8)
    base = linear(x).detach()
    prepared, select = stage.prepare_stage_loras(model, [("normal", 1, 0)], [], switch_stages=True)
    select(1)
    assert "forward" not in linear.__dict__ and "comfy_force_forward" not in linear.__dict__
    torch.testing.assert_close(sample(prepared, lambda: linear(x)), base)
    select(0)
    assert not getattr(linear, "comfy_force_forward", False)
    torch.testing.assert_close(sample(prepared, lambda: linear(x)), base + 8)


def test_inactive_only_targets_keep_baseline_force_forward_path(setup, monkeypatch):
    import comfy.ops
    table, files = setup
    files["second"] = {"second": torch.tensor(1)}
    model = Model(table)
    first = model.model.diffusion_model.blocks[0].adaln_proj.linear
    second = model.model.diffusion_model.blocks[1].adaln_proj.linear
    x = torch.ones(1, 8)
    first_base, second_base = first(x).detach(), second(x).detach()
    monkeypatch.setattr(stage.comfy.lora, "load_lora", lambda tensors, keys: {
        ("diffusion_model.blocks.1.adaln_proj.linear.weight" if "second" in tensors else
         "diffusion_model.blocks.0.adaln_proj.linear.weight"): StandardAdapter()})
    # Native linear_input_act would use its fused branch without force_forward.
    monkeypatch.setattr(comfy.ops, "_fp16_linear_wanted", lambda value: True)
    monkeypatch.setattr(comfy.ops, "CastBiasWeightContext",
                        lambda *a, **k: pytest.fail("inactive-only target took the fused branch"))
    prepared, select = stage.prepare_stage_loras(model, [("normal", 1, 0)],
                                                 [("second", 1, 0)], switch_stages=True)
    def execute():
        assert first.comfy_force_forward and second.comfy_force_forward
        first_stage = (comfy.ops.linear_input_act(first, x, None),
                       comfy.ops.linear_input_act(second, x, None))
        select(1)
        assert first.comfy_force_forward and second.comfy_force_forward
        second_stage = (comfy.ops.linear_input_act(first, x, None),
                        comfy.ops.linear_input_act(second, x, None))
        return first_stage, second_stage
    a, b = sample(prepared, execute)
    torch.testing.assert_close(a[0], first_base + 8)
    torch.testing.assert_close(a[1], second_base)
    torch.testing.assert_close(b[0], first_base)
    torch.testing.assert_close(b[1], second_base + 8)
    assert first.comfy_force_forward is False and second.comfy_force_forward is False


def test_draft_materializes_file_tensors_once_and_reuses_them(setup, monkeypatch):
    table, files = setup
    model = Model(table)
    source = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    source.untyped_storage()._comfy_source_path = "/synthetic/backing.safetensors"
    source.untyped_storage()._comfy_tensor_file_slice = object()
    files["shared"] = {"payload": source}
    loads, prepared = [], []
    def load_file(path, **kwargs):
        loads.append(path)
        return files[path]
    def convert(tensors):
        value = tensors.pop("payload")
        tensors["standard"] = value
        return tensors
    class Adapter(stage.WeightAdapterBase):
        def __init__(self, value):
            self.weights = (value,)
        def h(self, x, base_out):
            return torch.nn.functional.linear(x, self.weights[0]) * self.multiplier
    def load_adapter(tensors, keys):
        prepared.append(tensors["standard"])
        return {"diffusion_model.blocks.0.adaln_proj.linear.weight": Adapter(tensors["standard"])}
    monkeypatch.setattr(stage.comfy.utils, "load_torch_file", load_file)
    monkeypatch.setattr(stage.comfy.lora_convert, "convert_lora", convert)
    monkeypatch.setattr(stage.comfy.lora, "load_lora", load_adapter)
    patched, select = stage.prepare_stage_loras(model, [("shared", 1, 0), ("shared", 0.5, 0)],
                                                [("shared", 0.25, 0)], switch_stages=True)
    assert select is not None and patched is not model
    assert loads == ["shared"] and len(prepared) == 3
    assert all(item is prepared[0] for item in prepared)
    assert prepared[0].data_ptr() != source.data_ptr()
    assert prepared[0].device.type == "cpu"
    assert prepared[0].untyped_storage()._comfy_source_path == "/synthetic/backing.safetensors"
    assert not hasattr(prepared[0].untyped_storage(), "_comfy_tensor_file_slice")
    assert files["shared"]["payload"] is source
    torch.testing.assert_close(prepared[0], source)


def test_refinement_plain_updates_match_native_bypass_and_release(monkeypatch):
    from comfy.weight_adapter.lora import LoRAAdapter
    from vts_refine_lora import RefinementInjection, _RefineDelta, optimized_hooks

    monkeypatch.setattr(stage.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    torch.manual_seed(100)
    layer = nn.Linear(8, 6)
    x = torch.randn(4101, 8)
    weights = [(torch.randn(6, 3), torch.randn(3, 8), 1.5, None, None, None),
               (torch.randn(6, 2), torch.randn(2, 8), None, None, None, None)]
    def hooks():
        return [stage._StageHook(layer, LoRAAdapter(set(), values), strength, None, [0], True)
                for values, strength in zip(weights, (0.25, -0.5))]
    legacy = hooks()
    for hook in legacy:
        hook.inject()
    expected = layer(x)
    for hook in reversed(legacy):
        hook.eject()
    original = layer(x)
    assert not torch.equal(expected, original)
    prepared = optimized_hooks(hooks(), stage._StageHook)
    assert all(isinstance(hook, _RefineDelta) for hook in prepared)
    block = nn.Sequential(layer)
    manager = RefinementInjection(prepared, [block])
    manager.inject()
    try:
        torch.testing.assert_close(block(x), expected, rtol=1e-5, atol=2e-6)
        assert len(manager.leaders[layer].group) == 2
    finally:
        manager.eject()
    assert all(hook._cached_factors is None and not hook._scope for hook in prepared)
    torch.testing.assert_close(layer(x), original)
    assert layer.comfy_force_forward is False


def test_refinement_mixed_target_retains_native_hook_order_and_cpu_weights(monkeypatch):
    from comfy.weight_adapter.lora import LoRAAdapter
    from vts_refine_lora import RefinementInjection, optimized_hooks

    monkeypatch.setattr(stage.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    layer = nn.Linear(8, 3)
    class Transform(StandardAdapter):
        def g(self, output):
            return output * 2
    up, down = torch.ones(3, 2), torch.ones(2, 8)
    def hooks():
        return [stage._StageHook(layer, LoRAAdapter(set(), (up, down, None, None, None, None)), .5, None, [0], True),
                stage._StageHook(layer, Transform(), 1, None, [0], True),
                stage._StageHook(layer, LoRAAdapter(set(), (up, down, None, None, None, None)), -.25, None, [0], True)]
    x = torch.randn(4, 8)
    legacy = hooks()
    for hook in legacy:
        hook.inject()
    expected = layer(x)
    for hook in reversed(legacy):
        hook.eject()
    chosen = hooks()
    assert optimized_hooks(chosen, stage._StageHook) == chosen
    sources = [hook.adapter.weights for hook in chosen]
    manager = RefinementInjection(chosen, [])
    manager.inject()
    try:
        torch.testing.assert_close(layer(x), expected)
        raise KeyboardInterrupt()
    except KeyboardInterrupt:
        pass
    finally:
        manager.eject()
    assert all(hook.adapter.weights is source for hook, source in zip(chosen, sources))
    assert layer.comfy_force_forward is False


def test_refinement_block_scope_reuses_factors_and_clears_on_error(monkeypatch):
    from comfy.weight_adapter.lora import LoRAAdapter
    from vts_refine_lora import RefinementInjection, optimized_hooks

    monkeypatch.setattr(stage.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 3)
        def forward(self, x, fail=False):
            a = self.linear(x)
            b = self.linear(x)
            if fail:
                raise RuntimeError("block failed")
            return a + b
    block = Block()
    weights = (torch.randn(3, 2), torch.randn(2, 8), None, None, None, None)
    hook = stage._StageHook(block.linear, LoRAAdapter(set(), weights), 1, None, [0], True)
    chosen = optimized_hooks([hook], stage._StageHook)
    calls = []
    original_to = torch.Tensor.to
    def counting_to(tensor, *args, **kwargs):
        if tensor is chosen[0].down or tensor is chosen[0].up:
            calls.append(tensor)
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", counting_to)
    manager = RefinementInjection(chosen, [block])
    manager.inject()
    calls.clear()  # Count per-block conversions, excluding injection-time dtype setup.
    try:
        with pytest.raises(RuntimeError, match="block failed"):
            block(torch.randn(5, 8), fail=True)
        assert len(calls) == 2
        assert chosen[0]._cached_factors is None and not chosen[0]._scope
    finally:
        manager.eject()
    assert chosen[0]._cached_factors is None


def test_refinement_mlp_scope_uses_compatible_path_and_skips_foreign(monkeypatch):
    from comfy.weight_adapter.lora import LoRAAdapter
    import vts_refine_lora as refine
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 8)
        def forward(self, x):
            return self.fc2(self.fc1(x))
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP()
        def forward(self, x):
            return self.mlp(x)
    block = Block()
    weights = (torch.ones(8, 1), torch.ones(1, 8), None, None, None, None)
    hook = stage._StageHook(block.mlp.fc2, LoRAAdapter(set(), weights), .1, None, [0], True)
    selected = refine.optimized_hooks([hook], stage._StageHook)
    calls = []
    def bounded(mlp, original, fc2_hook):
        calls.append(fc2_hook)
        return lambda x: original(x)
    monkeypatch.setattr(refine, "_bounded_mlp_forward", bounded)
    manager = refine.RefinementInjection(selected, [block])
    manager.inject()
    try:
        block(torch.ones(2, 8))
        assert calls == [selected[0]]
        original = block.mlp.fc1.forward
        block.mlp.fc1.forward = lambda x: original(x) + 1
        block(torch.ones(2, 8))
        assert calls == [selected[0]]
    finally:
        manager.eject()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA INT8 kernels")
def test_refinement_real_quantized_fused_adapter_effect(monkeypatch):
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor
    from comfy.weight_adapter.lora import LoRAAdapter
    from vts_h3_ic_adapters import _fused_mlp_chunk
    from vts_refine_lora import RefinementInjection, _RefineDelta, optimized_hooks

    torch.manual_seed(401)
    device = torch.device("cuda")
    mlp = nn.Module()
    mlp.fc1 = nn.Linear(256, 512, bias=False, device=device, dtype=torch.bfloat16)
    layer = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16).Linear(256, 32, bias=False, device=device)
    weight = torch.randn(32, 256, device=device, dtype=torch.bfloat16) * .05
    layer.weight = nn.Parameter(QuantizedTensor.from_float(weight, "TensorWiseINT8Layout"), requires_grad=False)
    layer.quant_format = "int8_tensorwise"
    layer.layout_type = layer.weight._layout_cls
    mlp.fc2 = layer
    x = torch.randn(8, 256, device=device, dtype=torch.bfloat16) * .5
    up, down = torch.randn(32, 4) * .1, torch.randn(4, 256) * .1
    monkeypatch.setattr(stage.comfy.model_management, "get_torch_device", lambda: device)
    def new_hook():
        return stage._StageHook(layer, LoRAAdapter(set(), (up, down, 2.0, None, None, None)), .7, None, [0], True)
    def forward():
        return comfy.ops.linear_input_act(layer, mlp.fc1(x), "swiglu")
    base_fused = forward()
    layer.comfy_force_forward = True
    base_unfused = forward()
    layer.comfy_force_forward = False
    old = new_hook()
    old.inject()
    try:
        expected = forward()
    finally:
        old.eject()
    selected = optimized_hooks([new_hook()], stage._StageHook)
    assert isinstance(selected[0], _RefineDelta)
    manager = RefinementInjection(selected, [])
    manager.inject()
    calls = []
    original = comfy.ops._try_quantized_linear_input_act
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result is not NotImplemented)
        return result
    monkeypatch.setattr(comfy.ops, "_try_quantized_linear_input_act", observe)
    try:
        output = _fused_mlp_chunk(mlp, x, selected[0])
        assert calls == [True] and output is not NotImplemented
        effect = expected.float() - base_unfused.float()
        actual_effect = output.float() - base_fused.float()
        assert effect.abs().max().item() > .0001
        assert (actual_effect - effect).norm().item() / effect.norm().item() <= .2
        torch.testing.assert_close(output, expected, rtol=.06, atol=.02)
    finally:
        manager.eject()
    assert selected[0]._cached_factors is None


def test_refinement_aliased_adapter_uses_native_wrappers():
    from comfy.weight_adapter.lora import LoRAAdapter
    from vts_refine_lora import optimized_hooks
    layer = nn.Linear(8, 3)
    adapter = LoRAAdapter(set(), (torch.ones(3, 2), torch.ones(2, 8), None, None, None, None))
    hooks = [stage._StageHook(layer, adapter, strength, None, [0], True) for strength in (0.5, 1.0)]
    assert optimized_hooks(hooks, stage._StageHook) == hooks


def test_refinement_sampler_cleanup_after_partial_injection(setup, monkeypatch):
    from comfy.weight_adapter.lora import LoRAAdapter
    table, _ = setup
    model = Model(table)
    weights = (torch.ones(3, 2), torch.ones(2, 8), None, None, None, None)
    adapter = LoRAAdapter(set(), weights)
    monkeypatch.setattr(stage.comfy.lora, "load_lora", lambda *args: {
        "diffusion_model.blocks.0.adaln_proj.linear.weight": adapter})
    patched, _ = stage.prepare_stage_loras(model, [("normal", 0.5, 0)])
    linear = model.model.diffusion_model.blocks[0].adaln_proj.linear
    original = linear.forward
    with pytest.raises(RuntimeError, match="cancelled"):
        sample(patched, lambda: (_ for _ in ()).throw(RuntimeError("cancelled")))
    assert linear.forward == original and linear.comfy_force_forward is False
    assert adapter.weights is weights


def test_refinement_partial_injection_restores_prior_hooks(monkeypatch):
    from comfy.weight_adapter.lora import LoRAAdapter
    from vts_refine_lora import RefinementInjection, optimized_hooks
    first, second = nn.Linear(8, 3), nn.Linear(8, 3)
    weights = (torch.ones(3, 2), torch.ones(2, 8), None, None, None, None)
    hooks = [stage._StageHook(layer, LoRAAdapter(set(), weights), 1, None, [0], True)
             for layer in (first, second)]
    chosen = optimized_hooks(hooks, stage._StageHook)
    original = first.forward
    def fail():
        raise RuntimeError("injection failed")
    monkeypatch.setattr(chosen[1], "inject", fail)
    manager = RefinementInjection(chosen, [])
    with pytest.raises(RuntimeError, match="injection failed"):
        manager.inject()
    assert first.forward == original and first.comfy_force_forward is False
    assert all(hook._cached_factors is None and not hook._scope for hook in chosen)


def test_refinement_real_mixed_precision_linear_eligible_and_fused_dispatch(monkeypatch):
    from contextlib import contextmanager
    import comfy.ops
    import comfy.quant_ops
    from comfy.weight_adapter.lora import LoRAAdapter
    from vts_h3_ic_adapters import _fused_mlp_chunk
    from vts_refine_lora import RefinementInjection, _RefineDelta, optimized_hooks

    mlp = nn.Module()
    mlp.fc1 = nn.Linear(4, 8, bias=False)
    layer = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32).Linear(4, 3, bias=False)
    layer.weight = nn.Parameter(torch.full((3, 4), .2), requires_grad=False)
    mlp.fc2 = layer
    assert isinstance(layer, comfy.ops.MixedPrecisionOp) and not isinstance(layer, nn.Linear)
    down, up = torch.full((2, 4), .3), torch.full((3, 2), .4)
    hook = stage._StageHook(layer, LoRAAdapter(set(), (up, down, 2.0, None, None, None)), .5, None, [0], True)
    selected = optimized_hooks([hook], stage._StageHook)
    assert isinstance(selected[0], _RefineDelta)
    calls = []
    @contextmanager
    def cast(*args, **kwargs):
        yield layer.weight, None
    def fused(hidden, weight, bias, *args):
        calls.append(True)
        return torch.nn.functional.linear(comfy.ops._eager_input_act(hidden, "swiglu"), weight, bias)
    monkeypatch.setattr(comfy.quant_ops, "QuantizedTensor", torch.Tensor)
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    monkeypatch.setattr(comfy.ops, "run_every_op", lambda: None)
    monkeypatch.setattr(comfy.ops, "CastBiasWeightContext", cast)
    monkeypatch.setattr(comfy.ops, "_try_quantized_linear_input_act", fused)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10
    hidden = mlp.fc1(x)
    activated = comfy.ops._eager_input_act(hidden, "swiglu")
    expected = torch.nn.functional.linear(activated, layer.weight)
    expected += .5 * torch.nn.functional.linear(torch.nn.functional.linear(activated, down), up)
    manager = RefinementInjection(selected, [])
    manager.inject()
    try:
        actual = _fused_mlp_chunk(mlp, x, selected[0])
        assert calls == [True]
        torch.testing.assert_close(actual, expected)
    finally:
        manager.eject()



def test_merge_weighted_factors_cache_and_mixed_fallback(setup, caplog):
    import logging
    from comfy.weight_adapter.lora import LoRAAdapter

    table, _ = setup
    model = Model(table)
    module = model.model.diffusion_model.blocks[0].adaln_proj.linear
    state = [0]
    a = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 9
    b = torch.arange(6, dtype=torch.float32).reshape(3, 2) / 7
    c = torch.arange(8, dtype=torch.float32).reshape(1, 8) / 3
    d = torch.tensor([[1.], [-2.], [3.]])

    def hook(name, up, down, alpha, strength, stage_index):
        result = stage._StageHook(module, LoRAAdapter(set(), (up, down, alpha, None, None, None)),
                                  strength, stage_index, state, True)
        result._lora_name = name
        return result

    cache = {}
    with caplog.at_level(logging.INFO):
        first = stage._merge_stage_hooks([hook("a", b, a, 3., .5, 0),
                                          hook("b", d, c, None, -.25, 0)], cache, "Stage 1", state)
        second = stage._merge_stage_hooks([hook("a", b, a, 3., .5, 1),
                                           hook("b", d, c, None, -.25, 1)], cache, "Stage 2", state)
        refine = stage._merge_stage_hooks([hook("a", b, a, 3., .5, None),
                                           hook("b", d, c, None, -.25, None)], cache, "Refine", state)
    assert len(first) == len(second) == len(refine) == 1
    assert first[0]._cpu_weights is second[0]._cpu_weights is refine[0]._cpu_weights
    down_a, up_a, down_b, up_b = first[0]._cpu_weights
    assert down_a is a and up_a is b and down_b is c and up_b is d
    assert first[0].adapter.strengths == (.5 * 3 / 2, -.25)
    reordered = stage._merge_stage_hooks([hook("b", d, c, None, -.25, 1),
                                         hook("a", b, a, 3., .5, 1)], cache, "Stage 2", state)
    assert reordered[0]._cpu_weights is not first[0]._cpu_weights
    changed_strength = stage._merge_stage_hooks([hook("a", b, a, 3., -.1, 1),
                                                hook("b", d, c, None, .7, 1)], cache, "Stage 2", state)
    assert changed_strength[0]._cpu_weights is first[0]._cpu_weights
    assert changed_strength[0].adapter.strengths != first[0].adapter.strengths
    assert "Stage 2 reused prepared CPU factors from Stage 1" in caplog.text
    assert "Refine reused prepared CPU factors from Stage 1" in caplog.text
    assert "newly grouped adapters [a strength 0.5, b strength -0.25], combined rank 3: 1 layers" in caplog.text
    assert "Stage 2 full reuse: 1 of 1 eligible grouped layers" in caplog.text

    special = stage._StageHook(module, StandardAdapter(), 1., 0, state, True)
    special._lora_name = "special"
    plain = hook("a", b, a, 3., .5, 0)
    with caplog.at_level(logging.INFO):
        kept = stage._merge_stage_hooks([plain, special], {}, "Stage 1", state)
    assert kept == [plain, special]
    assert "LoRA a strength 0.5 uses existing path" in caplog.text
    assert "mixed target with nonstandard adapter type StandardAdapter" in caplog.text
    assert "LoRA special strength 1 uses existing path" in caplog.text


def test_merged_stage_switch_and_cleanup_without_recomputation(setup, monkeypatch):
    from comfy.weight_adapter.lora import LoRAAdapter

    table, files = setup
    model = Model(table)
    module = model.model.diffusion_model.blocks[0].adaln_proj.linear
    x = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 8
    base = module(x).detach()
    files.update(a={"id": "a"}, b={"id": "b"}, c={"id": "c"})
    factors = {
        "a": (torch.ones(3, 2), torch.ones(2, 8), 4.),
        "b": (torch.full((3, 1), 2.), torch.ones(1, 8), None),
        "c": (torch.full((3, 1), 3.), torch.ones(1, 8), None),
    }
    key = "diffusion_model.blocks.0.adaln_proj.linear.weight"
    monkeypatch.setattr(stage.comfy.lora, "load_lora", lambda tensors, keys: {
        key: LoRAAdapter(set(), (*factors[tensors["id"]], None, None, None))})
    cache = {}
    first = [("a", .5, 0), ("b", -.25, 0)]
    second = [("a", .5, 0), ("c", .25, 0)]
    patched, select = stage.prepare_stage_loras(model, first, second, switch_stages=True, merge_cache=cache)
    assert len(cache) == 2
    def run():
        result1 = module(x)
        select(1)
        result2 = module(x)
        select(0)
        result3 = module(x)
        return result1, result2, result3
    result1, result2, result3 = sample(patched, run)
    torch.testing.assert_close(result1, base + 1.5 * x.sum(-1, keepdim=True))
    torch.testing.assert_close(result2, base + 2.75 * x.sum(-1, keepdim=True))
    torch.testing.assert_close(result3, result1)
    assert len(cache) == 2
    torch.testing.assert_close(module(x), base)
    assert not module.comfy_force_forward



def test_merge_singleton_and_specific_fallback_reasons(setup, caplog):
    import logging
    from comfy.weight_adapter.lora import LoRAAdapter

    table, _ = setup
    module = Model(table).model.diffusion_model.blocks[0].adaln_proj.linear
    state = [0]
    up, down = torch.ones(3, 2), torch.ones(2, 8)

    def make(name, weights, target=module):
        hook = stage._StageHook(target, LoRAAdapter(set(), weights), 1., 0, state, True)
        hook._lora_name = name
        return hook

    ordinary = make("solo", (up, down, None, None, None, None))
    dora = make("dora", (up, down, None, None, torch.ones(3), None))
    bad_shape = make("bad", (torch.ones(4, 2), down, None, None, None, None))
    conv = make("conv", (up, down, None, None, None, None), nn.Conv2d(8, 3, 1))
    curve = stage._CurveHook(module, torch.ones(3, 8), 1., 0, state, draft=True)
    curve._lora_name = "curve"
    with caplog.at_level(logging.INFO):
        assert stage._merge_stage_hooks([ordinary], {}, "Stage 1", state) == [ordinary]
        assert stage._merge_stage_hooks([dora], {}, "Stage 1", state) == [dora]
        assert stage._merge_stage_hooks([bad_shape], {}, "Stage 1", state) == [bad_shape]
        assert stage._merge_stage_hooks([conv], {}, "Stage 1", state) == [conv]
        assert stage._merge_stage_hooks([curve], {}, "Stage 1", state) == [curve]
    assert "no other compatible adapter targets the layer" in caplog.text
    assert "DoRA adapter" in caplog.text
    assert "unmatched linear factor shapes" in caplog.text
    assert "non-linear target" in caplog.text
    assert "timestep curve adapter" in caplog.text



def test_merge_partial_reuse_reports_new_groups_and_custom_operations(setup, caplog):
    import logging
    from comfy.weight_adapter.lora import LoRAAdapter

    table, _ = setup
    blocks = Model(table).model.diffusion_model.blocks
    modules = [block.adaln_proj.linear for block in blocks]
    state, cache = [0], {}

    def pair(module, stage_index):
        hooks = []
        for name, strength in (("a", .5), ("b", -.25)):
            adapter = LoRAAdapter(set(), (torch.ones(3, 1), torch.ones(1, 8), None, None, None, None))
            hook = stage._StageHook(module, adapter, strength, stage_index, state, True)
            hook._lora_name = name
            hooks.append(hook)
        return hooks

    with caplog.at_level(logging.INFO):
        stage._merge_stage_hooks(pair(modules[0], 0), cache, "Stage 1", state)
        stage._merge_stage_hooks(pair(modules[0], 1) + pair(modules[1], 1), cache, "Stage 2", state)
    assert "Stage 2 partial reuse: 1 of 2 eligible grouped layers" in caplog.text
    assert "Stage 2 newly grouped adapters [a strength 0.5, b strength -0.25], combined rank 2: 1 layers" in caplog.text
    assert "Stage 2 reused prepared CPU factors from Stage 1 for 1 layers" in caplog.text

    custom = pair(modules[0], 0)[0]
    custom.adapter.h = lambda x, base: x
    with caplog.at_level(logging.INFO):
        assert stage._merge_stage_hooks([custom], {}, "Stage 1", state) == [custom]
    assert "custom adapter operations" in caplog.text



def test_grouped_forward_preserves_bfloat16_sequential_adds(setup):
    from comfy.weight_adapter.lora import LoRAAdapter

    table, _ = setup
    module = Model(table).model.diffusion_model.blocks[0].adaln_proj.linear.to(torch.bfloat16)
    state = [0]
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(5, 8, generator=generator).to(torch.bfloat16)
    adapters = []
    for name, rank, alpha, strength in (("a", 2, 3., .5), ("b", 3, None, -.375)):
        up = torch.randn(3, rank, generator=generator)
        down = torch.randn(rank, 8, generator=generator)
        adapter = LoRAAdapter(set(), (up, down, alpha, None, None, None))
        hook = stage._StageHook(module, adapter, strength, 0, state, True)
        hook._lora_name = name
        adapters.append(hook)
    try:
        for hook in adapters:
            hook.inject()
        expected = module(x)
    finally:
        for hook in reversed(adapters):
            hook.eject()
    packed = stage._merge_stage_hooks(adapters, {}, "Stage 1", state)[0]
    try:
        packed.inject()
        actual = module(x)
    finally:
        packed.eject()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_grouped_refinement_uses_bounded_chunk_path(setup):
    from vts_refine_lora import GroupedLoRAAdapter, _GroupedRefineDelta

    table, _ = setup
    module = Model(table).model.diffusion_model.blocks[0].adaln_proj.linear
    down = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 20
    first, second = torch.ones(3, 2), torch.full((3, 1), -2.)
    adapter = GroupedLoRAAdapter((down[:2], first, down[2:], second), (.5, -.25))
    hook = _GroupedRefineDelta(module, adapter)
    x = torch.arange(40, dtype=torch.float32).reshape(5, 8) / 10
    base = module(x)
    expected = base + torch.nn.functional.linear(torch.nn.functional.linear(x, down[:2]), first) * .5
    expected = expected + torch.nn.functional.linear(torch.nn.functional.linear(x, down[2:]), second) * -.25
    hook.prepare_factors()
    torch.testing.assert_close(hook.apply(base, x), expected)
