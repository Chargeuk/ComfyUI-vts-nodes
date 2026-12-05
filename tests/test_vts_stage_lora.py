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
