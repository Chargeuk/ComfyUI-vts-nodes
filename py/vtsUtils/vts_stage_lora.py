import hashlib
import logging
import math
import os
import re
import uuid

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.patcher_extension
import comfy.utils
from comfy.weight_adapter.base import WeightAdapterBase
from comfy.weight_adapter.bypass import BypassForwardHook
import folder_paths


class _StageHook(BypassForwardHook):
    def __init__(self, module, adapter, strength, stage, state):
        super().__init__(module, adapter, multiplier=strength)
        self.stage = stage
        self.state = state

    def _bypass_forward(self, x, *args, **kwargs):
        if self.stage is not None and self.state[0] != self.stage:
            return self.original_forward(x, *args, **kwargs)
        return super()._bypass_forward(x, *args, **kwargs)


_CURVE_KEY = re.compile(r"^transformer\.transformer_blocks\.(0|[1-9][0-9]*)\.adaln_proj\.linear\.curve_([AB])\.weight$")
_REFERENCE_TABLE_SHA256 = "c02a6c11888297688c1e6278185ea1f947023acfc69f9003bbcdcec9a229a8e7"


class _CurveAdapter:
    def __init__(self, weight):
        self.weights = (weight,)


class _CurveHook(BypassForwardHook):
    def __init__(self, module, weight, strength, stage, state, time_state=None):
        super().__init__(module, _CurveAdapter(weight), multiplier=strength)
        self.stage, self.state = stage, state
        self.time_state = time_state

    def _bypass_forward(self, x, *args, **kwargs):
        output = self.original_forward(x, *args, **kwargs)
        if self.stage is not None and self.state[0] != self.stage:
            return output
        # The reference basis is already the input; keep the independent delta in FP32.
        coords = x.to(torch.float32) if self.time_state is None else self.time_state.coords(x)
        delta = F.linear(coords, self.adapter.weights[0])
        return output + (delta * self.multiplier).to(output.dtype)

    def _move_adapter_weights_to_device(self, device, dtype=None):
        super()._move_adapter_weights_to_device(device, torch.float32)

    def eject(self):
        try:
            super().eject()
        finally:
            self.adapter.weights = tuple(w.to("cpu") for w in self.adapter.weights)


class _CurveTimeHook:
    """Capture the exact time passed to H3's table lookup for another basis."""
    def __init__(self, dm, table):
        self.dm, self.table = dm, table
        self.original = None
        self.had_instance_method = False
        self.instance_method = None
        self.times = None
        self.device_table = None

    def inject(self):
        self.had_instance_method = "_time_embedding" in self.dm.__dict__
        self.instance_method = self.dm.__dict__.get("_time_embedding")
        self.original = self.dm._time_embedding
        self.dm._time_embedding = self.forward

    def forward(self, unique_t, device, dtype):
        self.times = torch.as_tensor(unique_t, dtype=torch.float32).detach()
        return self.original(unique_t, device, dtype)

    def coords(self, x):
        if self.times is None or self.times.ndim != 1 or tuple(x.shape[:-1]) != tuple(self.times.shape):
            raise ValueError("Sharp curve could not match H3 model times to AdaLN inputs")
        if self.device_table is None or self.device_table.device != x.device:
            self.device_table = self.table.to(x.device)
        pos = self.times.to(x.device).clamp(0, 1) * (self.table.shape[0] - 1)
        low = pos.floor().long().clamp(max=self.table.shape[0] - 2)
        return torch.lerp(self.device_table[low], self.device_table[low + 1], (pos - low).unsqueeze(-1))

    def eject(self):
        if self.original is not None:
            if self.had_instance_method:
                self.dm._time_embedding = self.instance_method
            else:
                del self.dm._time_embedding
            self.original = None
            self.instance_method = None
        self.times = self.device_table = None


def _reference_table(name):
    # Only read the small named table, not the multi-gigabyte checkpoint weights.
    from safetensors import safe_open
    filename = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    for candidate in folder_paths.get_filename_list("diffusion_models"):
        if os.path.basename(candidate) != filename:
            continue
        try:
            path = folder_paths.get_full_path_or_raise("diffusion_models", candidate)
            with safe_open(path, framework="pt", device="cpu") as handle:
                keys = [key for key in handle.keys() if key.endswith("adaln_t_table")]
                if len(keys) != 1:
                    continue
                table = handle.get_tensor(keys[0]).to(torch.float32).contiguous()
            if tuple(table.shape) == (1025, 8) and hashlib.sha256(table.numpy().tobytes()).hexdigest() == _REFERENCE_TABLE_SHA256:
                return table
        except (OSError, ValueError, RuntimeError):
            continue
    raise ValueError(f"Sharp curve {name!r} needs the verified reference AdaLN table from configured checkpoint {filename!r}")


def _prepare_curves(model, tensors, name, strength, stage, state):
    if not math.isfinite(strength):
        raise ValueError(f"Sharp curve {name!r} requires a finite strength")
    pairs = {}
    for key, value in tensors.items():
        match = _CURVE_KEY.fullmatch(key)
        if not match:
            raise ValueError(f"Sharp curve {name!r} has unexpected tensor {key!r}")
        index, side = int(match.group(1)), match.group(2)
        pairs.setdefault(index, {})[side] = value

    dm = getattr(model.model, "diffusion_model", None)
    table = getattr(dm, "adaln_t_table", None)
    blocks = getattr(dm, "blocks", None)
    if not getattr(dm, "use_adaln_curves", False) or table is None or blocks is None:
        raise ValueError(f"Sharp curve {name!r} requires a pruned H3 model with the reference AdaLN table")
    try:
        table = table.detach().to(device="cpu", dtype=torch.float32).contiguous()
        digest = hashlib.sha256(table.numpy().tobytes()).hexdigest()
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Sharp curve {name!r} cannot read the model AdaLN table") from exc
    if tuple(table.shape) != (1025, 8):
        raise ValueError(f"Sharp curve {name!r} requires an 8-dimensional H3 AdaLN table")
    time_state = None
    if digest != _REFERENCE_TABLE_SHA256:
        if not callable(getattr(dm, "_time_embedding", None)):
            raise ValueError(f"Sharp curve {name!r} cannot capture model time for its different AdaLN basis")
        time_state = _CurveTimeHook(dm, _reference_table(name))
    if sorted(pairs) != list(range(len(blocks))) or not pairs:
        raise ValueError(f"Sharp curve {name!r} must cover every model block with contiguous indices")

    validated = []
    for index, pair in sorted(pairs.items()):
        if set(pair) != {"A", "B"}:
            raise ValueError(f"Sharp curve {name!r} block {index} is missing an A/B pair")
        a, b = pair["A"], pair["B"]
        try:
            module = blocks[index].adaln_proj.linear
            shape = tuple(module.weight.shape)
        except AttributeError as exc:
            raise ValueError(f"Sharp curve {name!r} block {index} has no AdaLN linear weight") from exc
        if (not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor)
                or a.ndim != 2 or b.ndim != 2 or a.shape[1] != 8 or a.shape[0] == 0
                or b.shape[1] != a.shape[0] or shape != (b.shape[0], 8)):
            raise ValueError(f"Sharp curve {name!r} block {index} has incompatible A/B or target dimensions")
        validated.append((module, a, b))
    hooks = [time_state] if time_state is not None else []
    for module, a, b in validated:
        # Collapse the factors on CPU: the result is only output-width by eight.
        weight = b.to(device="cpu", dtype=torch.float32) @ a.to(device="cpu", dtype=torch.float32)
        hooks.append(_CurveHook(module, weight, strength, stage, state, time_state))
    logging.info("[VTS] Loaded Sharp curve %s: %d branches, strength %g", name, len(validated), strength)
    return hooks


def _normalize_stack(stack):
    return tuple((name, strength) for name, strength, _clip_strength in (stack or ()) if name and strength)


def prepare_stage_loras(model, first_stack, second_stack=None, *, switch_stages=False):
    """Prepare model-only stack hooks and optionally a stage selector.

    CLIP strengths are ignored because conditioning has already been encoded.
    """
    first = _normalize_stack(first_stack)
    second = _normalize_stack(second_stack) if switch_stages else first
    if not first and not second:
        return model, None

    switching = first != second
    state = [0]
    stages = ((0, first), (1, second)) if switching else ((None, first),)
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    model_keys = set(model.model.state_dict())
    hooks = []

    for stage, stack in stages:
        for name, strength in stack:
            path = folder_paths.get_full_path_or_raise("loras", name)
            tensors = comfy.utils.load_torch_file(path, safe_load=True)
            if any(".curve_A" in key or ".curve_B" in key for key in tensors):
                hooks.extend(_prepare_curves(model, tensors, name, strength, stage, state))
                continue
            lora = comfy.lora_convert.convert_lora(tensors)
            patches = comfy.lora.load_lora(lora, key_map)
            if not patches:
                raise ValueError(f"LoRA {name!r} has no applicable model adapters")
            for key, adapter in patches.items():
                if not isinstance(adapter, WeightAdapterBase):
                    raise ValueError(f"LoRA {name!r} has unsupported non-adapter patch {key!r}; stage bypass cannot apply it")
                if not isinstance(key, str) or not key.endswith(".weight"):
                    raise ValueError(f"LoRA {name!r} has unsupported sliced or non-weight target {key!r}")
                if key not in model_keys:
                    raise ValueError(f"LoRA {name!r} targets missing model weight {key!r}")
                try:
                    module = model.model.get_submodule(key[:-7])
                except AttributeError as exc:
                    raise ValueError(f"LoRA {name!r} targets missing model module {key[:-7]!r}") from exc
                hooks.append(_StageHook(module, adapter, strength, stage, state))

    def sample_with_loras(executor, *args, **kwargs):
        injected = []
        try:
            for hook in hooks:
                injected.append(hook)
                hook.inject()
            return executor(*args, **kwargs)
        finally:
            for hook in reversed(injected):
                hook.eject()

    patched_model = model.clone()
    comfy.patcher_extension.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE,
        f"vts_stage_lora_{uuid.uuid4().hex}",
        sample_with_loras,
        patched_model.model_options,
        is_model_options=True,
    )

    if not switching:
        return patched_model, None

    def set_stage(index):
        if index not in (0, 1):
            raise ValueError(f"Invalid LoRA stage {index!r}; expected 0 or 1")
        state[0] = index

    return patched_model, set_stage
