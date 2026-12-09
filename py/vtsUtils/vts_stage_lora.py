import hashlib
import logging
import math
import os
import re
import sys
import uuid

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.ops
import comfy.patcher_extension
import comfy.utils
from comfy.weight_adapter.base import WeightAdapterBase
from comfy.weight_adapter.lora import LoRAAdapter
from comfy.weight_adapter.bypass import BypassForwardHook
import folder_paths

_utils_dir = os.path.dirname(__file__)
if _utils_dir not in sys.path:
    sys.path.append(_utils_dir)
from vts_filecache_access import cached_path
from vts_refine_lora import RefinementInjection, optimized_hooks, GroupedLoRAAdapter


class _DraftResidency:
    def _draft_init(self, enabled):
        self._draft = enabled
        self._has_weights = hasattr(self.adapter, "weights")
        self._cpu_weights = self.adapter.weights if enabled and self._has_weights else None

    def _move_adapter_weights_to_device(self, device, dtype=None):
        if self._draft and self.stage is not None and self.state[0] != self.stage:
            return
        return super()._move_adapter_weights_to_device(device, dtype)

    def acquire(self):
        device = comfy.model_management.get_torch_device()
        dtype = self.module.weight.dtype if getattr(self.module, "weight", None) is not None else None
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            dtype = None
        self._move_adapter_weights_to_device(device, dtype)

    def deactivate(self):
        if self._draft and self._has_weights:
            self.adapter.weights = self._cpu_weights

    def eject(self):
        try:
            super().eject()
        finally:
            self.deactivate()


class _StageHook(_DraftResidency, BypassForwardHook):
    def __init__(self, module, adapter, strength, stage, state, draft=False):
        super().__init__(module, adapter, multiplier=strength)
        self._draft_init(draft)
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


class _CurveHook(_DraftResidency, BypassForwardHook):
    def __init__(self, module, weight, strength, stage, state, time_state=None, draft=False):
        super().__init__(module, _CurveAdapter(weight), multiplier=strength)
        self._draft_init(draft)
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
            if not self._draft:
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
            with safe_open(str(cached_path(path, allow_copy=False)), framework="pt", device="cpu") as handle:
                keys = [key for key in handle.keys() if key.endswith("adaln_t_table")]
                if len(keys) != 1:
                    continue
                table = handle.get_tensor(keys[0]).to(torch.float32).contiguous()
            if tuple(table.shape) == (1025, 8) and hashlib.sha256(table.numpy().tobytes()).hexdigest() == _REFERENCE_TABLE_SHA256:
                return table
        except (OSError, ValueError, RuntimeError):
            continue
    raise ValueError(f"Sharp curve {name!r} needs the verified reference AdaLN table from configured checkpoint {filename!r}")


def _prepare_curves(model, tensors, name, strength, stage, state, draft=False):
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
        hooks.append(_CurveHook(module, weight, strength, stage, state, time_state, draft))
    logging.info("[VTS] Loaded Sharp curve %s: %d branches, strength %g", name, len(validated), strength)
    return hooks


def _normalize_stack(stack):
    return tuple((name, strength) for name, strength, _clip_strength in (stack or ()) if name and strength)


def _materialize_draft_tensors(tensors):
    # File-backed safetensors must be faulted into ordinary RAM before sampling.
    materialized = {}
    for key, value in tensors.items():
        if isinstance(value, torch.Tensor):
            copied = value.detach().to(device="cpu", copy=True)
            source = getattr(value.untyped_storage(), "_comfy_source_path", None)
            if source is not None:
                copied.untyped_storage()._comfy_source_path = source
            materialized[key] = copied
        else:
            materialized[key] = value
    return materialized


def _shared_weights(source, target):
    """Rebind identical occurrences without substituting adapter metadata."""
    if type(source) is not type(target) or source.module is not target.module:
        return None
    if type(source.adapter) is not type(target.adapter) or not source._has_weights or not target._has_weights:
        return None
    old, new, resident = source._cpu_weights, target._cpu_weights, source.adapter.weights
    if isinstance(old, torch.Tensor) and isinstance(new, torch.Tensor) and isinstance(resident, torch.Tensor):
        if old.device.type == "cpu" and new.device.type == "cpu" and old.shape == new.shape and old.dtype == new.dtype:
            return resident
        return None
    if not isinstance(old, (tuple, list)) or type(old) is not type(new) or type(old) is not type(resident):
        return None
    if len(old) != len(new) or len(old) != len(resident):
        return None
    rebound = []
    for a, b, value in zip(old, new, resident):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and isinstance(value, torch.Tensor):
            if a.device.type != "cpu" or b.device.type != "cpu" or a.shape != b.shape or a.dtype != b.dtype:
                return None
            rebound.append(value)
        elif type(a) in (str, int, float, bool, type(None)) and type(a) is type(b) and a == b:
            rebound.append(b)
        else:
            return None
    return tuple(rebound) if isinstance(new, tuple) else rebound


def _merge_skip_reason(hook, count):
    if isinstance(hook, _CurveHook):
        return "timestep curve adapter"
    if type(hook) is not _StageHook:
        return "nonstandard hook"
    adapter, module = hook.adapter, hook.module
    if type(adapter) is not LoRAAdapter:
        return f"nonstandard adapter type {type(adapter).__name__}"
    if any(key in adapter.__dict__ for key in ("h", "g", "bypass_forward")):
        return "custom adapter operations"
    if count != 1:
        return "shared adapter instance"
    weights = adapter.weights
    if not isinstance(weights, (tuple, list)) or len(weights) != 6:
        return "nonstandard LoRA weights"
    up, down, alpha, mid, dora, reshape = weights
    if dora is not None:
        return "DoRA adapter"
    if mid is not None or reshape is not None:
        return "LoRA mid/reshape operation"
    linear = (isinstance(module, torch.nn.Linear) or
              (isinstance(module, comfy.ops.MixedPrecisionOp) and
               type(module).__name__ == "Linear" and
               hasattr(module, "in_features") and hasattr(module, "out_features")))
    if not linear:
        return "non-linear target"
    if (not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor)
            or up.ndim != 2 or down.ndim != 2 or not down.shape[0]
            or up.shape != (module.out_features, down.shape[0])
            or down.shape[1] != module.in_features):
        return "unmatched linear factor shapes"
    if up.device.type != "cpu" or down.device.type != "cpu":
        return "unsupported factor device"
    if alpha is not None and (type(alpha) not in (int, float) or not math.isfinite(alpha)):
        return "non-finite or unsupported alpha"
    scale = hook.multiplier * (1.0 if alpha is None else alpha / down.shape[0])
    if not math.isfinite(scale):
        return "non-finite strength"
    return None


def _merge_stage_hooks(hooks, cache, label, state):
    # Special adapters can transform prior output, so preserve the whole chain.
    groups, counts = {}, {}
    for hook in hooks:
        module = getattr(hook, "module", None)
        if module is not None:
            groups.setdefault(module, []).append(hook)
        adapter = getattr(hook, "adapter", None)
        if adapter is not None:
            counts[id(adapter)] = counts.get(id(adapter), 0) + 1
    replacements, created, reused, fallback = {}, {}, {}, {}
    eligible = 0
    for module, members in groups.items():
        reasons = [_merge_skip_reason(hook, counts.get(id(getattr(hook, "adapter", None)), 0))
                   for hook in members]
        if any(reasons):
            special = ", ".join(sorted(set(reason for reason in reasons if reason)))
            for hook, reason in zip(members, reasons):
                if reason is None:
                    reason = f"mixed target with {special}"
                entry = (getattr(hook, "_lora_name", "Sharp curve"), hook.multiplier, reason)
                fallback[entry] = fallback.get(entry, 0) + 1
            continue
        if len(members) == 1:
            hook = members[0]
            entry = (hook._lora_name, hook.multiplier, "no other compatible adapter targets the layer")
            fallback[entry] = fallback.get(entry, 0) + 1
            continue
        eligible += 1
        # Addition order affects BF16 rounding, so it is part of the cache key.
        sources = tuple((hook._lora_name, hook.multiplier) for hook in members)
        # Factor identity is independent of strength, while order remains fixed.
        signature = (id(module), tuple(hook._lora_name for hook in members))
        if signature in cache:
            weights, previous = cache[signature]
            key = (previous, sources)
            reused[key] = reused.get(key, 0) + 1
        else:
            # Retain native factor pairs without multiplying, casting or concatenation.
            weights = tuple(value for hook in members for value in
                            (hook.adapter.weights[1], hook.adapter.weights[0]))
            cache[signature] = (weights, label)
            group = (sources, sum(hook.adapter.weights[1].shape[0] for hook in members))
            created[group] = created.get(group, 0) + 1
        strengths = tuple(hook.multiplier * (1.0 if hook.adapter.weights[2] is None
                          else hook.adapter.weights[2] / hook.adapter.weights[1].shape[0]) for hook in members)
        merged = _StageHook(module, GroupedLoRAAdapter(weights, strengths), 1.0, members[0].stage, state, True)
        merged._merge_signature = signature
        replacements[members[0]] = merged
        for hook in members[1:]:
            replacements[hook] = None
    for (sources, rank), layers in created.items():
        names = ", ".join(f"{name} strength {strength:g}" for name, strength in sources)
        logging.info("[VTS] %s newly grouped adapters [%s], combined rank %d: %d layers", label, names, rank, layers)
    for (name, strength, reason), layers in fallback.items():
        logging.info("[VTS] %s LoRA %s strength %g uses existing path for %d layers: %s", label, name, strength, layers, reason)
    if reused:
        count = sum(reused.values())
        coverage = "full" if count == eligible else "partial"
        for (previous, sources), layers in reused.items():
            names = ", ".join(f"{name} strength {strength:g}" for name, strength in sources)
            logging.info("[VTS] %s reused prepared CPU factors from %s for %d layers: [%s]", label, previous, layers, names)
        logging.info("[VTS] %s %s reuse: %d of %d eligible grouped layers", label, coverage, count, eligible)
    return [replacements.get(hook, hook) for hook in hooks if hook not in replacements or replacements[hook] is not None]


def prepare_stage_loras(model, first_stack, second_stack=None, *, switch_stages=False, merge_cache=None, stage_label=None):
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
    stage_hooks = {0: [], 1: []}
    matched = {0: {}, 1: {}}
    materialized = {}

    for stage, stack in stages:
        index = stage if switching else 0
        occurrences = {}
        for name, strength in stack:
            occurrence = occurrences.get(name, 0)
            occurrences[name] = occurrence + 1
            path = folder_paths.get_full_path_or_raise("loras", name)
            if switch_stages:
                if path not in materialized:
                    materialized[path] = _materialize_draft_tensors(comfy.utils.load_torch_file(path, safe_load=True))
                tensors = materialized[path]
            else:
                tensors = comfy.utils.load_torch_file(path, safe_load=True)
            if any(".curve_A" in key or ".curve_B" in key for key in tensors):
                prepared = _prepare_curves(model, tensors, name, strength, stage, state, True)
            else:
                # Some native conversions rename keys in place; keep the cached
                # materialized tensors reusable for another stack occurrence.
                lora = comfy.lora_convert.convert_lora(dict(tensors) if switch_stages else tensors)
                patches = comfy.lora.load_lora(lora, key_map)
                if not patches:
                    raise ValueError(f"LoRA {name!r} has no applicable model adapters")
                prepared = []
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
                    prepared.append(_StageHook(module, adapter, strength, stage, state, True))
            for hook in prepared:
                hook._lora_name = name
            stage_hooks[index].extend(prepared)
            # Match per target and occurrence, independently of stack order.
            target_counts = {}
            for hook in prepared:
                if not isinstance(hook, _DraftResidency):
                    continue
                target = (type(hook), id(hook.module))
                number = target_counts.get(target, 0)
                target_counts[target] = number + 1
                matched[index][(name, occurrence, target, number)] = hook

    if merge_cache is not None:
        for stage_index, _stack in stages:
            index = stage_index if switching else 0
            label = (f"Stage {index + 1}" if switch_stages else (stage_label or "Refine"))
            stage_hooks[index] = _merge_stage_hooks(stage_hooks[index], merge_cache, label, state)
            if switch_stages and not switching and first:
                logging.info("[VTS] Stage 2 shares Stage 1 hooks for the identical stack")
                merged_count = sum(hasattr(hook, "_merge_signature") for hook in stage_hooks[index])
                if merged_count:
                    logging.info("[VTS] Stage 2 full reuse: %d of %d eligible grouped layers from Stage 1",
                                 merged_count, merged_count)
            # Share residency only for an identical complete layer set.
            matched[index] = {key: hook for key, hook in matched[index].items()
                              if hook in stage_hooks[index]}
            for hook in stage_hooks[index]:
                if hasattr(hook, "_merge_signature"):
                    matched[index][("merged", hook._merge_signature)] = hook

    injected = []
    running = [False]

    def eject_active():
        error = None
        while injected:
            hook = injected.pop()
            try:
                hook.eject()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    refinement = None
    if not switch_stages:
        dm = getattr(model.model, "diffusion_model", None)
        blocks = list(getattr(dm, "blocks", ()))
        blocks.extend(getattr(getattr(dm, "token_refiner", None), "blocks", ()))
        refinement = RefinementInjection(optimized_hooks(stage_hooks[0], _StageHook), blocks)

    def sample_with_loras(executor, *args, **kwargs):
        if refinement is not None:
            try:
                refinement.inject()
                return executor(*args, **kwargs)
            finally:
                refinement.eject()
        try:
            running[0] = True
            # Both wrapper stacks remain installed, matching the original force
            # flags, nesting order, and curve time-capture behavior.
            for hook in stage_hooks[0] + stage_hooks[1]:
                injected.append(hook)
                hook.inject()
            return executor(*args, **kwargs)
        finally:
            try:
                eject_active()
            finally:
                running[0] = False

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
        if index == state[0]:
            return
        if not running[0]:
            state[0] = index
            return
        retained = {}
        try:
            for key, source in matched[state[0]].items():
                target = matched[index].get(key)
                if target is not None:
                    weights = _shared_weights(source, target)
                    if weights is not None:
                        retained[target] = weights
            # Release inactive factors before uploading the next stage, while
            # preserving the original wrappers and module force flags.
            for hook in stage_hooks[state[0]]:
                if isinstance(hook, _DraftResidency):
                    hook.deactivate()
            state[0] = index
            for hook in stage_hooks[index]:
                if isinstance(hook, _DraftResidency):
                    if hook in retained:
                        hook.adapter.weights = retained[hook]
                    hook.acquire()
        except BaseException:
            eject_active()
            raise
        finally:
            retained.clear()

    return patched_model, set_stage
