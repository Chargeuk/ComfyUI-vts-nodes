import uuid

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
            lora = comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(path, safe_load=True))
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
