"""H3 IC Diffusers LoRA mapping and reversible, non-merging linear hooks."""

import math
import re

import torch
import torch.nn.functional as F


_BLOCK = re.compile(r"^transformer\.(?:transformer_blocks\.(\d+)|token_refiner\.refiner_blocks\.(\d+))\.(.+)$")
_LEAVES = {
    "attn.to_q": ("attn.qkv_proj", 0),
    "attn.to_k": ("attn.qkv_proj", 1),
    "attn.to_v": ("attn.qkv_proj", 2),
    "attn.to_out.0": ("attn.out_proj", None),
    "ff.net.0.proj": ("mlp.fc1", None),
    "ff.net.2": ("mlp.fc2", None),
}


def map_diffusers_target(name):
    """Return native module path, QKV component, and SwiGLU permutation."""
    match = _BLOCK.fullmatch(name)
    if not match or match.group(3) not in _LEAVES:
        raise ValueError(f"Unsupported H3 IC adapter target: {name}")
    main, refiner, leaf = match.groups()
    module, part = _LEAVES[leaf]
    prefix = f"blocks.{main}" if main is not None else f"token_refiner.blocks.{refiner}"
    return f"{prefix}.{module}", part, leaf == "ff.net.0.proj"


class LinearDelta:
    """Add a low-rank delta without changing the base model's weights."""

    def __init__(self, module, down, up, strength=1.0, *, part=None, swap_halves=False):
        if not math.isfinite(float(strength)):
            raise ValueError("H3 adapter strength must be finite")
        if not isinstance(down, torch.Tensor) or not isinstance(up, torch.Tensor) or down.ndim != 2 or up.ndim != 2:
            raise ValueError("H3 adapter factors must be matrices")
        if down.shape[0] == 0 or up.shape[1] != down.shape[0]:
            raise ValueError("H3 adapter factors have incompatible rank")
        in_features, out_features = module.in_features, module.out_features
        expected = out_features if part is None else out_features // 3
        if (part not in (None, 0, 1, 2) or (part is not None and out_features % 3)
                or down.shape[1] != in_features or up.shape[0] != expected):
            raise ValueError("H3 adapter factors do not match native target dimensions")
        if not torch.isfinite(down).all() or not torch.isfinite(up).all():
            raise ValueError("H3 adapter contains non-finite weights")
        if swap_halves:
            if up.shape[0] % 2:
                raise ValueError("H3 SwiGLU adapter requires an even output dimension")
            up = torch.cat(up.chunk(2, dim=0)[::-1], dim=0)
        self.module, self.down, self.up = module, down, up
        self.strength, self.part = float(strength), part
        self.original = None
        self.instance_forward = None
        self.had_instance_forward = False
        self.had_force_forward = False
        self.instance_force_forward = None

    def inject(self):
        if self.original is not None:
            raise RuntimeError("H3 adapter hook is already installed")
        self.had_instance_forward = "forward" in self.module.__dict__
        self.instance_forward = self.module.__dict__.get("forward")
        self.had_force_forward = "comfy_force_forward" in self.module.__dict__
        self.instance_force_forward = self.module.__dict__.get("comfy_force_forward")
        self.original = self.module.forward
        self.module.comfy_force_forward = True
        self.module.forward = self.forward

    def forward(self, x, *args, **kwargs):
        result = self.original(x, *args, **kwargs)
        down = self.down.to(device=x.device, dtype=x.dtype)
        up = self.up.to(device=x.device, dtype=x.dtype)
        delta = F.linear(F.linear(x, down), up).to(result.dtype) * self.strength
        if self.part is None:
            return result + delta
        # Avoid in-place modification: outputs may be views shared with other hooks.
        chunks = list(result.chunk(3, dim=-1))
        chunks[self.part] = chunks[self.part] + delta
        return torch.cat(chunks, dim=-1)

    def eject(self):
        if self.original is None:
            return
        if self.had_instance_forward:
            self.module.forward = self.instance_forward
        else:
            del self.module.forward
        if self.had_force_forward:
            self.module.comfy_force_forward = self.instance_force_forward
        else:
            del self.module.comfy_force_forward
        self.original = self.instance_forward = None


def diffusers_hooks(diffusion_model, tensors, strength=1.0, alpha=None):
    """Validate and prepare all supplied Diffusers LoRA pairs."""
    pairs = {}
    for key, tensor in tensors.items():
        if key.endswith(".lora_A.weight"):
            name, side = key[:-len(".lora_A.weight")], "A"
        elif key.endswith(".lora_B.weight"):
            name, side = key[:-len(".lora_B.weight")], "B"
        else:
            raise ValueError(f"Unsupported H3 IC adapter tensor: {key}")
        pairs.setdefault(name, {})[side] = tensor
    if not pairs:
        raise ValueError("H3 IC adapter contains no LoRA factors")
    hooks = []
    for name, pair in sorted(pairs.items()):
        if set(pair) != {"A", "B"}:
            raise ValueError(f"H3 IC adapter is missing a factor for {name}")
        target, part, swap = map_diffusers_target(name)
        try:
            module = diffusion_model.get_submodule(target)
        except AttributeError as exc:
            raise ValueError(f"H3 adapter target does not exist: {target}") from exc
        rank = pair["A"].shape[0] if isinstance(pair["A"], torch.Tensor) and pair["A"].ndim else 0
        scale = 1.0 if alpha is None else float(alpha) / rank if rank else float("nan")
        hooks.append(LinearDelta(module, pair["A"], pair["B"], strength * scale,
                                 part=part, swap_halves=swap))
    return hooks


def run_with_hooks(hooks, call, *args, **kwargs):
    """Restore original forwards on success, errors, cancellation, and partial injection."""
    installed = []
    try:
        for hook in hooks:
            installed.append(hook)
            hook.inject()
        return call(*args, **kwargs)
    finally:
        for hook in reversed(installed):
            hook.eject()


def native_lora_hooks(model, tensors, strength):
    """Map conventional Comfy LoRA pairs, including fused output slices."""
    import comfy.lora
    import comfy.lora_convert
    from comfy.weight_adapter.lora import LoRAAdapter

    converted = comfy.lora_convert.convert_lora(tensors)
    patches = comfy.lora.load_lora(converted, comfy.lora.model_lora_keys_unet(model.model, {}))
    if not patches:
        raise ValueError("LMS adapter has no applicable native H3 LoRA pairs")
    hooks, loaded = [], set()
    for key, adapter in patches.items():
        if not isinstance(adapter, LoRAAdapter):
            raise ValueError(f"Unsupported LMS adapter type at {key!r}")
        loaded.update(adapter.loaded_keys)
        target, part = key, None
        if isinstance(key, tuple):
            target, section = key[:2]
            if not isinstance(section, tuple) or len(section) != 3 or section[0] != 0:
                raise ValueError(f"Unsupported LMS adapter slice {key!r}")
            _, offset, length = section
            if length <= 0 or offset not in (0, length, 2 * length):
                raise ValueError(f"Unsupported LMS fused output slice {key!r}")
            part = offset // length
        if not isinstance(target, str) or not target.endswith(".weight"):
            raise ValueError(f"Unsupported LMS target {target!r}")
        try:
            module = model.model.get_submodule(target[:-7])
        except AttributeError as exc:
            raise ValueError(f"LMS target does not exist: {target}") from exc
        up, down, alpha, mid, dora, reshape = adapter.weights
        if mid is not None or dora is not None or reshape is not None:
            raise ValueError(f"Unsupported LMS LoRA variant at {target}")
        scale = 1.0 if alpha is None else float(alpha) / down.shape[0]
        hooks.append(LinearDelta(module, down, up, strength * scale, part=part))
    missing = [key for key in converted if key.endswith((".lora_up.weight", ".lora_down.weight", ".lora_A.weight", ".lora_B.weight")) and key not in loaded]
    if missing:
        raise ValueError(f"LMS adapter contains unmapped factors: {missing[:3]}")
    return hooks
