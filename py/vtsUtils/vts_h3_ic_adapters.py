"""H3 IC Diffusers LoRA mapping and reversible, non-merging linear hooks."""

from contextlib import contextmanager
import inspect
import math
import re

import torch
import torch.nn.functional as F


_ADAPTER_ROWS = 4096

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
        self.group = [self]
        self._scope = False
        self._cached_factors = None
        self.instance_forward = None
        self.had_instance_forward = False
        self.had_force_forward = False
        self.instance_force_forward = None
        self.prior_force_forward = False

    def inject(self):
        if self.original is not None:
            raise RuntimeError("H3 adapter hook is already installed")
        self.had_instance_forward = "forward" in self.module.__dict__
        self.instance_forward = self.module.__dict__.get("forward")
        self.had_force_forward = "comfy_force_forward" in self.module.__dict__
        self.instance_force_forward = self.module.__dict__.get("comfy_force_forward")
        self.prior_force_forward = getattr(self.module, "comfy_force_forward", False)
        self.original = self.module.forward
        self.module.comfy_force_forward = True
        self.module.forward = self.forward

    def forward(self, x, *args, **kwargs):
        return self.apply(self.original(x, *args, **kwargs), x)

    def apply(self, result, x):
        # Clone once: a custom forward can return a view that its owner still uses.
        output = result.clone(memory_format=torch.contiguous_format)
        rows = x.reshape(-1, x.shape[-1])
        target = output.reshape(-1, output.shape[-1])
        key = (x.device, x.dtype)
        if self._scope and self._cached_factors is not None and self._cached_factors[0] == key:
            factors = self._cached_factors[1]
        else:
            factors = [(hook, hook.down.to(device=x.device, dtype=x.dtype),
                        hook.up.to(device=x.device, dtype=x.dtype)) for hook in self.group]
            if self._scope:
                self._cached_factors = (key, factors)
        for start in range(0, rows.shape[0], _ADAPTER_ROWS):
            stop = min(start + _ADAPTER_ROWS, rows.shape[0])
            for hook, down, up in factors:
                delta = F.linear(F.linear(rows[start:stop], down), up).to(result.dtype)
                delta.mul_(hook.strength)
                if hook.part is None:
                    target[start:stop].add_(delta)
                else:
                    width = output.shape[-1] // 3
                    target[start:stop, hook.part * width:(hook.part + 1) * width].add_(delta)
                del delta
        return output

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
        self._scope = False
        self._cached_factors = None


def _fused_mlp_chunk(mlp, x, hook):
    # Module-owned forwards or foreign bypass hooks must retain their own semantics.
    import comfy.model_management
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor

    linear = mlp.fc2
    if (hook.had_instance_forward or hook.prior_force_forward or
            not isinstance(linear, comfy.ops.MixedPrecisionOp) or
            not isinstance(linear.weight, QuantizedTensor) or
            comfy.model_management.in_training or linear._full_precision_mm):
        return NotImplemented
    hidden = mlp.fc1(x)
    comfy.ops.run_every_op()
    with comfy.ops.CastBiasWeightContext(linear, hidden, offloadable=True,
                                          compute_dtype=hidden.dtype, want_requant=True) as (weight, bias):
        base = comfy.ops._try_quantized_linear_input_act(hidden, weight, bias, "swiglu", None, 0.0, None, None)
    activated = comfy.ops._eager_input_act(hidden, "swiglu")
    if base is NotImplemented:
        # The module forward retains all patches and IC updates; reuse FC1 output.
        return linear(activated)
    return hook.apply(base, activated)


def _bounded_mlp_forward(mlp, original, fc2_hook=None):
    # Preserve the native or known KJ row-wise forward; arbitrary wrappers may mix tokens.
    method = getattr(original, "__func__", None)
    native = method is type(mlp).forward and type(mlp).__module__ == "comfy.ldm.minimax.model"
    kj = (getattr(method, "__module__", "").replace("\\", "/").endswith("minimax_nodes")
          and "MiniMaxFFNChunkPatch.__get__.<locals>.wrapped_forward" in getattr(method, "__qualname__", ""))
    if not (native or kj):
        return None
    kj_config = inspect.getclosurevars(method).nonlocals.get("self") if kj else None
    if kj and (kj_config is None or not hasattr(kj_config, "num_chunks") or not hasattr(kj_config, "seq_threshold")):
        return None
    def forward(x, *args, **kwargs):
        if kj:
            mlp.kj_num_chunks = kj_config.num_chunks
            mlp.kj_seq_threshold = kj_config.seq_threshold
        if x.ndim != 2 or args or kwargs:
            return original(x, *args, **kwargs)
        output = None
        for start in range(0, x.shape[0], _ADAPTER_ROWS):
            end = min(start + _ADAPTER_ROWS, x.shape[0])
            chunk = x[start:end]
            value = _fused_mlp_chunk(mlp, chunk, fc2_hook) if fc2_hook is not None else NotImplemented
            if value is NotImplemented:
                value = original(chunk)
            if output is None:
                output = value.new_empty((x.shape[0], *value.shape[1:]))
            output[start:end].copy_(value)
        return original(x) if output is None else output
    return forward


class BlockAdapterScope:
    """Keep converted factors only while their owning block is executing."""

    def __init__(self, blocks, hooks):
        self.blocks, self.hooks = blocks, hooks
        self.handles = []
        self.mlp_states = {}

    def inject(self):
        try:
            for block in self.blocks:
                modules = set(block.modules())
                leaders = [hook for hook in self.hooks if isinstance(hook, LinearDelta)
                           and hook.original is not None and hook.module in modules]
                if not leaders:
                    continue
                def enter(_module, _args, leaders=leaders):
                    for hook in leaders:
                        hook._scope = True
                    mlp = getattr(_module, "mlp", None)
                    if mlp is not None:
                        original = mlp.forward
                        fc2_hook = next((hook for hook in leaders if hook.module is getattr(mlp, "fc2", None)), None)
                        bounded = _bounded_mlp_forward(mlp, original, fc2_hook)
                        if bounded is not None:
                            self.mlp_states[mlp] = ("forward" in mlp.__dict__, mlp.__dict__.get("forward"))
                            mlp.forward = bounded
                def leave(_module, _args, output, leaders=leaders):
                    for hook in leaders:
                        hook._cached_factors = None
                        hook._scope = False
                    mlp = getattr(_module, "mlp", None)
                    if mlp in self.mlp_states:
                        had, value = self.mlp_states.pop(mlp)
                        if had:
                            mlp.forward = value
                        else:
                            del mlp.forward
                self.handles.append(block.register_forward_pre_hook(enter))
                self.handles.append(block.register_forward_hook(leave, always_call=True))
        except BaseException:
            self.eject()
            raise

    def eject(self):
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()
        for mlp, (had, value) in self.mlp_states.items():
            if had:
                mlp.forward = value
            else:
                del mlp.forward
        self.mlp_states.clear()
        for hook in self.hooks:
            if isinstance(hook, LinearDelta):
                hook._cached_factors = None
                hook._scope = False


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


class AdapterInjection:
    """Group module updates and restore them before any enclosing injection ejects."""

    def __init__(self, hooks, blocks):
        self.hooks = hooks
        self.blocks = blocks
        self.installed = []
        self.leaders = {}

    def inject(self, _patcher=None):
        if self.installed:
            return
        try:
            for hook in self.hooks:
                if isinstance(hook, LinearDelta):
                    leader = self.leaders.get(hook.module)
                    if leader is not None:
                        leader.group.append(hook)
                        continue
                    hook.group = [hook]
                    self.leaders[hook.module] = hook
                self.installed.append(hook)
                hook.inject()
            scope = BlockAdapterScope(self.blocks, list(self.leaders.values()))
            self.installed.append(scope)
            scope.inject()
        except BaseException:
            self.eject()
            raise

    def eject(self, _patcher=None):
        error = None
        for hook in reversed(self.installed):
            try:
                hook.eject()
            except BaseException as exc:
                if error is None:
                    error = exc
        self.installed.clear()
        for hook in self.leaders.values():
            hook.group = [hook]
            hook._cached_factors = None
            hook._scope = False
        self.leaders.clear()
        if error is not None:
            raise error


@contextmanager
def patcher_adapters(patcher, hooks, blocks):
    """Own a temporary injection without changing foreign injection objects."""
    from comfy.patcher_extension import PatcherInjection

    if patcher.skip_injection:
        raise ValueError("IC adapters require model injections to be enabled")
    manager = AdapterInjection(hooks, blocks)
    previous = patcher.injections
    was_injected = patcher.is_injected
    wrapped = {}
    for key, injections in previous.items():
        wrapped[key] = []
        for injection in injections:
            def eject(p, injection=injection):
                manager.eject(p)
                injection.eject(p)
            wrapped[key].append(PatcherInjection(injection.inject, eject))
    name = "vts_h3_ic_adapters"
    while name in wrapped:
        name += "_"
    wrapped[name] = [PatcherInjection(manager.inject, manager.eject)]
    try:
        with patcher.use_ejected():
            patcher.injections = wrapped
        yield
    finally:
        try:
            with patcher.use_ejected():
                manager.eject()
                patcher.injections = previous
        finally:
            manager.eject()
            patcher.injections = previous
        if patcher.is_injected != was_injected:
            if was_injected:
                patcher.inject_model()
            else:
                patcher.eject_model()


def run_with_hooks(hooks, call, *args, **kwargs):
    """Restore original forwards on success, errors, cancellation, and partial injection."""
    manager = AdapterInjection(hooks, [])
    try:
        manager.inject()
        return call(*args, **kwargs)
    finally:
        manager.eject()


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
