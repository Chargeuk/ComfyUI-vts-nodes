"""Bounded refinement-only bypass for plain H3 linear LoRA stacks."""

import math

import torch
import torch.nn.functional as F
import comfy.ops
from comfy.weight_adapter.lora import LoRAAdapter
from comfy.weight_adapter.base import WeightAdapterBase

from vts_h3_ic_adapters import LinearDelta, BlockAdapterScope, _ADAPTER_ROWS, _bounded_mlp_forward


class GroupedLoRAAdapter(WeightAdapterBase):
    """Use one hook while keeping native per-adapter projections and adds."""
    def __init__(self, weights, strengths):
        self.weights, self.strengths = weights, strengths

    def bypass_forward(self, original, x, *args, **kwargs):
        output = original(x, *args, **kwargs)
        for index, strength in enumerate(self.strengths):
            down, up = self.weights[index * 2:index * 2 + 2]
            delta = F.linear(F.linear(x, down.to(dtype=x.dtype)), up.to(dtype=x.dtype))
            output = output + delta * strength
        return output


class _RefineDelta(LinearDelta):
    def __init__(self, module, down, up, strength):
        super().__init__(module, down, up, strength)
        self._source_factors = (down, up)

    def prepare_factors(self):
        # Native bypass first converts to the module's current weight dtype.
        dtype = getattr(getattr(self.module, "weight", None), "dtype", None)
        if dtype in (torch.float32, torch.float16, torch.bfloat16):
            self.down, self.up = (value.to(dtype=dtype) for value in self._source_factors)

    def inject(self):
        try:
            self.prepare_factors()
            super().inject()
            self._actual_instance_forward = self.had_instance_forward
            # Native bypass ejection can leave the original bound method in
            # the instance; it remains safe for native fusion.
            original = self.instance_forward
            if (self.had_instance_forward and getattr(original, "__self__", None) is self.module
                    and getattr(original, "__func__", None) is type(self.module).forward):
                self.had_instance_forward = False
        except BaseException:
            self.down, self.up = self._source_factors
            raise

    def apply(self, result, x):
        # Native bypass scales in the activation dtype before adding to the base.
        output = result.to(dtype=torch.promote_types(result.dtype, x.dtype)).clone(memory_format=torch.contiguous_format)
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
                delta = F.linear(F.linear(rows[start:stop], down), up)
                delta.mul_(hook.strength)
                target[start:stop].add_(delta)
                del delta
        return output

    def eject(self):
        active = self.original is not None
        had_force = self.had_force_forward
        if active:
            self.had_instance_forward = self._actual_instance_forward
        try:
            super().eject()
        finally:
            self.down, self.up = self._source_factors
        # Match native BypassForwardHook, which leaves a false flag on eject.
        if active and not had_force:
            self.module.comfy_force_forward = False


class _GroupedRefineDelta(_RefineDelta):
    def __init__(self, module, adapter):
        # Eligibility has already checked the shapes; do not scan whole factors
        # again for each stage merely to construct a grouped hook.
        self.module = module
        self._group_source = adapter.weights
        self.strengths = adapter.strengths
        self.down, self.up = self._group_source[:2]
        self._source_factors = (self.down, self.up)
        self.strength, self.part = self.strengths[0], None
        self.original = None
        self.group = [self]
        self._scope = False
        self._cached_factors = None
        self.instance_forward = None
        self.had_instance_forward = False
        self.had_force_forward = False
        self.instance_force_forward = None
        self.prior_force_forward = False

    def prepare_factors(self):
        dtype = getattr(getattr(self.module, "weight", None), "dtype", None)
        if dtype in (torch.float32, torch.float16, torch.bfloat16):
            self.factors = tuple(value.to(dtype=dtype) for value in self._group_source)
        else:
            self.factors = self._group_source
        self.down, self.up = self.factors[:2]

    def apply(self, result, x):
        output = result.to(dtype=torch.promote_types(result.dtype, x.dtype)).clone(memory_format=torch.contiguous_format)
        rows = x.reshape(-1, x.shape[-1])
        target = output.reshape(-1, output.shape[-1])
        key = (x.device, x.dtype)
        if self._scope and self._cached_factors is not None and self._cached_factors[0] == key:
            factors = self._cached_factors[1]
        else:
            factors = tuple(value.to(device=x.device, dtype=x.dtype) for value in self.factors)
            if self._scope:
                self._cached_factors = (key, factors)
        for start in range(0, rows.shape[0], _ADAPTER_ROWS):
            stop = min(start + _ADAPTER_ROWS, rows.shape[0])
            for index, strength in enumerate(self.strengths):
                down, up = factors[index * 2:index * 2 + 2]
                delta = F.linear(F.linear(rows[start:stop], down), up)
                delta.mul_(strength)
                target[start:stop].add_(delta)
                del delta
        return output


class _RefineBlockScope(BlockAdapterScope):
    def inject(self):
        try:
            for block in self.blocks:
                modules = set(block.modules())
                leaders = [h for h in self.hooks if h.original is not None and h.module in modules]
                if not leaders:
                    continue
                def enter(module, _args, leaders=leaders):
                    for hook in leaders:
                        hook._scope = True
                    mlp = getattr(module, "mlp", None)
                    if mlp is None:
                        return
                    original = mlp.forward
                    fc1, fc2 = getattr(mlp, "fc1", None), getattr(mlp, "fc2", None)
                    # Arbitrary layer wrappers can mix rows or add transformations;
                    # do not chunk the enclosing MLP or bypass their forward.
                    for linear in (fc1, fc2):
                        if linear is None:
                            return
                        owner = getattr(linear.forward, "__self__", None)
                        if isinstance(owner, _RefineDelta) and owner.module is linear:
                            if owner.had_instance_forward or owner.prior_force_forward:
                                return
                        elif (getattr(linear.forward, "__func__", None) is not type(linear).forward
                              or getattr(linear, "comfy_force_forward", False)):
                            return
                    hook = next((h for h in leaders if h.module is fc2), None)
                    bounded = _bounded_mlp_forward(mlp, original, hook)
                    if bounded is not None:
                        self.mlp_states[mlp] = ("forward" in mlp.__dict__, mlp.__dict__.get("forward"))
                        mlp.forward = bounded
                def leave(module, _args, output, leaders=leaders):
                    for hook in leaders:
                        hook._cached_factors = None
                        hook._scope = False
                    mlp = getattr(module, "mlp", None)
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


def _plain(hook):
    adapter, module = hook.adapter, hook.module
    # MixedPrecisionOps.Linear is a Module, not torch.nn.Linear; the same
    # MixedPrecisionOp base also covers MoE, which is not a linear target.
    linear = (isinstance(module, torch.nn.Linear) or
              (isinstance(module, comfy.ops.MixedPrecisionOp) and
               type(module).__name__ == "Linear" and
               hasattr(module, "in_features") and hasattr(module, "out_features")))
    if type(adapter) is not LoRAAdapter or not linear:
        return None
    if any(key in adapter.__dict__ for key in ("h", "g", "bypass_forward")):
        return None
    if not isinstance(adapter.weights, (tuple, list)) or len(adapter.weights) != 6:
        return None
    up, down, alpha, mid, dora, reshape = adapter.weights
    if mid is not None or dora is not None or reshape is not None:
        return None
    if not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor):
        return None
    if up.device.type != "cpu" or down.device.type != "cpu" or up.ndim != 2 or down.ndim != 2 or not down.shape[0]:
        return None
    if alpha is not None and (type(alpha) not in (int, float) or not math.isfinite(alpha)):
        return None
    if up.shape != (module.out_features, down.shape[0]) or down.shape[1] != module.in_features:
        return None
    strength = hook.multiplier * (1.0 if alpha is None else alpha / down.shape[0])
    if not math.isfinite(strength):
        return None
    try:
        return _RefineDelta(module, down, up, strength)
    except ValueError:
        return None


def optimized_hooks(hooks, stage_hook_type):
    # Never group across an incompatible update to the same module: its g/h
    # transformation and position in the original wrapper chain may matter.
    by_module = {}
    converted = {}
    adapter_counts = {}
    for hook in hooks:
        adapter = getattr(hook, "adapter", None)
        if adapter is not None:
            adapter_counts[id(adapter)] = adapter_counts.get(id(adapter), 0) + 1
    for hook in hooks:
        module = getattr(hook, "module", None)
        if module is not None:
            by_module.setdefault(module, []).append(hook)
        if type(hook) is stage_hook_type and adapter_counts[id(hook.adapter)] == 1:
            if type(hook.adapter) is GroupedLoRAAdapter:
                converted[hook] = _GroupedRefineDelta(hook.module, hook.adapter)
            else:
                converted[hook] = _plain(hook)
    eligible = {module for module, members in by_module.items()
                if all(converted.get(hook) is not None for hook in members)}
    return [converted[hook] if getattr(hook, "module", None) in eligible else hook for hook in hooks]


class RefinementInjection:
    def __init__(self, hooks, blocks):
        self.hooks, self.blocks = hooks, blocks
        self.installed = []
        self.leaders = {}

    def inject(self):
        try:
            for hook in self.hooks:
                if isinstance(hook, _RefineDelta):
                    leader = self.leaders.get(hook.module)
                    if leader is not None:
                        hook.prepare_factors()
                        leader.group.append(hook)
                        continue
                    hook.group = [hook]
                    self.leaders[hook.module] = hook
                self.installed.append(hook)
                hook.inject()
            scope = _RefineBlockScope(self.blocks, list(self.leaders.values()))
            self.installed.append(scope)
            scope.inject()
        except BaseException:
            self.eject()
            raise

    def eject(self):
        error = None
        while self.installed:
            try:
                self.installed.pop().eject()
            except BaseException as exc:
                if error is None:
                    error = exc
        for hook in self.leaders.values():
            for member in hook.group:
                member.down, member.up = member._source_factors
            hook.group = [hook]
            hook._cached_factors = None
            hook._scope = False
        self.leaders.clear()
        if error is not None:
            raise error
