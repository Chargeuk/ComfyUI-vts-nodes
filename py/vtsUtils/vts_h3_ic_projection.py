"""Apply exact precomputed IC timestep projections for a single sampler call."""

import torch


class ICProjectionHooks:
    """Temporarily replace AdaLN projections, preserving the incoming model.

    Native H3 deduplicates time rows. Virtual rows keep different endpoints
    separate even when reference and target have the same current time.
    """

    def __init__(self, diffusion_model, provider):
        self.model = diffusion_model
        self.provider = provider
        self.step = 0
        self.times = None
        self.roles = None
        self.final_roles = None
        self.curve_states = []
        self._installed = []

    def set_step(self, index):
        if not 0 <= index < len(self.provider.sigmas) - 1:
            raise ValueError("IC sampler step index is outside the prepared timestep data")
        self.step = index
        self.times = self.roles = self.final_roles = None

    def _replace(self, owner, name, replacement):
        original = getattr(owner, name)
        had = name in owner.__dict__
        instance_value = owner.__dict__.get(name)
        self._installed.append((owner, name, had, instance_value))
        setattr(owner, name, replacement(original))

    def inject(self):
        if self._installed:
            raise RuntimeError("IC timestep hooks already installed")
        try:
            self._replace(self.model, "_time_embedding", self._capture_times)
            self._replace(self.model, "_run_blocks", self._capture_roles)
            for index, block in enumerate(self.model.blocks):
                self._replace(block.adaln_proj.linear, "forward", self._projection(index))
            self._replace(self.model.final_layer.adaln_proj.linear, "forward", self._projection("final"))
        except BaseException:
            self.eject()
            raise

    def _capture_times(self, original):
        def capture(unique_t, device, dtype):
            self.times = tuple(float(t) for t in unique_t)
            self.roles = None
            return original(unique_t, device, dtype)
        return capture

    def _capture_roles(self, original):
        def capture(h, t_emb, mod_segments, layout, transformer_options):
            if self.times is None or len(self.times) != t_emb.shape[0]:
                raise ValueError("IC cannot identify the native H3 timestep rows")
            roles = {}
            final_roles = {}
            virtual = {}
            origins = list(range(len(self.times)))
            rewritten = []
            for start, stop, row in mod_segments:
                kinds = {kind for a, b, kind in layout.segments if start < b and stop > a}
                if len(kinds) != 1:
                    raise ValueError("IC cannot identify the role of an H3 modulation segment")
                kind = next(iter(kinds))
                role = ("reference" if kind in ("cond", "ref_img") else
                        "audio" if kind in ("audio", "ref_audio", "cond_audio") else "target")
                row_tensor = torch.as_tensor(row)
                rows = row_tensor.reshape(-1).unique().tolist()
                remapped = row_tensor.clone()
                for item in rows:
                    index = int(item) // 3
                    if index < 0 or index >= len(self.times):
                        raise ValueError("IC encountered an invalid native H3 modulation row")
                    key = (index, role)
                    if key not in virtual:
                        virtual[key] = len(origins)
                        origins.append(index)
                        roles[virtual[key]] = role
                    remapped = torch.where(row_tensor == item,
                                           torch.as_tensor(virtual[key] * 3 + int(item) % 3,
                                                           device=row_tensor.device, dtype=row_tensor.dtype), remapped)
                    if role != "reference":
                        previous = final_roles.setdefault(index, role)
                        if previous != role:
                            raise ValueError("IC target and audio share an unrepresentable final projection row")
                rewritten.append((start, stop, int(remapped) if not isinstance(row, torch.Tensor) else remapped))
            self.roles = roles
            self.final_roles = final_roles
            extended = t_emb[torch.as_tensor(origins, device=t_emb.device)]
            old_times = [state.times for state in self.curve_states]
            try:
                for state in self.curve_states:
                    state.times = state.times[torch.as_tensor(origins, device=state.times.device)]
                return original(h, extended, rewritten, layout, transformer_options)
            finally:
                for state, old in zip(self.curve_states, old_times):
                    state.times = old
        return capture

    def _projection(self, index):
        def wrap(original):
            def forward(x, *args, **kwargs):
                roles = self.final_roles if index == "final" else self.roles
                if roles is None or self.times is None or x.ndim != 2:
                    raise ValueError("IC cannot match prepared projections to native H3 timestep rows")
                output = original(x, *args, **kwargs)
                rows = []
                for i in range(x.shape[0]):
                    role = roles.get(i)
                    if role is None:
                        rows.append(output[i])
                        continue
                    projected = self.provider.projection(index, self.step, role)
                    if projected.ndim != 1 or projected.shape[0] != output.shape[-1] or not torch.isfinite(projected).all():
                        raise ValueError(f"IC timestep projection {index!r}/{role} has an invalid shape or non-finite values")
                    rows.append(projected.to(device=output.device, dtype=output.dtype))
                return torch.stack(rows)
            return forward
        return wrap

    def eject(self):
        for owner, name, had, value in reversed(self._installed):
            if had:
                setattr(owner, name, value)
            else:
                delattr(owner, name)
        self._installed.clear()
        self.times = self.roles = self.final_roles = None
