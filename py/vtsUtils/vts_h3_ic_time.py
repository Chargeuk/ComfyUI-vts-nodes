"""Prepare exact HyperFlow IC timestep projections without loading the whole H3 model.

The two-time equation is independently implemented from published algorithm
facts, including the HyperFlow paper and the Apache-2.0 Video-Rebirth/hyperflow
project. It uses native PyTorch and does not depend on either project.
"""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

_utils_dir = os.path.dirname(__file__)
if _utils_dir not in sys.path:
    sys.path.append(_utils_dir)
from vts_filecache_access import cached_path

_BLOCK_COUNT = 50
_ROLES = ("target", "reference", "audio")
_VERSION = "vts-h3-ic-time-v2"
_RAW_GRID = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)
_TIME_NAMES = tuple(f"time_embedder.linear_{i}.{part}" for i in (1, 2) for part in ("weight", "bias"))


def adjustable_sigmas(steps, start):
    """Interpolate the unshifted IC tail, then apply the native shift-12 transform."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("refinement_steps must be a positive integer")
    if isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start) or not 0 <= start <= 1:
        raise ValueError("refinement_start must be a finite number between 0 and 1")
    raw = torch.tensor(_RAW_GRID[-5:], dtype=torch.float32)
    coordinates = torch.linspace(float(start), 4.0, steps + 1, dtype=torch.float64)
    lower = coordinates.floor().long()
    upper = (lower + 1).clamp(max=4)
    fraction = (coordinates - lower).to(dtype=raw.dtype)
    interpolated = raw[lower] + (raw[upper] - raw[lower]) * fraction
    shifted = 12 * interpolated / (1 + 11 * interpolated)
    return select_sigmas("custom", shifted)


def select_sigmas(schedule, custom_sigmas=None):
    if schedule in ("Built-in IC3", "Built-in IC4", "Built-in IC3 (default)", "up3", "up4"):
        raw = torch.tensor(_RAW_GRID, dtype=torch.float32)
        grid = 12 * raw / (1 + 11 * raw)
        count = 4 if schedule in ("Built-in IC3", "Built-in IC3 (default)", "up3") else 5
        result = grid[-count:]
    elif schedule in ("Custom SIGMAS", "custom"):
        if custom_sigmas is None:
            raise ValueError("Custom SIGMAS requires an input sigma sequence")
        result = torch.as_tensor(custom_sigmas, dtype=torch.float32, device="cpu").detach().clone()
    else:
        raise ValueError(f"Unknown IC sigma schedule {schedule!r}")
    if result.ndim != 1 or result.numel() < 2 or not torch.isfinite(result).all():
        raise ValueError("IC sigmas must be a finite one-dimensional sequence with at least two values")
    # Euler divides by the current sigma; the last endpoint is not evaluated.
    if (result[:-1] <= 0).any() or not torch.isfinite(result[:-1] * 1000).all():
        raise ValueError("Evaluated IC sigmas must be positive and scaled times finite")
    if not torch.isfinite(1 - result).all():
        raise ValueError("IC sigma endpoints must produce finite model times")
    if (result > 1).any() or result[-1] < 0 or (result[:-1] < 1e-6).any() or (result[:-1] <= result[1:]).any():
        logging.warning("[VTS] Experimental IC sigma schedule: H3 clamps very small evaluated sigmas and results may differ from the published recipe")
    return result.contiguous()


def _read_header(path):
    path = Path(cached_path(path, allow_copy=False))
    with path.open("rb") as f:
        length_bytes = f.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        length = struct.unpack("<Q", length_bytes)[0]
        if length < 2 or length > 64 * 1024 * 1024 or 8 + length > path.stat().st_size:
            raise ValueError(f"Invalid safetensors header length: {path}")
        header = f.read(length)
    try:
        return json.loads(header), length_bytes + header
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid safetensors header: {path}") from exc


def _file_id(path):
    path = Path(path).resolve()
    stat = path.stat()
    _, header = _read_header(path)
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "header_sha256": hashlib.sha256(header).hexdigest()}


class _Source:
    def __init__(self, source_path):
        path = Path(source_path).expanduser()
        if not path.exists():
            raise ValueError(f"Reference source {path} is missing; prepare the original transformer_ref shards or a reference pack")
        if path.is_dir():
            indexes = sorted(path.glob("*.safetensors.index.json"))
            if len(indexes) > 1:
                raise ValueError(f"Multiple reference indexes in {path}; select one explicitly")
            path = indexes[0] if indexes else path
        self.locations = {}
        self._resolved_shards = {}
        if path.suffix == ".json":
            mapping = json.loads(path.read_text(encoding="utf-8")).get("weight_map", {})
            for key, shard in mapping.items():
                shard_path = (path.parent / shard).resolve()
                if shard_path.parent != path.parent.resolve():
                    raise ValueError("Reference index contains an unsafe shard path")
                self.locations[key] = shard_path
        else:
            paths = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
            for shard in paths:
                header, _ = _read_header(shard)
                for key in header:
                    if key == "__metadata__":
                        continue
                    if key in self.locations:
                        raise ValueError(f"Duplicate source tensor {key!r}")
                    self.locations[key] = shard.resolve()
        required = list(_TIME_NAMES)
        for i in range(_BLOCK_COUNT):
            required.extend(f"transformer_blocks.{i}.adaln_proj.linear.{part}" for part in ("weight", "bias"))
        required.extend(f"norm_out.linear.{part}" for part in ("weight", "bias"))
        missing = [key for key in required if key not in self.locations]
        if missing:
            raise ValueError(f"Reference source is incomplete; missing {missing[:4]}")
        self.identity = [_file_id(p) for p in sorted({self.locations[k] for k in required})]

    def tensor(self, key):
        source = self.locations[key]
        if source not in self._resolved_shards:
            self._resolved_shards[source] = cached_path(source)
        with safe_open(str(self._resolved_shards[source]), framework="pt", device="cpu") as handle:
            return handle.get_tensor(key).to(torch.float32)


def _adapter(handle, prefix, rank, scale):
    akey, bkey = (f"transformer.{prefix}.lora_{part}.weight" for part in ("A", "B"))
    keys = set(handle.keys())
    if akey not in keys or bkey not in keys:
        raise ValueError(f"HyperFlow missing time adapter pair for {prefix}")
    a, b = handle.get_tensor(akey).float(), handle.get_tensor(bkey).float()
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
        raise ValueError(f"HyperFlow time adapter has invalid dimensions for {prefix}")
    return a, b, scale


def _hyperflow_time(path):
    with safe_open(str(cached_path(path)), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        try:
            gate, rank, alpha = float(meta["hyperflow_gate"]), int(meta["lora_rank"]), float(meta["lora_alpha"])
        except (KeyError, ValueError) as exc:
            raise ValueError("HyperFlow metadata must include gate, rank and alpha") from exc
        if rank <= 0 or not math.isfinite(gate) or not math.isfinite(alpha):
            raise ValueError("Invalid HyperFlow metadata")
        if meta.get("hyperflow") != "true":
            logging.warning("[VTS] HyperFlow metadata flag is absent or unexpected; attempting the supplied time adapter")
        adapters = [[_adapter(handle, f"{prefix}.linear_{i}", rank, alpha / rank) for i in (1, 2)]
                    for prefix in ("time_embedder", "endpoint_time_embedder")]
    digest = hashlib.sha256()
    for pair in adapters:
        for a, b, _ in pair:
            for tensor in (a, b):
                if not torch.isfinite(tensor).all():
                    raise ValueError("HyperFlow time adapter contains nonfinite values; replace the source file")
                digest.update(json.dumps(list(tensor.shape)).encode())
                digest.update(tensor.contiguous().numpy().tobytes())
    identity = {"gate": gate, "rank": rank, "alpha": alpha, "time_adapter_sha256": digest.hexdigest()}
    return identity, adapters


def _adapted_linear(x, weight, bias, adapter):
    a, b, scale = adapter
    if weight.ndim != 2 or bias.shape != (weight.shape[0],) or a.shape[1] != weight.shape[1] or b.shape[0] != weight.shape[0]:
        raise ValueError("HyperFlow time adapter and reference linear dimensions do not match")
    return F.linear(x, weight, bias) + F.linear(F.linear(x, a), b) * scale


def _embed(t, weights, adapters):
    half = weights[0].shape[1] // 2
    if half != 128:
        raise ValueError("Reference time embedder must have 256 sinusoidal inputs")
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    angle = t[:, None] * freq[None, :]
    x = torch.cat((angle.cos(), angle.sin()), dim=-1)
    x = F.silu(_adapted_linear(x, weights[0], weights[1], adapters[0]))
    return _adapted_linear(x, weights[2], weights[3], adapters[1])


def _role_times(sigmas):
    current, following = sigmas[:-1], sigmas[1:]
    target = 1 - current
    reference = target.clamp(min=0.999)
    ones = torch.ones_like(target)
    t = torch.stack((target, reference, ones), dim=1).reshape(-1)
    r = torch.stack((1 - following, reference, ones), dim=1).reshape(-1)
    return t, r


class TimestepData:
    def __init__(self, sigmas, signature, files, cache_hit):
        self.sigmas = sigmas.clone()
        self.signature = signature
        self.cache_hit = cache_hit
        self._files = files
        self._resolved_files = {}

    def projection(self, block_index, step_index, role):
        if block_index != "final" and (not isinstance(block_index, int) or not 0 <= block_index < _BLOCK_COUNT):
            raise ValueError(f"Unknown IC projection {block_index!r}")
        if role not in _ROLES or not 0 <= step_index < self.sigmas.numel() - 1:
            raise ValueError("Invalid IC timestep step or role")
        if block_index not in self._resolved_files:
            self._resolved_files[block_index] = cached_path(self._files[block_index])
        with safe_open(str(self._resolved_files[block_index]), framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor("projections")
            if tensor.dtype != torch.float32:
                raise ValueError("IC timestep cache has an invalid projection dtype; regenerate the cache")
            selected = tensor[step_index, _ROLES.index(role)].clone()
            if not torch.isfinite(selected).all():
                raise ValueError("IC timestep cache contains nonfinite projection values; regenerate the cache")
            return selected


def _valid_cache(path, signature, steps):
    try:
        with safe_open(str(cached_path(path, allow_copy=False)), framework="pt", device="cpu") as handle:
            tensor = handle.get_slice("projections")
            shape = tensor.get_shape()
            return (handle.metadata() or {}).get("signature") == signature and tensor.get_dtype() == "F32" and len(shape) == 3 and tuple(shape[:2]) == (steps, 3) and shape[2] > 0
    except (OSError, ValueError, RuntimeError, KeyError, SafetensorError):
        return False


def _atomic_save(tensors, path, metadata):
    fd, temporary = tempfile.mkstemp(prefix=".ic-time-", suffix=".partial", dir=path.parent)
    os.close(fd)
    try:
        save_file(tensors, temporary, metadata=metadata)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_manifest(path, value):
    fd, temporary = tempfile.mkstemp(prefix=".ic-manifest-", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _cached_without_source(sigmas, hyperflow_id, cache_path):
    root = Path(cache_path).expanduser()
    dirs = [root] if (root / "manifest.json").is_file() else sorted(p for p in root.glob("*") if p.is_dir())
    matches = []
    for directory in dirs:
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            signature = manifest["signature"]
            identity = {key: value for key, value in manifest.items() if key not in ("signature", "provenance")}
            if (directory.name != signature or manifest["version"] != _VERSION
                    or manifest["sigmas"] != sigmas.numpy().tobytes().hex()
                    or manifest["hyperflow"] != hyperflow_id or not isinstance(manifest["source"], list)
                    or hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != signature):
                continue
            keys = list(range(_BLOCK_COUNT)) + ["final"]
            files = {key: directory / f"{key}.safetensors" for key in keys}
            if all(_valid_cache(path, signature, len(sigmas) - 1) for path in files.values()):
                matches.append(TimestepData(sigmas, signature, files, True))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if len(matches) != 1:
        raise ValueError("No unique complete IC timestep cache matches these exact sigmas and HyperFlow file. "
                         "Run scripts/prepare_h3_ic_time.py with --source ORIGINAL_REFERENCE --hyperflow FILE "
                         "--cache-dir CACHE --schedule custom --custom-sigmas SIGMAS, or select the exact cache directory.")
    return matches[0]


def prepare_timestep_data(sigmas, hyperflow_path, source_path, cache_path, *, progress=None):
    return prepare_timestep_data_many([sigmas], hyperflow_path, source_path, cache_path, progress=progress)[0]


def prepare_timestep_data_many(schedules, hyperflow_path, source_path, cache_path, *, progress=None):
    schedules = [select_sigmas("custom", value) for value in schedules]
    if not schedules:
        raise ValueError("At least one IC sigma schedule is required")
    hyperflow_path = Path(hyperflow_path).expanduser().resolve()
    if not hyperflow_path.is_file():
        raise ValueError(f"HyperFlow file {hyperflow_path} is missing; provide its original safetensors file")
    hyperflow_id, adapters = _hyperflow_time(hyperflow_path)
    if source_path is None or str(source_path) == "":
        return [_cached_without_source(sigmas, hyperflow_id, cache_path) for sigmas in schedules]
    source = _Source(source_path)
    weights = [source.tensor(key) for key in _TIME_NAMES]
    gate = hyperflow_id["gate"]
    keys = list(range(_BLOCK_COUNT)) + ["final"]
    plans = []
    for sigmas in schedules:
        identity = {"version": _VERSION, "source": source.identity, "hyperflow": hyperflow_id,
                    "sigmas": sigmas.numpy().tobytes().hex()}
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = Path(cache_path).expanduser() / signature
        directory.mkdir(parents=True, exist_ok=True)
        files = {key: directory / f"{key}.safetensors" for key in keys}
        valid = {key: _valid_cache(path, signature, len(sigmas) - 1) for key, path in files.items()}
        plans.append({"sigmas": sigmas, "identity": identity, "signature": signature, "directory": directory,
                      "files": files, "valid": valid, "hit": all(valid.values())})
    with torch.no_grad():
        for plan in plans:
            if not plan["hit"]:
                t, r = _role_times(plan["sigmas"])
                plan["embedded"] = F.silu((1 - gate) * _embed(t, weights, adapters[0]) + gate * _embed(r, weights, adapters[1]))
                if not torch.isfinite(plan["embedded"]).all():
                    raise ValueError("Nonfinite HyperFlow timestep embedding; check the reference and adapter tensors")
        for count, key in enumerate(keys, 1):
            needed = [plan for plan in plans if not plan["valid"][key]]
            if needed:
                prefix = "norm_out.linear" if key == "final" else f"transformer_blocks.{key}.adaln_proj.linear"
                weight, bias = source.tensor(prefix + ".weight"), source.tensor(prefix + ".bias")
                if weight.ndim != 2 or any(weight.shape[1] != p["embedded"].shape[-1] for p in needed) or bias.shape != (weight.shape[0],):
                    raise ValueError(f"Reference projection {prefix} has incompatible dimensions")
                for plan in needed:
                    projected = F.linear(plan["embedded"], weight, bias).reshape(len(plan["sigmas"]) - 1, 3, -1).contiguous()
                    if not torch.isfinite(projected).all():
                        raise ValueError(f"Nonfinite IC projection {prefix}; check the reference source before regenerating the cache")
                    _atomic_save({"projections": projected}, plan["files"][key], {"signature": plan["signature"]})
                del weight, bias, projected
            if progress:
                progress(count, len(keys), str(key))
    for plan in plans:
        _atomic_manifest(plan["directory"] / "manifest.json", {**plan["identity"], "signature": plan["signature"],
                                                               "provenance": {"hyperflow": str(hyperflow_path)}})
    return [TimestepData(p["sigmas"], p["signature"], p["files"], p["hit"]) for p in plans]
