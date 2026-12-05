#!/usr/bin/env python3
"""Explicitly prepare HyperFlow IC timestep projections and, optionally, a reference pack."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vts_h3_ic_time", ROOT / "py/vtsUtils/vts_h3_ic_time.py")
ic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ic)

_REVISION = "54a7104b204fb46486cf85c2f600942118186d57"
_BASE = ("https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/resolve/"
         + _REVISION + "/base_model/transformer_ref/")
_INDEX = "diffusion_pytorch_model.safetensors.index.json"
_CHUNK = 8 * 1024 * 1024
_DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8}


def _range(url, start, length):
    if start < 0 or length <= 0 or length > 64 * 1024 * 1024:
        raise ValueError("Invalid reference byte range")
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}",
                                               "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=120) as response:
        content_range = response.headers.get("Content-Range", "")
        expected = f"bytes {start}-{start + length - 1}/"
        if response.status != 206 or not content_range.startswith(expected):
            raise ValueError("Server did not honor the exact HTTP byte range; refusing full checkpoint response")
        try:
            total = int(content_range[len(expected):])
        except ValueError as exc:
            raise ValueError("Invalid HTTP Content-Range") from exc
        if total < start + length:
            raise ValueError("HTTP Content-Range exceeds checkpoint size")
        data = response.read(length + 1)
        if len(data) != length:
            raise ValueError("Truncated or oversized HTTP range response")
        return data, total


def _small_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept-Encoding": "identity"}), timeout=120) as response:
        payload = response.read(16 * 1024 * 1024 + 1)
    if len(payload) > 16 * 1024 * 1024:
        raise ValueError("Reference index is too large")
    return json.loads(payload)


def _remote_header(shard):
    if Path(shard).name != shard or not shard.endswith(".safetensors"):
        raise ValueError("Unsafe shard name in reference index")
    url = _BASE + urllib.parse.quote(shard)
    first, total = _range(url, 0, 8)
    length = struct.unpack("<Q", first)[0]
    if length < 2 or length > 64 * 1024 * 1024 or 8 + length > total:
        raise ValueError("Invalid remote safetensors header length")
    raw, total2 = _range(url, 8, length)
    if total != total2:
        raise ValueError("Remote shard size changed while reading its header")
    return url, json.loads(raw), 8 + length, total, raw


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def fetch_reference_pack(destination, progress=None):
    """Fetch only required tensors via validated ranges; resume a partial pack safely."""
    import hashlib
    destination = Path(destination).expanduser()
    if destination.exists():
        raise ValueError(f"Reference pack already exists: {destination}")
    mapping = _small_json(_BASE + _INDEX).get("weight_map", {})
    names = list(ic._TIME_NAMES)
    names += [f"transformer_blocks.{i}.adaln_proj.linear.{p}" for i in range(ic._BLOCK_COUNT) for p in ("weight", "bias")]
    names += [f"norm_out.linear.{p}" for p in ("weight", "bias")]
    if any(name not in mapping for name in names):
        raise ValueError("Pinned reference index is missing required time/projection tensors")
    headers = {shard: _remote_header(shard) for shard in sorted({mapping[n] for n in names})}
    entries, jobs, offset = {}, [], 0
    for name in names:
        url, header, data_start, total, _ = headers[mapping[name]]
        try:
            desc = header[name]
            shape, dtype = desc["shape"], desc["dtype"]
            begin, end = desc["data_offsets"]
            count = _DTYPE_BYTES[dtype]
            for dim in shape:
                if not isinstance(dim, int) or dim < 0:
                    raise ValueError("Invalid tensor shape")
                count *= dim
            if not isinstance(begin, int) or not isinstance(end, int) or begin < 0 or end - begin != count or data_start + end > total:
                raise ValueError("Invalid tensor byte offsets")
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid remote tensor descriptor for {name}") from exc
        entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + count]}
        jobs.append((url, data_start + begin, count))
        offset += count
    pack_header = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    pack_header += b" " * (-len(pack_header) % 8)
    prefix = struct.pack("<Q", len(pack_header)) + pack_header
    fingerprint = hashlib.sha256(prefix + b"".join(headers[s][4] for s in sorted(headers))).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    manifest = destination.with_name(destination.name + ".partial.json")
    written = 0
    if partial.exists() and manifest.exists():
        state = json.loads(manifest.read_text(encoding="utf-8"))
        if state.get("fingerprint") != fingerprint:
            raise ValueError("Partial reference pack belongs to a different source; choose a new destination")
        written = state.get("written", -1)
        if not isinstance(written, int) or not 0 <= written <= offset or partial.stat().st_size < len(prefix) + written:
            raise ValueError("Incomplete reference pack has invalid resume state")
        with partial.open("rb") as f:
            if f.read(len(prefix)) != prefix:
                raise ValueError("Partial reference pack header does not match")
    else:
        if partial.exists() or manifest.exists():
            raise ValueError("Incomplete reference pack is missing its resume state")
        with partial.open("xb") as f:
            f.write(prefix)
            f.flush()
            os.fsync(f.fileno())
        _atomic_json(manifest, {"fingerprint": fingerprint, "written": 0})
    with partial.open("r+b") as f:
        f.truncate(len(prefix) + written)
        f.seek(len(prefix) + written)
        position = 0
        for url, start, size in jobs:
            local = max(0, min(size, written - position))
            while local < size:
                length = min(_CHUNK, size - local)
                data, _ = _range(url, start + local, length)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                local += length
                written = position + local
                _atomic_json(manifest, {"fingerprint": fingerprint, "written": written})
                if progress:
                    progress(written, offset, "reference bytes")
            position += size
    os.replace(partial, destination)
    manifest.unlink()
    return destination


def _custom(value):
    if value is None:
        return None
    path = Path(value)
    if path.is_file() and path.suffix == ".safetensors":
        with safe_open(str(ic.cached_path(path)), framework="pt", device="cpu") as handle:
            if "sigmas" not in handle.keys():
                raise ValueError("Custom safetensors file must contain a 'sigmas' tensor")
            return handle.get_tensor("sigmas")
    return json.loads(path.read_text(encoding="utf-8") if path.is_file() else value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hyperflow", required=True, help="Original local HyperFlow safetensors file")
    parser.add_argument("--source", required=True, help="Local original shard directory/index or reference pack")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--schedule", choices=("up3", "up4", "both", "custom"), default="both")
    parser.add_argument("--custom-sigmas", help="JSON list, JSON file, or safetensors file containing sigmas")
    parser.add_argument("--fetch-reference", action="store_true", help="Explicitly fetch selected original tensors (~26 GB) by byte range into --source")
    args = parser.parse_args(argv)
    def progress(done, total, label):
        print(f"{label}: {done}/{total}", flush=True)
    if args.fetch_reference:
        print("Fetching selected reference tensors (~26 GB) from the pinned published revision.", flush=True)
        fetch_reference_pack(args.source, progress)
    schedules = ("up3", "up4") if args.schedule == "both" else (args.schedule,)
    grids = [ic.select_sigmas(schedule, _custom(args.custom_sigmas)) for schedule in schedules]
    providers = ic.prepare_timestep_data_many(grids, args.hyperflow, args.source, args.cache_dir, progress=progress)
    for provider in providers:
        print(f"Prepared {len(provider.sigmas) - 1} steps; signature={provider.signature}; cache_hit={provider.cache_hit}")


if __name__ == "__main__":
    main()
