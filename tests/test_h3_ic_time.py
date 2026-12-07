"""Focused offline tests for IC two-time projections and bounded preparation."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ic = load("ic_time_test", ROOT / "py/vtsUtils/vts_h3_ic_time.py")
cli = load("ic_time_cli_test", ROOT / "scripts/prepare_h3_ic_time.py")


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(ic, "_BLOCK_COUNT", 2)
    torch.manual_seed(391)
    reference = {
        "time_embedder.linear_1.weight": torch.randn(5, 256) * 0.02,
        "time_embedder.linear_1.bias": torch.randn(5),
        "time_embedder.linear_2.weight": torch.randn(4, 5),
        "time_embedder.linear_2.bias": torch.randn(4),
    }
    for prefix in ("transformer_blocks.0.adaln_proj.linear", "transformer_blocks.1.adaln_proj.linear", "norm_out.linear"):
        reference[prefix + ".weight"] = torch.randn(6, 4)
        reference[prefix + ".bias"] = torch.randn(6)
    adapters = {}
    for prefix in ("time_embedder", "endpoint_time_embedder"):
        for n, width, height in ((1, 256, 5), (2, 5, 4)):
            adapters[f"transformer.{prefix}.linear_{n}.lora_A.weight"] = torch.randn(2, width) * 0.03
            adapters[f"transformer.{prefix}.linear_{n}.lora_B.weight"] = torch.randn(height, 2) * 0.04
    source = tmp_path / "reference.safetensors"
    hf = tmp_path / "hf.safetensors"
    save_file(reference, str(source))
    save_file(adapters, str(hf), metadata={"hyperflow": "true", "hyperflow_gate": "0.35", "lora_rank": "2", "lora_alpha": "3"})
    return reference, adapters, source, hf, tmp_path / "cache"


def direct_embedding(t, reference, adapters, prefix):
    frequencies = torch.exp(-math.log(10000) * torch.arange(128) / 128)
    angles = t * frequencies
    x = torch.cat((angles.cos(), angles.sin()))
    for n in (1, 2):
        name = f"time_embedder.linear_{n}"
        a = adapters[f"transformer.{prefix}.linear_{n}.lora_A.weight"]
        b = adapters[f"transformer.{prefix}.linear_{n}.lora_B.weight"]
        x = F.linear(x, reference[name + ".weight"], reference[name + ".bias"]) + 1.5 * F.linear(F.linear(x, a), b)
        if n == 1:
            x = F.silu(x)
    return x


def test_custom_steps_and_roles_match_independent_direct_math(files):
    reference, adapters, source, hf, cache = files
    sigmas = torch.tensor([0.91, 0.6, 0.001, 0.0005, 0.0])
    before_source = hashlib.sha256(source.read_bytes()).hexdigest()
    before_hf = hashlib.sha256(hf.read_bytes()).hexdigest()
    data = ic.prepare_timestep_data(sigmas, hf, source, cache)
    assert not data.cache_hit
    for step in range(len(sigmas) - 1):
        target, end = 1 - sigmas[step], 1 - sigmas[step + 1]
        reference_time = torch.maximum(target, torch.tensor(0.999))
        for role, t, r in (("target", target, end), ("reference", reference_time, reference_time),
                           ("audio", torch.tensor(1.), torch.tensor(1.))):
            embedding = 0.65 * direct_embedding(t, reference, adapters, "time_embedder")
            embedding += 0.35 * direct_embedding(r, reference, adapters, "endpoint_time_embedder")
            for block, name in ((0, "transformer_blocks.0.adaln_proj.linear"), (1, "transformer_blocks.1.adaln_proj.linear"),
                                ("final", "norm_out.linear")):
                expected = F.linear(F.silu(embedding), reference[name + ".weight"], reference[name + ".bias"])
                torch.testing.assert_close(data.projection(block, step, role), expected, rtol=1e-5, atol=1e-5)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before_source
    assert hashlib.sha256(hf.read_bytes()).hexdigest() == before_hf


def test_cache_hit_invalidation_and_resume(files, monkeypatch):
    _, _, source, hf, cache = files
    sigmas = [0.8, 0.4, 0.0]
    original = ic._atomic_save
    calls = []
    def fail_once(tensors, path, metadata):
        calls.append(path)
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")
        return original(tensors, path, metadata)
    monkeypatch.setattr(ic, "_atomic_save", fail_once)
    with pytest.raises(RuntimeError, match="interruption"):
        ic.prepare_timestep_data(sigmas, hf, source, cache)
    monkeypatch.setattr(ic, "_atomic_save", original)
    resumed = ic.prepare_timestep_data(sigmas, hf, source, cache)
    assert not resumed.cache_hit
    assert ic.prepare_timestep_data(sigmas, hf, source, cache).cache_hit
    changed = ic.prepare_timestep_data([0.8, 0.3, 0], hf, source, cache)
    assert changed.signature != resumed.signature and not changed.cache_hit
    first = resumed._files[0]
    first.write_bytes(b"partial")
    assert not ic.prepare_timestep_data(sigmas, hf, source, cache).cache_hit


def test_reference_index_and_changed_adapter_invalidate(files, tmp_path):
    reference, adapters, source, hf, cache = files
    index = tmp_path / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {name: source.name for name in reference}}))
    first = ic.prepare_timestep_data([0.9, 0.2, 0], hf, index, cache)
    adapters["transformer.time_embedder.linear_1.lora_A.weight"][0, 0] += 1
    save_file(adapters, str(hf), metadata={"hyperflow": "true", "hyperflow_gate": "0.35", "lora_rank": "2", "lora_alpha": "3"})
    second = ic.prepare_timestep_data([0.9, 0.2, 0], hf, index, cache)
    assert first.signature != second.signature


def test_complete_cache_works_without_source_and_incomplete_is_rejected(files):
    _, _, source, hf, cache = files
    sigmas = [0.8, 0.4, 0]
    prepared = ic.prepare_timestep_data(sigmas, hf, source, cache)
    source.unlink()
    cached = ic.prepare_timestep_data(sigmas, hf, None, cache)
    assert cached.cache_hit and cached.signature == prepared.signature
    torch.testing.assert_close(cached.projection(0, 1, "target"), prepared.projection(0, 1, "target"))
    prepared._files[0].unlink()
    with pytest.raises(ValueError, match="No unique complete"):
        ic.prepare_timestep_data(sigmas, hf, None, cache)


def test_multiple_schedules_read_each_projection_once(files, monkeypatch):
    _, _, source, hf, cache = files
    seen = []
    original = ic._Source.tensor
    def record(self, key):
        seen.append(key)
        return original(self, key)
    monkeypatch.setattr(ic._Source, "tensor", record)
    results = ic.prepare_timestep_data_many([[0.8, 0.4, 0], [0.9, 0.6, 0.2, 0]], hf, source, cache)
    assert len(results) == 2
    assert seen.count("transformer_blocks.0.adaln_proj.linear.weight") == 1
    assert seen.count("norm_out.linear.weight") == 1


@pytest.mark.parametrize("bad", [[], [0.4], [0, 0.2], [-0.1, 0], [float('nan'), 0]])
def test_reject_bad_sigmas(bad):
    with pytest.raises(ValueError, match="sigma"):
        ic.select_sigmas("custom", bad)


def test_custom_schedules_allow_computable_euler_endpoints(caplog):
    sigmas = [1.2, 0.5, 0.7, 0.7, 1e-8, -0.1]
    torch.testing.assert_close(ic.select_sigmas("custom", sigmas), torch.tensor(sigmas))
    assert "Experimental IC sigma schedule" in caplog.text


def test_hyperflow_cache_is_portable_across_copied_files(files, tmp_path):
    _, adapters, source, hf, cache = files
    sigmas = [0.8, 0.3, 0]
    original = ic.prepare_timestep_data(sigmas, hf, source, cache)
    copied = tmp_path / "different" / "renamed-hyperflow.safetensors"
    copied.parent.mkdir()
    shutil.copyfile(hf, copied)
    source.unlink()
    hf.unlink()
    reused = ic.prepare_timestep_data(sigmas, copied, None, cache)
    assert reused.cache_hit and reused.signature == original.signature
    torch.testing.assert_close(reused.projection(0, 0, "target"), original.projection(0, 0, "target"))
    adapters["transformer.time_embedder.linear_1.lora_A.weight"][0, 0] += 1
    save_file(adapters, str(copied), metadata={"hyperflow": "true", "hyperflow_gate": "0.35", "lora_rank": "2", "lora_alpha": "3"})
    with pytest.raises(ValueError, match="No unique complete"):
        ic.prepare_timestep_data(sigmas, copied, None, cache)


def test_nonfinite_reference_is_rejected_before_cache_write(files):
    reference, _, source, hf, cache = files
    reference["transformer_blocks.0.adaln_proj.linear.weight"][0, 0] = float("nan")
    save_file(reference, str(source))
    with pytest.raises(ValueError, match="Nonfinite IC projection"):
        ic.prepare_timestep_data([0.8, 0], hf, source, cache)
    assert not list(cache.rglob("0.safetensors"))
    assert not list(cache.rglob("manifest.json"))


def test_nonfinite_adapter_is_rejected(files):
    _, adapters, source, hf, cache = files
    adapters["transformer.time_embedder.linear_1.lora_A.weight"][0, 0] = float("inf")
    save_file(adapters, str(hf), metadata={"hyperflow": "true", "hyperflow_gate": "0.35", "lora_rank": "2", "lora_alpha": "3"})
    with pytest.raises(ValueError, match="nonfinite"):
        ic.prepare_timestep_data([0.8, 0], hf, source, cache)


def test_missing_hyperflow_flag_warns_but_usable_data_works(files, caplog):
    _, adapters, source, hf, cache = files
    save_file(adapters, str(hf), metadata={"hyperflow_gate": "0.35", "lora_rank": "2", "lora_alpha": "3"})
    result = ic.prepare_timestep_data([0.8, 0], hf, source, cache)
    assert result.projection(0, 0, "target").isfinite().all()
    assert "flag is absent or unexpected" in caplog.text


def test_cache_rejects_wrong_dtype_and_nonfinite_selected_projection(files):
    _, _, source, hf, cache = files
    prepared = ic.prepare_timestep_data([0.8, 0.3, 0], hf, source, cache)
    path = prepared._files[0]
    save_file({"projections": torch.zeros(2, 3, 6, dtype=torch.float16)}, str(path), metadata={"signature": prepared.signature})
    with pytest.raises(ValueError, match="No unique complete"):
        ic.prepare_timestep_data([0.8, 0.3, 0], hf, None, cache)
    assert not ic.prepare_timestep_data([0.8, 0.3, 0], hf, source, cache).cache_hit
    invalid = torch.zeros(2, 3, 6)
    invalid[0, 0, 0] = float("nan")
    save_file({"projections": invalid}, str(path), metadata={"signature": prepared.signature})
    cached = ic.prepare_timestep_data([0.8, 0.3, 0], hf, None, cache)
    with pytest.raises(ValueError, match="nonfinite projection"):
        cached.projection(0, 0, "target")


def test_builtin_schedule_uses_shifted_grid():
    raw = torch.tensor(ic._RAW_GRID)
    expected = 12 * raw / (1 + 11 * raw)
    torch.testing.assert_close(ic.select_sigmas("up3"), expected[-4:])
    torch.testing.assert_close(ic.select_sigmas("up4"), expected[-5:])


def test_incomplete_source_and_no_hidden_network(files, monkeypatch, tmp_path):
    _, _, source, hf, cache = files
    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network"))
    assert not ic.prepare_timestep_data([0.5, 0], hf, source, cache).cache_hit
    missing = tmp_path / "incomplete.safetensors"
    save_file({"unrelated": torch.ones(1)}, str(missing))
    with pytest.raises(ValueError, match="incomplete"):
        ic.prepare_timestep_data([0.5, 0], hf, missing, cache)


class Response:
    def __init__(self, status, headers, payload):
        self.status, self.headers, self.payload = status, headers, payload
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, count): return self.payload[:count]


@pytest.mark.parametrize("status,header,data", [(200, "bytes 3-5/20", b"abc"), (206, "bytes 0-5/20", b"abc"),
                                                 (206, "bytes 3-5/*", b"abc"), (206, "bytes 3-5/20", b"ab")])
def test_range_rejects_wrong_or_truncated_responses(monkeypatch, status, header, data):
    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *a, **k: Response(status, {"Content-Range": header}, data))
    with pytest.raises(ValueError):
        cli._range("https://example.invalid/file", 3, 3)


def test_range_is_bounded_and_verified(monkeypatch):
    def open_range(request, **kwargs):
        assert request.get_header("Range") == "bytes=3-5"
        return Response(206, {"Content-Range": "bytes 3-5/20"}, b"abc")
    monkeypatch.setattr(cli.urllib.request, "urlopen", open_range)
    assert cli._range("https://example.invalid/file", 3, 3) == (b"abc", 20)
    with pytest.raises(ValueError, match="Invalid reference"):
        cli._range("https://example.invalid/file", 0, 65 * 1024 * 1024)


def test_cli_fetch_pack_resumes_after_failure(files, monkeypatch, tmp_path):
    reference, _, source, _, _ = files
    monkeypatch.setattr(cli.ic, "_BLOCK_COUNT", 2)
    blob = source.read_bytes()
    header_length = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(blob[8:8 + header_length])
    mapping = {name: "shard.safetensors" for name in reference}
    monkeypatch.setattr(cli, "_small_json", lambda url: {"weight_map": mapping})
    monkeypatch.setattr(cli, "_remote_header", lambda shard: ("https://example.invalid/shard", header, 8 + header_length, len(blob), blob[8:8 + header_length]))
    monkeypatch.setattr(cli, "_CHUNK", 64)
    calls = []
    def range_data(url, start, length):
        calls.append((start, length))
        if len(calls) == 3:
            raise OSError("interrupted")
        return blob[start:start + length], len(blob)
    monkeypatch.setattr(cli, "_range", range_data)
    output = tmp_path / "pack.safetensors"
    with pytest.raises(OSError, match="interrupted"):
        cli.fetch_reference_pack(output)
    assert not output.exists()
    calls.clear()
    monkeypatch.setattr(cli, "_range", lambda url, start, length: (blob[start:start + length], len(blob)))
    cli.fetch_reference_pack(output)
    with safe_open(str(output), framework="pt", device="cpu") as handle:
        for key, tensor in reference.items():
            torch.testing.assert_close(handle.get_tensor(key), tensor)


def test_adjustable_sigmas_match_presets_and_interpolate_raw_time():
    assert torch.equal(ic.adjustable_sigmas(4, 0), ic.select_sigmas("up4"))
    assert torch.equal(ic.adjustable_sigmas(3, 1), ic.select_sigmas("up3"))
    assert torch.equal(ic.adjustable_sigmas(1, 1), ic.select_sigmas("up3")[[0, -1]])
    # Start is independent of step count; coordinates for three steps at 0.5
    # are 0.5, 5/3, 17/6, 4 along the raw five-point tail.
    raw = torch.tensor(ic._RAW_GRID[-5:])
    coords = (0.5, 5 / 3, 17 / 6, 4.0)
    values = torch.tensor([float(raw[int(x)]) if x == 4 else
        float(raw[int(x)]) + (float(raw[int(x) + 1]) - float(raw[int(x)])) * (x - int(x))
        for x in coords])
    expected = 12 * values / (1 + 11 * values)
    torch.testing.assert_close(ic.adjustable_sigmas(3, 0.5), expected)
    assert ic.adjustable_sigmas(2, 0.5)[0] == ic.adjustable_sigmas(7, 0.5)[0]
    assert ic.adjustable_sigmas(3, 0)[0] != ic.adjustable_sigmas(3, 1)[0]


@pytest.mark.parametrize("steps,start", [(0, 1), (-1, 1), (1.5, 1), (True, 1),
                                          (3, -0.01), (3, 1.01), (3, float("nan")),
                                          (3, float("inf")), (3, True), (3, "0.5")])
def test_adjustable_sigmas_reject_invalid_inputs(steps, start):
    with pytest.raises(ValueError):
        ic.adjustable_sigmas(steps, start)
