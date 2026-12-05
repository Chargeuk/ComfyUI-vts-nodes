"""Regression coverage for persistent and process-leased safetensors caching."""

import importlib.util
import inspect
import json
import mmap
import os
from pathlib import Path
import select
import subprocess
import sys
import types

import pytest

PATH = Path(__file__).resolve().parents[1] / "py" / "vtsUtils" / "vts_filecache.py"
spec = importlib.util.spec_from_file_location("vts_filecache_test", PATH)
cache_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache_module)
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux flock cache")

HOLDER = r'''
import importlib.util, json, mmap, sys, types
path, root, source = sys.argv[1:]
spec = importlib.util.spec_from_file_location("filecache_child", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
comfy = types.ModuleType("comfy")
comfy.__path__ = []
utils = types.ModuleType("comfy.utils")
selected = []
def load(ckpt, safe_load=False, device=None, return_metadata=False):
    selected.append(str(ckpt))
    with open(ckpt, "rb") as file:
        return mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
utils.load_torch_file = load
comfy.utils = utils
sys.modules["comfy"] = comfy
sys.modules["comfy.utils"] = utils
module.install(root)
mapped = utils.load_torch_file(source)
print(json.dumps({"path": selected[0], "data": mapped[:].hex()}), flush=True)
for line in sys.stdin:
    if line.strip() == "read":
        print(json.dumps({"data": mapped[:].hex()}), flush=True)
    else:
        break
'''


def receive(process):
    ready, _, _ = select.select([process.stdout], [], [], 15)
    assert ready, "cache holder did not respond"
    line = process.stdout.readline()
    if not line:
        raise AssertionError(process.stderr.read())
    return json.loads(line)


def spawn_holder(root, source):
    return subprocess.Popen([sys.executable, "-u", "-c", HOLDER, str(PATH), str(root), str(source)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def holder(root, source):
    process = spawn_holder(root, source)
    try:
        data = receive(process)
    except BaseException:
        process.kill()
        process.communicate()
        raise
    return process, data


def stop(process):
    if process.poll() is None:
        process.stdin.write("stop\n")
        process.stdin.flush()
    _, err = process.communicate(timeout=15)
    assert process.returncode == 0, err


def write_config(root, directory, max_bytes):
    (root / "vts-filecache.json").write_text(json.dumps({"directory": str(directory), "max_gb": (max_bytes + 0.01) / 1e9, "enabled": True}))


def fake_comfy(monkeypatch, loader):
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    utils = types.ModuleType("comfy.utils")
    utils.load_torch_file = loader
    comfy.utils = utils
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    return utils


def test_defaults_and_relative_configuration(tmp_path):
    enabled, directory, limit = cache_module._config(tmp_path)
    assert enabled and directory == str(tmp_path / "tmp" / "filecache") and limit == 150_000_000_000
    (tmp_path / "vts-filecache.json").write_text('{"directory":"other", "max_gb":0.125, "enabled":false}')
    assert cache_module._config(tmp_path) == (False, str(tmp_path / "other"), 125_000_000)
    (tmp_path / "vts-filecache.json").write_text('{"max_gb": -1}')
    with pytest.raises(ValueError):
        cache_module._config(tmp_path)


@linux_only
def test_loader_signature_passthrough_and_native_error(tmp_path, monkeypatch):
    source = tmp_path / "asset.safetensors"
    source.write_bytes(b"fake model bytes")
    write_config(tmp_path, "cache", 100)
    calls = []
    def native(ckpt, safe_load=False, device=None, return_metadata=False):
        calls.append((ckpt, safe_load, device, return_metadata))
        if return_metadata:
            raise ValueError("native loader error")
        return ckpt
    utils = fake_comfy(monkeypatch, native)
    cache_module.install(tmp_path)
    wrapped = utils.load_torch_file
    assert inspect.signature(wrapped) == inspect.signature(native)
    other = tmp_path / "asset.pt"
    assert wrapped(other, safe_load=True) == other
    cached = wrapped(source, True, device="cpu")
    assert Path(cached).read_bytes() == source.read_bytes()
    assert calls[-1][1:] == (True, "cpu", False)
    with pytest.raises(ValueError, match="native loader error"):
        wrapped(source, return_metadata=True)
    assert len(calls) == 3
    # Idempotent installation must not stack wrappers.
    cache_module.install(tmp_path)
    assert utils.load_torch_file is wrapped


@linux_only
def test_cache_failure_and_missing_source_delegate_to_native(tmp_path, monkeypatch):
    write_config(tmp_path, "cache", 100)
    calls = []
    def native(ckpt, **kwargs):
        calls.append(ckpt)
        raise FileNotFoundError("original native error")
    utils = fake_comfy(monkeypatch, native)
    cache_module.install(tmp_path)
    missing = tmp_path / "missing.sft"
    with pytest.raises(FileNotFoundError, match="original native error"):
        utils.load_torch_file(missing)
    assert calls == [missing]


def test_disabled_and_unsupported_platform_fail_closed(tmp_path, monkeypatch):
    write_config(tmp_path, "cache", 100)
    def native(ckpt):
        return ckpt
    utils = fake_comfy(monkeypatch, native)
    monkeypatch.setattr(cache_module, "fcntl", None)
    cache_module.install(tmp_path)
    assert utils.load_torch_file is native
    assert not (tmp_path / "cache").exists()
    (tmp_path / "vts-filecache.json").write_text('{"enabled":false}')
    cache_module.install(tmp_path)
    assert utils.load_torch_file is native


@linux_only
def test_symlink_suffix_and_cache_root_recursion(tmp_path):
    source = tmp_path / "model-data"
    source.write_bytes(b"abcd")
    alias = tmp_path / "model.sft"
    alias.symlink_to(source)
    cache = cache_module.FileCache(tmp_path / "cache", 100)
    snapshot = cache.resolve(alias)
    assert snapshot.endswith(".safetensors") and Path(snapshot).read_bytes() == b"abcd"
    assert cache.resolve(snapshot) is None


@linux_only
def test_live_mmap_blocks_eviction_until_process_exit(tmp_path):
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    first.write_bytes(b"a" * 16)
    second.write_bytes(b"b" * 16)
    write_config(tmp_path, "cache", 24)
    process, loaded = holder(tmp_path, first)
    try:
        assert loaded["data"] == (b"a" * 16).hex()
        cache = cache_module.FileCache(tmp_path / "cache", 24)
        assert cache.resolve(second) is None
        assert Path(loaded["path"]).exists()
        process.stdin.write("read\n")
        process.stdin.flush()
        assert receive(process)["data"] == (b"a" * 16).hex()
    finally:
        stop(process)
    snapshot = cache.resolve(second)
    assert Path(snapshot).read_bytes() == b"b" * 16
    assert not Path(loaded["path"]).exists()


@linux_only
def test_source_replacement_keeps_old_live_snapshot(tmp_path):
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"a" * 16)
    write_config(tmp_path, "cache", 48)
    process, old = holder(tmp_path, source)
    try:
        before = source.stat()
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"b" * 16)
        os.replace(replacement, source)
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        cache = cache_module.FileCache(tmp_path / "cache", 48)
        new = cache.resolve(source)
        assert new != old["path"] and Path(new).read_bytes() == b"b" * 16
        process.stdin.write("read\n")
        process.stdin.flush()
        assert receive(process)["data"] == (b"a" * 16).hex()
        assert Path(old["path"]).read_bytes() == b"a" * 16
    finally:
        stop(process)


@linux_only
def test_process_crash_releases_lease(tmp_path):
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    first.write_bytes(b"a" * 16)
    second.write_bytes(b"b" * 16)
    write_config(tmp_path, "cache", 24)
    process, old = holder(tmp_path, first)
    cache = cache_module.FileCache(tmp_path / "cache", 24)
    assert cache.resolve(second) is None
    process.kill()
    process.communicate(timeout=15)
    assert Path(cache.resolve(second)).read_bytes() == b"b" * 16
    assert not Path(old["path"]).exists()


@linux_only
def test_concurrent_users_share_one_snapshot(tmp_path):
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"same" * 64)
    write_config(tmp_path, "cache", 512)
    first = spawn_holder(tmp_path, source)
    second = spawn_holder(tmp_path, source)
    try:
        one, two = receive(first), receive(second)
        assert one == two
        assert len(list((tmp_path / "cache" / "objects").iterdir())) == 1
    finally:
        stop(first)
        stop(second)


@linux_only
def test_oversize_partial_and_orphan_cleanup(tmp_path):
    root = tmp_path / "cache"
    cache = cache_module.FileCache(root, 8)
    source = tmp_path / "large.safetensors"
    source.write_bytes(b"x" * 9)
    partial = root / (".part-" + "f" * 32)
    partial.write_bytes(b"stale")
    orphan = root / "objects" / ("a" * 64 + ".safetensors")
    orphan.write_bytes(b"orphan")
    assert cache.resolve(source) is None
    assert not partial.exists() and not orphan.exists()
    assert not list((root / "objects").iterdir())


@linux_only
def test_index_survives_restart_and_lru_updates(tmp_path):
    root = tmp_path / "cache"
    a, b, c = [tmp_path / (name + ".safetensors") for name in ("a", "b", "c")]
    for file in (a, b, c):
        file.write_bytes(file.stem.encode() * 16)
    write_config(tmp_path, "cache", 32)
    for file in (a, b):
        process, _ = holder(tmp_path, file)
        stop(process)
    cache = cache_module.FileCache(root, 32)
    a_path = cache.resolve(a)
    c_path = cache.resolve(c)
    assert Path(a_path).exists() and Path(c_path).exists()
    assert sorted(p.read_bytes() for p in (root / "objects").iterdir()) == [b"a" * 16, b"c" * 16]
    import sqlite3
    with sqlite3.connect(root / "index.sqlite3") as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        entries = db.execute("SELECT source, size, source_mtime_ns, identity_json FROM entries").fetchall()
    assert {row[0] for row in entries} == {str(a), str(c)}
    assert all(row[1] == 16 and json.loads(row[3])[0] == row[0] for row in entries)


@pytest.mark.parametrize("dynamic", [False, True])
@linux_only
def test_native_loader_preserves_cached_path_and_metadata(tmp_path, monkeypatch, dynamic):
    import torch
    from safetensors.torch import save_file

    source = tmp_path / "model.sft"
    expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    save_file({"weight": expected}, str(source), metadata={"purpose": "cache test"})
    write_config(tmp_path, "cache", 10000)
    if dynamic:
        # AIMDO captures its library pointer when model_mmap is imported; use a
        # fresh interpreter so library initialization precedes that import.
        script = r'''
import importlib.util, pathlib, sys
module_path, root, source = sys.argv[1:]
sys.argv = sys.argv[:1]
import comfy_aimdo.control
if not comfy_aimdo.control.init():
    raise RuntimeError("AIMDO library initialization failed")
import torch
from comfy.cli_args import args
args.cpu = True
import comfy.memory_management
import comfy.utils
comfy.memory_management.aimdo_enabled = True
spec = importlib.util.spec_from_file_location("vts_filecache_dynamic_test", module_path)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)
cache.install(root)
tensors, metadata = comfy.utils.load_torch_file(source, safe_load=True, return_metadata=True)
torch.testing.assert_close(tensors["weight"], torch.arange(12, dtype=torch.float32).reshape(3, 4))
assert metadata == {"purpose": "cache test"}
storage = tensors["weight"].untyped_storage()
cached_path = pathlib.Path(storage._comfy_source_path)
assert cached_path.parent == pathlib.Path(root) / "cache" / "objects"
assert cached_path != pathlib.Path(source) and cached_path.read_bytes() == pathlib.Path(source).read_bytes()
assert hasattr(storage, "_comfy_tensor_file_slice")
assert hasattr(storage, "_comfy_tensor_mmap_refs")
'''
        result = subprocess.run([sys.executable, "-c", script, str(PATH), str(tmp_path), str(source)],
                                cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=45)
        assert result.returncode == 0, result.stdout + result.stderr
        return

    from comfy.cli_args import args
    monkeypatch.setattr(args, "cpu", True)
    import comfy.memory_management
    import comfy.utils
    original = comfy.utils.load_torch_file
    monkeypatch.setattr(comfy.utils, "load_torch_file", original)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    cache_module.install(tmp_path)
    tensors, metadata = comfy.utils.load_torch_file(source, safe_load=True, return_metadata=True)
    torch.testing.assert_close(tensors["weight"], expected)
    assert metadata == {"purpose": "cache test"}
    storage = tensors["weight"].untyped_storage()
    cached_path = Path(storage._comfy_source_path)
    assert cached_path.parent == tmp_path / "cache" / "objects"
    assert cached_path != source and cached_path.read_bytes() == source.read_bytes()


@linux_only
def test_cache_hit_does_not_read_source_contents(tmp_path, monkeypatch):
    import builtins
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"x" * 16)
    cache = cache_module.FileCache(tmp_path / "cache", 32)
    cached = cache.resolve(source)
    original_open = builtins.open
    def checked_open(path, *args, **kwargs):
        if os.fspath(path) == str(source):
            pytest.fail("cache hit read the original file")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", checked_open)
    assert cache.resolve(source) == cached


@linux_only
def test_source_changed_while_waiting_is_not_served_stale(tmp_path, monkeypatch):
    import contextlib
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"a" * 16)
    cache = cache_module.FileCache(tmp_path / "cache", 64)
    original = cache._transaction_lock
    @contextlib.contextmanager
    def changed():
        source.write_bytes(b"b" * 17)
        with original():
            yield
    monkeypatch.setattr(cache, "_transaction_lock", changed)
    assert cache.resolve(source) is None
    assert not list((tmp_path / "cache" / "objects").iterdir())


@linux_only
def test_overwrite_does_not_replace_a_live_same_version_orphan(tmp_path):
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"a" * 16)
    write_config(tmp_path, "cache", 64)
    process, loaded = holder(tmp_path, source)
    try:
        # Simulate an index lost independently of the mapped file.
        import sqlite3
        db = sqlite3.connect(tmp_path / "cache" / "index.sqlite3")
        db.execute("DELETE FROM entries")
        db.commit()
        db.close()
        cache = cache_module.FileCache(tmp_path / "cache", 64)
        with pytest.raises(FileExistsError):
            cache.resolve(source)
        assert Path(loaded["path"]).read_bytes() == b"a" * 16
        process.stdin.write("read\n")
        process.stdin.flush()
        assert receive(process)["data"] == (b"a" * 16).hex()
    finally:
        stop(process)


@linux_only
def test_forked_mapping_retains_lease_after_parent_exits(tmp_path):
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    first.write_bytes(b"a" * 16)
    second.write_bytes(b"b" * 16)
    write_config(tmp_path, "cache", 24)
    fork_code = HOLDER.replace(
        'print(json.dumps({"path": selected[0], "data": mapped[:].hex()}), flush=True)',
        'pid = __import__("os").fork()\n'
        'if pid:\n'
        '    __import__("os")._exit(0)\n'
        'print(json.dumps({"path": selected[0], "data": mapped[:].hex()}), flush=True)')
    process = subprocess.Popen([sys.executable, "-u", "-c", fork_code, str(PATH), str(tmp_path), str(first)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        loaded = receive(process)
        assert process.wait(timeout=15) == 0
        cache = cache_module.FileCache(tmp_path / "cache", 24)
        assert cache.resolve(second) is None
        process.stdin.write("read\n")
        process.stdin.flush()
        assert receive(process)["data"] == (b"a" * 16).hex()
        process.stdin.write("stop\n")
        process.stdin.flush()
        # EOF on stdout confirms the mapped grandchild has exited.
        ready, _, _ = select.select([process.stdout], [], [], 15)
        assert ready and process.stdout.read() == ""
        assert Path(cache.resolve(second)).read_bytes() == b"b" * 16
        assert not Path(loaded["path"]).exists()
    finally:
        process.stdin.close()
        process.stdout.close()
        process.stderr.close()


@linux_only
def test_reserves_capacity_before_copying_next_object(tmp_path, monkeypatch):
    import builtins
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    first.write_bytes(b"a" * 16)
    second.write_bytes(b"b" * 16)
    write_config(tmp_path, "cache", 24)
    process, old = holder(tmp_path, first)
    stop(process)
    cache = cache_module.FileCache(tmp_path / "cache", 24)
    original = builtins.open
    checked = []
    def observe(path, *args, **kwargs):
        if os.fspath(path) == str(second):
            assert not Path(old["path"]).exists()
            checked.append(True)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", observe)
    assert Path(cache.resolve(second)).read_bytes() == b"b" * 16
    assert checked == [True]


def test_bad_config_bypasses_without_replacing_native_loader(tmp_path, monkeypatch):
    (tmp_path / "vts-filecache.json").write_text('{"max_gb": "invalid"}')
    def native(ckpt):
        return ckpt
    utils = fake_comfy(monkeypatch, native)
    cache_module.install(tmp_path)
    assert utils.load_torch_file is native
    assert not (tmp_path / "tmp" / "filecache").exists()


@linux_only
def test_crashed_global_lock_holder_leaves_recoverable_partial(tmp_path):
    root = tmp_path / "cache"
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"x" * 16)
    script = r'''
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("child_cache", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cache = module.FileCache(sys.argv[2], 32)
with cache._transaction_lock():
    (pathlib.Path(sys.argv[2]) / (".part-" + "a" * 32)).write_bytes(b"partial")
    print("ready", flush=True)
    sys.stdin.readline()
'''
    process = subprocess.Popen([sys.executable, "-u", "-c", script, str(PATH), str(root)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready, _, _ = select.select([process.stdout], [], [], 15)
        assert ready and process.stdout.readline().strip() == "ready"
        process.kill()
        process.communicate(timeout=15)
        snapshot = cache_module.FileCache(root, 32).resolve(source)
        assert Path(snapshot).read_bytes() == b"x" * 16
        assert not (root / (".part-" + "a" * 32)).exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=15)


@linux_only
def test_symlink_retarget_while_waiting_never_serves_old_snapshot(tmp_path, monkeypatch):
    import contextlib
    one, two = tmp_path / "one", tmp_path / "two"
    one.write_bytes(b"a" * 16)
    two.write_bytes(b"b" * 16)
    alias = tmp_path / "model.safetensors"
    alias.symlink_to(one)
    cache = cache_module.FileCache(tmp_path / "cache", 64)
    original = cache._transaction_lock
    @contextlib.contextmanager
    def retargeted():
        alias.unlink()
        alias.symlink_to(two)
        with original():
            yield
    monkeypatch.setattr(cache, "_transaction_lock", retargeted)
    assert cache.resolve(alias) is None
    assert not list((tmp_path / "cache" / "objects").iterdir())


@linux_only
def test_cache_io_failure_falls_back_to_original_loader(tmp_path, monkeypatch):
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"content")
    write_config(tmp_path, "cache", 100)
    calls = []
    def native(path, safe_load=False, device=None, return_metadata=False):
        calls.append((path, safe_load, device, return_metadata))
        return "native result"
    utils = fake_comfy(monkeypatch, native)
    cache_module.install(tmp_path)
    def fail(*args):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(cache_module.FileCache, "resolve", fail)
    assert utils.load_torch_file(source, safe_load=True, return_metadata=True) == "native result"
    assert calls == [(source, True, None, True)]


def test_persistent_key_ignores_remount_identity_but_checks_inflight_signature(tmp_path, monkeypatch):
    from types import SimpleNamespace
    path = str(tmp_path / "model.safetensors")
    before = SimpleNamespace(st_size=16, st_mtime_ns=1234, st_ctime_ns=22, st_dev=1, st_ino=2)
    remounted = SimpleNamespace(st_size=16, st_mtime_ns=1234, st_ctime_ns=99, st_dev=7, st_ino=8)
    changed = SimpleNamespace(st_size=16, st_mtime_ns=1235, st_ctime_ns=99, st_dev=7, st_ino=8)
    old_identity = cache_module._identity(path, before)
    new_identity = cache_module._identity(path, remounted)
    assert old_identity != new_identity
    assert cache_module._key(old_identity) == cache_module._key(new_identity)
    assert cache_module._key(old_identity) != cache_module._key(cache_module._identity(path, changed))
    monkeypatch.setattr(cache_module.os.path, "realpath", lambda requested: path)
    monkeypatch.setattr(cache_module.os, "stat", lambda requested: remounted)
    assert not cache_module._same_source(path, path, old_identity)


@pytest.mark.parametrize("value", [1e308, 10 ** 400, float("inf"), -1e308])
def test_extreme_cache_limits_fail_closed(tmp_path, monkeypatch, value):
    (tmp_path / "vts-filecache.json").write_text(json.dumps({"max_gb": value}))
    def native(ckpt):
        return ckpt
    utils = fake_comfy(monkeypatch, native)
    cache_module.install(tmp_path)
    assert utils.load_torch_file is native
    assert not (tmp_path / "tmp" / "filecache").exists()


@linux_only
def test_lower_cap_does_not_pin_hit_when_protected_usage_stays_over_limit(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    a.write_bytes(b"a" * 16)
    b.write_bytes(b"b" * 16)
    write_config(tmp_path, "cache", 32)
    protected, first = holder(tmp_path, a)
    other = None
    try:
        other, second = holder(tmp_path, b)
        stop(other)
        other = None
        cache = cache_module.FileCache(tmp_path / "cache", 8)
        assert cache.resolve(b) is None
        assert Path(first["path"]).exists()
        assert not Path(second["path"]).exists()
        identity = cache_module._identity(str(b.resolve()), b.stat())
        assert (cache.root, cache_module._key(identity)) not in cache_module._LEASES
    finally:
        if other is not None:
            stop(other)
        stop(protected)


@linux_only
def test_lower_cap_rechecks_requested_hit_evicted_as_lru(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    a.write_bytes(b"a" * 16)
    b.write_bytes(b"b" * 16)
    write_config(tmp_path, "cache", 32)
    snapshots = []
    for file in (a, b):
        process, item = holder(tmp_path, file)
        snapshots.append(item["path"])
        stop(process)
    cache = cache_module.FileCache(tmp_path / "cache", 16)
    resolved = cache.resolve(a)
    assert resolved == snapshots[0] and Path(resolved).read_bytes() == b"a" * 16
    assert not Path(snapshots[1]).exists()
    assert sum(p.stat().st_size for p in (tmp_path / "cache" / "objects").iterdir()) == 16


@linux_only
def test_lower_cap_trims_unleased_lru_before_pinning_hit(tmp_path):
    files = [tmp_path / (name + ".safetensors") for name in ("a", "b", "c")]
    write_config(tmp_path, "cache", 48)
    snapshots = []
    for file in files:
        file.write_bytes(file.stem.encode() * 16)
        process, item = holder(tmp_path, file)
        snapshots.append(item["path"])
        stop(process)
    cache = cache_module.FileCache(tmp_path / "cache", 32)
    assert cache.resolve(files[2]) == snapshots[2]
    assert not Path(snapshots[0]).exists()
    assert Path(snapshots[1]).exists() and Path(snapshots[2]).exists()


@linux_only
def test_restart_reuses_snapshot_after_synthetic_remount(tmp_path, monkeypatch):
    import builtins
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"same bytes")
    write_config(tmp_path, "cache", 64)
    process, first = holder(tmp_path, source)
    stop(process)
    original_identity = cache_module._identity
    def remounted(path, info):
        stable = original_identity(path, info)
        return stable[:3] + (stable[3] + 100, stable[4] + 1, stable[5] + 1)
    monkeypatch.setattr(cache_module, "_identity", remounted)
    native_open = builtins.open
    def no_source_read(path, *args, **kwargs):
        if os.fspath(path) == str(source):
            pytest.fail("unchanged source was copied after remount")
        return native_open(path, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", no_source_read)
    cache = cache_module.FileCache(tmp_path / "cache", 64)
    assert cache.resolve(source) == first["path"]


@linux_only
def test_direct_reader_uses_installed_cache_without_alias_or_probe_copy(tmp_path, monkeypatch):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = tmp_path / "adapter.safetensors"
    expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    save_file({"lora_A.weight": expected}, str(source), metadata={"alpha": "3"})
    write_config(tmp_path, "cache", 10_000)
    utils = fake_comfy(monkeypatch, lambda path: path)
    cache_module.install(tmp_path)
    access_spec = importlib.util.spec_from_file_location("separate_cache_access", PATH.parent / "vts_filecache_access.py")
    access = importlib.util.module_from_spec(access_spec)
    access_spec.loader.exec_module(access)

    assert access.cached_path(source, allow_copy=False) == source
    assert not list((tmp_path / "cache" / "objects").iterdir())
    snapshot = access.cached_path(source)
    assert Path(snapshot).parent == tmp_path / "cache" / "objects"
    assert utils.load_torch_file(source) == snapshot
    assert access.cached_path(source, allow_copy=False) == snapshot
    with safe_open(str(snapshot), framework="pt", device="cpu") as handle:
        assert handle.metadata() == {"alpha": "3"}
        assert torch.equal(handle.get_tensor("lora_A.weight"), expected)

    # A separately imported cache implementation must still use the already
    # installed resolver and lease, not create another cache instance.
    alias_spec = importlib.util.spec_from_file_location("another_cache_alias", PATH)
    alias = importlib.util.module_from_spec(alias_spec)
    alias_spec.loader.exec_module(alias)
    alias.install(tmp_path)
    assert access.cached_path(source) == snapshot
    assert not alias._LEASES


@linux_only
def test_timestep_reader_probes_without_copy_and_resolves_once_per_instance(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    time_spec = importlib.util.spec_from_file_location("direct_cache_time", PATH.parent / "vts_h3_ic_time.py")
    timing = importlib.util.module_from_spec(time_spec)
    time_spec.loader.exec_module(timing)
    source = tmp_path / "block.safetensors"
    projections = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    save_file({"projections": projections}, str(source), metadata={"signature": "sig"})
    write_config(tmp_path, "cache", 10_000)
    utils = fake_comfy(monkeypatch, lambda path: path)
    cache_module.install(tmp_path)
    assert timing._valid_cache(source, "sig", 1)
    assert not list((tmp_path / "cache" / "objects").iterdir())

    resolve = utils.load_torch_file._vts_filecache_resolve
    calls = []
    def counted(path, **kwargs):
        calls.append((path, kwargs))
        return resolve(path, **kwargs)
    monkeypatch.setattr(utils.load_torch_file, "_vts_filecache_resolve", counted)
    data = timing.TimestepData(torch.tensor([1.0, 0.0]), "sig", {0: source}, True)
    assert torch.equal(data.projection(0, 0, "target"), projections[0, 0])
    assert torch.equal(data.projection(0, 0, "audio"), projections[0, 2])
    assert len(calls) == 1
    assert timing._valid_cache(source, "sig", 1)
    assert len(calls) == 2 and calls[-1][1] == {"allow_copy": False}

    replacement = projections + 100
    save_file({"projections": replacement}, str(source), metadata={"signature": "sig"})
    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    fresh = timing.TimestepData(torch.tensor([1.0, 0.0]), "sig", {0: source}, True)
    assert torch.equal(fresh.projection(0, 0, "target"), replacement[0, 0])
    assert torch.equal(data.projection(0, 0, "target"), projections[0, 0])
    assert len(calls) == 3
