"""Persistent, leased local snapshots for ComfyUI's shared safetensors loader."""

import contextlib
import functools
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
import uuid

try:
    import fcntl
except ImportError:
    fcntl = None

_LOG = logging.getLogger(__name__)
_MAX_BYTES = (1 << 63) - 1
_OBJECT = re.compile(r"^[0-9a-f]{64}\.(?:safetensors|sft)$")
_PARTIAL = re.compile(r"^\.part-[0-9a-f]{32}$")
_LEASES = {}
_GLOBAL_FDS = set()
_FORK_GUARD = threading.Lock()


def _before_fork():
    _FORK_GUARD.acquire()


def _after_parent():
    _FORK_GUARD.release()


def _after_child():
    # Global transaction locks must not survive in a child. Entry leases do:
    # the child may still own inherited mappings until it exits or execs.
    global _FORK_GUARD
    for fd in _GLOBAL_FDS:
        os.close(fd)
    _GLOBAL_FDS.clear()
    _FORK_GUARD = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_parent, after_in_child=_after_child)


def _config(root):
    options = {"enabled": True, "directory": "./tmp/filecache", "max_gb": 150}
    path = Path(root) / "vts-filecache.json"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("vts-filecache.json must contain an object")
        options.update(data)
    enabled, directory, limit = options["enabled"], options["directory"], options["max_gb"]
    if not isinstance(enabled, bool) or not isinstance(directory, str) or not directory.strip():
        raise ValueError("Invalid VTS file cache enabled or directory setting")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)):
        raise ValueError("Invalid VTS file cache max_gb setting")
    # Bound before float conversion: huge JSON integers can overflow isfinite.
    if isinstance(limit, int):
        if limit < 0 or limit > _MAX_BYTES // 1_000_000_000:
            raise ValueError("Invalid VTS file cache max_gb setting")
        max_bytes = limit * 1_000_000_000
    else:
        if not math.isfinite(limit) or limit < 0 or limit > _MAX_BYTES / 1_000_000_000:
            raise ValueError("Invalid VTS file cache max_gb setting")
        max_bytes = int(limit * 1_000_000_000)
        if max_bytes > _MAX_BYTES:
            raise ValueError("Invalid VTS file cache max_gb setting")
    directory = Path(directory).expanduser()
    if not directory.is_absolute():
        directory = Path(root) / directory
    return enabled, os.path.realpath(directory), max_bytes


def _identity(path, stat):
    return (path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino)


def _same_source(requested, source, identity):
    return os.path.realpath(requested) == source and _identity(source, os.stat(source)) == identity


def _key(identity):
    # Mount-specific device, inode and ctime are only transient race checks.
    return hashlib.sha256(json.dumps(identity[:3], ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


class FileCache:
    def __init__(self, directory, max_bytes):
        if fcntl is None or not sys.platform.startswith("linux"):
            raise OSError("VTS file cache requires Linux advisory locks")
        self.root = os.path.realpath(directory)
        self.max_bytes = max_bytes
        self.objects = os.path.join(self.root, "objects")
        self.leases = os.path.join(self.root, "leases")
        os.makedirs(self.root, exist_ok=True)
        for directory in (self.objects, self.leases):
            if os.path.islink(directory):
                raise OSError("VTS file cache directories must not be symlinks")
            os.makedirs(directory, exist_ok=True)
        self.lockfile = os.path.join(self.root, "cache.lock")
        self.database = os.path.join(self.root, "index.sqlite3")

    @contextlib.contextmanager
    def _transaction_lock(self):
        with _FORK_GUARD:
            fd = os.open(self.lockfile, os.O_CREAT | os.O_RDWR, 0o600)
            _GLOBAL_FDS.add(fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with _FORK_GUARD:
                _GLOBAL_FDS.discard(fd)
                os.close(fd)

    def _db(self):
        db = sqlite3.connect(self.database, timeout=30)
        try:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("Unsupported VTS file cache index version")
            db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, filename TEXT NOT NULL, size INTEGER NOT NULL, last_used INTEGER NOT NULL, source TEXT NOT NULL, source_mtime_ns INTEGER NOT NULL, identity_json TEXT NOT NULL)")
            if version == 0:
                db.execute("PRAGMA user_version=1")
            return db
        except BaseException:
            db.close()
            raise

    def _lease_path(self, key):
        return os.path.join(self.leases, key + ".lock")

    def _pin(self, key):
        identity = (self.root, key)
        if identity not in _LEASES:
            fd = os.open(self._lease_path(key), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
            except BaseException:
                os.close(fd)
                raise
            # Intentionally never unlock or close: returned tensors can keep a
            # native mmap alive after the loader returns, including across fork.
            _LEASES[identity] = fd

    def _remove_unpinned(self, filename):
        if not _OBJECT.fullmatch(filename):
            raise ValueError("Invalid cached object filename")
        key = filename.split(".", 1)[0]
        fd = os.open(self._lease_path(key), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            try:
                os.unlink(os.path.join(self.objects, filename))
            except FileNotFoundError:
                pass
            return True
        finally:
            os.close(fd)

    def _reconcile(self, db):
        for item in os.scandir(self.root):
            if _PARTIAL.fullmatch(item.name) and item.is_file(follow_symlinks=False):
                os.unlink(item.path)
        rows = {row[0]: row[1] for row in db.execute("SELECT filename, key FROM entries")}
        present = set()
        used = 0
        for item in os.scandir(self.objects):
            if not _OBJECT.fullmatch(item.name):
                continue
            if item.is_symlink() or not item.is_file(follow_symlinks=False):
                raise OSError("Invalid cache object")
            if item.name not in rows and self._remove_unpinned(item.name):
                continue
            used += item.stat(follow_symlinks=False).st_size
            present.add(item.name)
        for filename, key in rows.items():
            if filename not in present:
                db.execute("DELETE FROM entries WHERE key=?", (key,))
        return used

    def _reserve(self, db, used, needed):
        if needed > self.max_bytes:
            return False
        for key, filename, size in db.execute("SELECT key, filename, size FROM entries ORDER BY last_used, key").fetchall():
            if used + needed <= self.max_bytes:
                break
            if not _OBJECT.fullmatch(filename) or not filename.startswith(key + "."):
                raise ValueError("Invalid cache index entry")
            actual_size = os.stat(os.path.join(self.objects, filename), follow_symlinks=False).st_size
            if self._remove_unpinned(filename):
                db.execute("DELETE FROM entries WHERE key=?", (key,))
                used -= actual_size
        return used + needed <= self.max_bytes

    def resolve(self, filename, *, allow_copy=True):
        requested = os.path.abspath(os.fsdecode(os.fspath(filename)))
        source = os.path.realpath(requested)
        if os.path.commonpath((self.root, source)) == self.root:
            return None
        stat = os.stat(source)
        if not os.path.isfile(source):
            return None
        identity = _identity(source, stat)
        key = _key(identity)
        # Both native suffixes use the same loader; a canonical suffix also
        # handles symlinks whose target has no safetensors extension.
        object_name = key + ".safetensors"
        destination = os.path.join(self.objects, object_name)
        with self._transaction_lock():
            # The source may have changed while this process waited for a copy.
            if not _same_source(requested, source, identity):
                return None
            db = self._db()
            try:
                used = self._reconcile(db)
                if used > self.max_bytes:
                    # Do not pin the requested hit before LRU trimming: it may
                    # itself be the oldest evictable snapshot.
                    self._reserve(db, used, 0)
                    used = self._reconcile(db)
                    if used > self.max_bytes:
                        db.commit()
                        return None
                entry = db.execute("SELECT filename, size FROM entries WHERE key=?", (key,)).fetchone()
                if entry is not None:
                    if entry != (object_name, stat.st_size) or os.path.islink(destination) or os.stat(destination).st_size != stat.st_size:
                        raise OSError("Invalid cached snapshot")
                    self._pin(key)
                    db.execute("UPDATE entries SET last_used=? WHERE key=?", (time.time_ns(), key))
                    db.commit()
                    return destination if _same_source(requested, source, identity) else None
                if not allow_copy:
                    db.commit()
                    return None
                if not self._reserve(db, used, stat.st_size):
                    db.commit()
                    return None
                temporary = os.path.join(self.root, ".part-" + uuid.uuid4().hex)
                try:
                    with open(source, "rb") as src, open(temporary, "xb") as dst:
                        if _identity(source, os.fstat(src.fileno())) != identity:
                            raise OSError("Source changed before caching")
                        remaining = stat.st_size
                        while remaining:
                            block = src.read(min(8 * 1024 * 1024, remaining))
                            if not block:
                                raise OSError("Source truncated during caching")
                            dst.write(block)
                            remaining -= len(block)
                        if (src.read(1) or _identity(source, os.fstat(src.fileno())) != identity
                                or not _same_source(requested, source, identity)):
                            raise OSError("Source changed during caching")
                        dst.flush()
                        os.fsync(dst.fileno())
                    os.chmod(temporary, 0o444)
                    # Hard-link publication is create-only: never replace an
                    # immutable version that a process may already have mapped.
                    os.link(temporary, destination)
                    os.unlink(temporary)
                    db.execute("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)",
                               (key, object_name, stat.st_size, time.time_ns(), source, stat.st_mtime_ns,
                                json.dumps(identity[:3], ensure_ascii=True, separators=(",", ":"))))
                    self._pin(key)
                    db.commit()
                    return destination if _same_source(requested, source, identity) else None
                finally:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
            finally:
                db.close()


def install(root):
    """Install once; ordinary loads and native loader errors retain their behavior."""
    import comfy.utils

    current = comfy.utils.load_torch_file
    if getattr(current, "_vts_filecache_wrapper", False):
        return
    try:
        enabled, directory, limit = _config(root)
        if not enabled:
            return
        cache = FileCache(directory, limit)
    except (OSError, ValueError, TypeError, OverflowError, json.JSONDecodeError) as exc:
        _LOG.warning("VTS file cache disabled: %s", exc)
        return

    def resolve_path(path, *, allow_copy=True):
        try:
            name = os.fsdecode(os.fspath(path))
        except TypeError:
            return path
        if not name.lower().endswith((".safetensors", ".sft")):
            return path
        try:
            snapshot = cache.resolve(path, allow_copy=allow_copy)
        except Exception as exc:
            _LOG.warning("VTS file cache bypass for %s: %s", name, exc)
            snapshot = None
        return snapshot if snapshot is not None else path

    @functools.wraps(current)
    def cached(ckpt, *args, **kwargs):
        return current(resolve_path(ckpt), *args, **kwargs)

    cached._vts_filecache_wrapper = True
    cached._vts_filecache_resolve = resolve_path
    comfy.utils.load_torch_file = cached
