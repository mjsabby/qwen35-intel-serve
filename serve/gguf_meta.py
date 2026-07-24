"""Read a GGUF file's metadata (KV) only — no tensor data — for building the
tokenizer from the GGUF itself. Also resolves a git-LFS pointer path to the
object on the same filesystem (mirrors src/hf_resolver.cpp)."""
from __future__ import annotations

import os
import struct

_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
        10: "<Q", 11: "<q", 12: "<d"}


def resolve_lfs(path: str) -> str:
    """If `path` is a git-LFS pointer, return the object path (ORACLE_LFS_STORE
    or the enclosing worktree's .git/lfs/objects); else return `path`."""
    try:
        if os.path.getsize(path) > 1024:
            return path
        with open(path, "rb") as f:
            head = f.read(1024)
    except OSError:
        return path
    if not head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return path
    oid = ""
    i = head.find(b"oid sha256:")
    if i >= 0:
        for ch in head[i + 11:]:
            c = chr(ch)
            if c in "0123456789abcdefABCDEF":
                oid += c.lower()
            else:
                break
    if len(oid) != 64:
        return path

    def sharded(store):
        for cand in (os.path.join(store, oid[:2], oid[2:4], oid), os.path.join(store, oid)):
            if os.path.exists(cand):
                return cand
        return None

    if (s := os.environ.get("ORACLE_LFS_STORE")):
        if (r := sharded(s)):
            return r
    d = os.path.dirname(os.path.abspath(path))
    while d and d != os.path.dirname(d):
        git = os.path.join(d, ".git")
        if os.path.isdir(git):
            if (r := sharded(os.path.join(git, "lfs", "objects"))):
                return r
            break
        d = os.path.dirname(d)
    raise FileNotFoundError(f"LFS pointer not materialized locally: {path} (oid {oid})")


def read_metadata(path: str) -> dict:
    """Return the GGUF metadata KV as a dict (values decoded; arrays as lists).
    Tensor data is not read."""
    f = open(resolve_lfs(path), "rb")
    if f.read(4) != b"GGUF":
        raise ValueError(f"not a GGUF file: {path}")
    ver, = struct.unpack("<I", f.read(4))
    if ver not in (2, 3):
        raise ValueError(f"unsupported GGUF version {ver}")
    struct.unpack("<Q", f.read(8))  # n_tensors (skip)
    n_kv, = struct.unpack("<Q", f.read(8))

    def rstr():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:  # array
            et, = struct.unpack("<I", f.read(4))
            n, = struct.unpack("<Q", f.read(8))
            return [rval(et) for _ in range(n)]
        return struct.unpack(_FMT[t], f.read(_SZ[t]))[0]

    meta = {}
    for _ in range(n_kv):
        k = rstr()
        t, = struct.unpack("<I", f.read(4))
        meta[k] = rval(t)
    f.close()
    return meta
