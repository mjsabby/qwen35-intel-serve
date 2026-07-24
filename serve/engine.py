"""ctypes binding for libqwen-intel-serve.so + cache management.

One Engine = one loaded model on the GPUs. Not thread-safe: callers
serialize generations (the server holds a lock). The logits buffer is
REUSED across steps — sample from it before the next forward, copy if
you need to keep it.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent


def _find_lib(explicit: str | None) -> str:
    for cand in ([explicit] if explicit else []) + [
        os.environ.get("ORACLE_LIB"),
        str(_REPO / "build-gpu" / "libqwen-intel-serve.so"),
    ]:
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError(
        "libqwen-intel-serve.so not found — build with "
        "`cmake --build build-gpu --target qwen-intel-serve` or set ORACLE_LIB")


def open_error(err: str, max_seq: int) -> str:
    """Engine-open failure, with the KV knob named when it ran out of VRAM.

    The KV cache is sized by max_seq, so a load that fits at one setting can
    fail at a larger one — and the raw backend message is a byte count with no
    hint about which flag controls it."""
    msg = f"oracle_open failed: {err}"
    if "alloc" in err.lower() or "memory" in err.lower():
        msg += (f"\n  The KV cache is sized by --max-seq (currently {max_seq}). "
                f"Retry with a smaller --max-seq, add --q8 to halve the weights, "
                f"or spread across more cards with --gpus/--pin-gpu.")
    return msg


class Engine:
    # Retained ABI values from the original serving surface. Qwen's vision
    # tower is in the checkpoint and is always placed on device 0.
    MMPROJ_DEVICE, MMPROJ_HOST, MMPROJ_LAZY, MMPROJ_CPU = 0, 1, 2, 3

    def __init__(self, model: str, gpus: int = 2, max_seq: int = 65536, chunk: int = 1024,
                 q8: bool = False, flash_prefill: bool = True, mmproj_place: int = 1,
                 verbose: bool = False, lib: str | None = None, mmproj: str | None = None,
                 prewarm: bool = True,
                 seal_allocations: bool | int = True):
        L = ctypes.CDLL(_find_lib(lib))
        L.oracle_open.restype = ctypes.c_void_p
        # (model, gpus, max_seq, chunk, q8, flash_prefill, mmproj_place, verbose, mmproj)
        L.oracle_open.argtypes = ([ctypes.c_char_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
                                  + [ctypes.c_int] * 4 + [ctypes.c_char_p])
        L.oracle_last_error.restype = ctypes.c_char_p
        L.oracle_close.argtypes = [ctypes.c_void_p]
        for name in ("oracle_vocab", "oracle_cache_len", "oracle_sliding_window"):
            getattr(L, name).restype = ctypes.c_int64
            getattr(L, name).argtypes = [ctypes.c_void_p]
        L.oracle_full_cache.restype = ctypes.c_int
        L.oracle_full_cache.argtypes = [ctypes.c_void_p]
        L.oracle_set_cache_len.restype = ctypes.c_int
        L.oracle_set_cache_len.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        L.oracle_reset.argtypes = [ctypes.c_void_p]
        L.oracle_forward.restype = ctypes.c_int64
        L.oracle_forward.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                                     ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
        L.oracle_forward_all.restype = ctypes.c_int64
        L.oracle_forward_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                                         ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
        L.oracle_forward_vision.restype = ctypes.c_int64
        L.oracle_forward_vision.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]
        L.oracle_max_vision_patches.restype = ctypes.c_int64
        L.oracle_max_vision_patches.argtypes = [ctypes.c_void_p]
        L.oracle_forward_media.restype = ctypes.c_int64
        L.oracle_forward_media.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
            ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float)]
        L.oracle_mmproj_load.argtypes = [ctypes.c_void_p]
        L.oracle_mmproj_free.argtypes = [ctypes.c_void_p]
        self._L = L
        self.mmproj_place = int(mmproj_place)
        self._h = L.oracle_open(model.encode(), gpus, max_seq, chunk, int(q8),
                                int(flash_prefill), int(mmproj_place), int(verbose),
                                mmproj.encode() if mmproj else None)
        if not self._h:
            raise RuntimeError(open_error(L.oracle_last_error().decode(), max_seq))
        L.oracle_free_mem.restype = ctypes.c_int64
        L.oracle_free_mem.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.gpus = gpus
        self.model = model
        self.max_seq = max_seq
        self._q8 = bool(q8)
        self.vocab = L.oracle_vocab(self._h)
        self.sliding_window = L.oracle_sliding_window(self._h)
        self.full_cache = bool(L.oracle_full_cache(self._h))
        self.max_vision_patches = int(L.oracle_max_vision_patches(self._h))
        self.tokens: list[int] = []  # ids currently materialized in the KV cache
        self._logits = np.empty(self.vocab, dtype=np.float32)
        self._processor = None
        if prewarm:
            self.prewarm_scratch()
        if seal_allocations:
            mode = 2 if seal_allocations is True else int(seal_allocations)
            self.seal_allocs(mode)

    def prewarm_scratch(self) -> None:
        """Grow lazily-sized forward scratch to its worst case now (a chunk-wide
        prefill + a deep decode), so no request ever allocates. Makes the
        footprint static: a config fits at load or fails at load. Pairs with
        seal_allocs(2) to assert nothing else grows at request time."""
        self._L.oracle_prewarm_scratch.restype = ctypes.c_int
        self._L.oracle_prewarm_scratch.argtypes = [ctypes.c_void_p]
        if self._L.oracle_prewarm_scratch(self._h) != 0:
            raise RuntimeError(self._L.oracle_last_error().decode())

    def seal_allocs(self, mode: int = 1) -> None:
        """Arm the post-load allocation seal (1=log every post-load alloc with a
        backtrace, 2=abort on the first). Call after load+warmup, then run a
        representative request: each hit is a buffer that still grows at request
        time — the worklist for a fully-static footprint."""
        self._L.oracle_seal_allocs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._L.oracle_seal_allocs(self._h, int(mode))

    def free_mem(self) -> list[int]:
        """VRAM left per device after everything this engine has allocated.
        Measured, not modelled: the KV cache and the per-chunk scratch both
        scale with flags the caller sets, so this is the only honest input for
        deciding whether a --max-seq/--chunk pair actually fits."""
        return [int(self._L.oracle_free_mem(self._h, d)) for d in range(self.gpus)]

    def close(self):
        if getattr(self, "_h", None):
            self._L.oracle_close(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # -- raw ops ------------------------------------------------------------
    def _forward(self, ids: list[int]) -> np.ndarray:
        arr = (ctypes.c_int32 * len(ids))(*ids)
        r = self._L.oracle_forward(self._h, arr, len(ids),
                                   self._logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if r < 0:
            raise RuntimeError(f"oracle_forward: {self._L.oracle_last_error().decode()}")
        self.tokens.extend(ids)
        return self._logits

    def reset(self):
        self._L.oracle_reset(self._h)
        self.tokens = []

    # -- prefix-reuse entry points -------------------------------------------
    def ensure(self, ids: list[int]) -> np.ndarray:
        """Bring the cache to exactly `ids` and return the final position's
        logits. Reuses the longest common prefix with the current cache when
        the rollback is safe (ring models can only roll back within the
        sliding window of the current head; otherwise reset + re-prefill)."""
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) > self.max_seq:
            raise ValueError(f"prompt of {len(ids)} exceeds max_seq {self.max_seq}")
        common = 0
        for a, b in zip(self.tokens, ids):
            if a != b:
                break
            common += 1
        if common == len(ids):  # identical: re-forward the last id for logits
            common -= 1
        rollback_min = 0 if self.full_cache else max(0, len(self.tokens) - self.sliding_window)
        if common < rollback_min:
            self.reset()
            common = 0
        elif common < len(self.tokens):
            if self._L.oracle_set_cache_len(self._h, common) != 0:
                raise RuntimeError(self._L.oracle_last_error().decode())
            self.tokens = self.tokens[:common]
        tail = ids[common:]
        # Prefix-reuse consistency. The prefill matmul kernels differ from the T==1
        # decode kernel — q8 dispatches by token count (q8_gemv at T==1 vs
        # tiled/dequant), and bf16 flash-prefill uses DPAS vs the GEMV decode — so a
        # position's logits+KV depend on the batch size it was computed in. A cold
        # prefill computes the final prompt position in the batched kernel while a
        # warm cache re-derives it via the T==1 decode kernel; the two disagree
        # bitwise and greedy output can flip many tokens later. Fix: always compute
        # the FINAL prompt position via the T==1 decode kernel, in every path, so
        # warm == cold. No-op where prefill==decode already (bf16 small / no-flash).
        if len(tail) > 1:
            self._forward(tail[:-1])
            tail = tail[-1:]
        return self._forward(tail)

    def step(self, token_id: int) -> np.ndarray:
        """One decode step: append token, return next-position logits."""
        return self._forward([int(token_id)])

    def forward_all(self, ids: list[int]) -> np.ndarray:
        """Append `ids` and return PER-POSITION logits [len(ids), vocab] (row j =
        distribution after ids[j]). For classic-spec verify (roll back after)."""
        arr = (ctypes.c_int32 * len(ids))(*ids)
        out = np.empty((len(ids), self.vocab), dtype=np.float32)
        r = self._L.oracle_forward_all(self._h, arr, len(ids),
                                       out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if r < 0:
            raise RuntimeError(f"oracle_forward_all: {self._L.oracle_last_error().decode()}")
        self.tokens.extend(ids)
        return out

    def set_cache_len(self, n: int) -> None:
        """Roll the KV cache (and tracked tokens) back to `n` positions."""
        if self._L.oracle_set_cache_len(self._h, int(n)) != 0:
            raise RuntimeError(self._L.oracle_last_error().decode())
        self.tokens = self.tokens[:n]

    def prefill_media(self, ids: list[int],
                      images: list[np.ndarray] | None = None,
                      videos: list[object] | None = None,
                      audios: list[np.ndarray] | None = None) -> np.ndarray:
        """Fresh-cache Qwen image/video prefill.

        The checkpoint's own Qwen3VLProcessor performs resize, normalization,
        temporal patching and merge-block ordering. Image placeholders expand
        to one merged grid. Video placeholders expand exactly as Qwen3.5
        expects: timestamp text followed by one vision block per temporal
        patch. ``videos`` may contain uint8 ``[frames,H,W,3]`` arrays or
        objects exposing ``frames`` and a transformers-compatible ``metadata``
        mapping (the HTTP decoder supplies the latter). Audio is not part of
        these checkpoints and is rejected explicitly.
        """
        images = images or []
        videos = videos or []
        audios = audios or []
        if audios:
            raise ValueError("Qwen3.5/3.6 supports image/video, not audio")
        if not images and not videos:
            return self.ensure(ids)
        if self.max_vision_patches <= 0:
            raise RuntimeError("this checkpoint has no Qwen vision tower")

        if self._processor is None:
            from transformers import AutoProcessor
            from .chatlib import resolve_dir
            self._processor = AutoProcessor.from_pretrained(
                resolve_dir(self.model), local_files_only=True)
        proc = self._processor
        patch = int(proc.image_processor.patch_size)
        merge = int(proc.image_processor.merge_size)
        max_pixels = self.max_vision_patches * patch * patch

        # Process one item at a time. Besides bounding each item against the
        # engine's fixed scratch capacity, this lets decoded videos carry their
        # own FPS/frame-index metadata while plain ndarray callers retain the
        # processor's standard sampling policy.
        image_items: list[tuple[np.ndarray, np.ndarray]] = []
        for image in images:
            media = proc.image_processor(
                images=[np.asarray(image, dtype=np.uint8)],
                return_tensors="np",
                size={"shortest_edge": min(65536, max_pixels),
                      "longest_edge": max_pixels})
            px = np.ascontiguousarray(media["pixel_values"],
                                      dtype=np.float32)
            grid = np.asarray(media["image_grid_thw"][0],
                              dtype=np.int64)
            image_items.append((px, grid))

        video_items: list[tuple[np.ndarray, np.ndarray, list[int]]] = []
        for video in videos:
            frames = np.asarray(getattr(video, "frames", video),
                                dtype=np.uint8)
            if frames.ndim != 4 or frames.shape[-1] != 3:
                raise ValueError(
                    "video must be uint8 [frames,height,width,3]")
            video_kw = {
                "return_tensors": "np",
                "return_metadata": True,
                "size": {
                    "shortest_edge": min(4096, max_pixels),
                    "longest_edge": max_pixels,
                },
            }
            metadata = getattr(video, "metadata", None)
            if metadata is not None:
                video_kw["video_metadata"] = [metadata]
                # The HTTP decoder has already applied Qwen's 2-fps/4..768
                # policy and records the original frame indices.
                video_kw["do_sample_frames"] = False
            media = proc.video_processor(videos=[frames], **video_kw)
            px = np.ascontiguousarray(media["pixel_values_videos"],
                                      dtype=np.float32)
            grid = np.asarray(media["video_grid_thw"][0],
                              dtype=np.int64)
            replacement = proc.replace_video_token(media, 0)
            replacement_ids = proc.tokenizer(
                replacement, add_special_tokens=False)["input_ids"]
            if replacement_ids and not isinstance(replacement_ids[0], int):
                replacement_ids = replacement_ids[0]
            video_items.append(
                (px, grid, [int(x) for x in replacement_ids]))

        total_patches = (sum(x[0].shape[0] for x in image_items)
                         + sum(x[0].shape[0] for x in video_items))
        if total_patches > self.max_vision_patches:
            raise ValueError(
                f"processor produced {total_patches} patches; engine capacity "
                f"is {self.max_vision_patches}")

        image_id = int(proc.image_token_id)
        video_id = int(proc.video_token_id)
        expanded: list[int] = []
        token_types: list[int] = []
        ordered_pixels: list[np.ndarray] = []
        ordered_grids: list[np.ndarray] = []
        image_i = 0
        video_i = 0
        for tid in ids:
            if tid == image_id:
                if image_i >= len(image_items):
                    raise ValueError(
                        "more image placeholders than supplied images")
                px, grid = image_items[image_i]
                n = int(np.prod(grid) // (merge * merge))
                expanded.extend([image_id] * n)
                token_types.extend([1] * n)
                ordered_pixels.append(px)
                ordered_grids.append(grid)
                image_i += 1
                continue
            if tid == video_id:
                if video_i >= len(video_items):
                    raise ValueError(
                        "more video placeholders than supplied videos")
                px, grid, replacement_ids = video_items[video_i]
                expanded.extend(replacement_ids)
                token_types.extend(
                    2 if x == video_id else 0 for x in replacement_ids)
                ordered_pixels.append(px)
                # Qwen3.5 splits [T,H,W] into T independently timestamped
                # [1,H,W] M-RoPE/attention groups. Patch order is already
                # frame-major, so this is also the exact tower segment order.
                ordered_grids.extend(
                    np.asarray([1, grid[1], grid[2]], dtype=np.int64)
                    for _ in range(int(grid[0])))
                video_i += 1
                continue
            expanded.append(int(tid))
            token_types.append(0)
        if image_i != len(image_items):
            raise ValueError("more supplied images than image placeholders")
        if video_i != len(video_items):
            raise ValueError("more supplied videos than video placeholders")
        if len(expanded) > self.max_seq:
            raise ValueError(
                f"expanded multimodal prompt of {len(expanded)} exceeds "
                f"max_seq {self.max_seq}")

        pixels = np.ascontiguousarray(
            np.concatenate(ordered_pixels, axis=0), dtype=np.float32)
        grids = np.ascontiguousarray(
            np.stack(ordered_grids, axis=0), dtype=np.int64)
        self.reset()
        arr = np.ascontiguousarray(expanded, dtype=np.int32)
        types = np.ascontiguousarray(token_types, dtype=np.int32)
        r = self._L.oracle_forward_vision(
            self._h,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(arr),
            pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pixels.shape[0],
            grids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(grids),
            types.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if r < 0:
            raise RuntimeError(
                f"forward_vision: {self._L.oracle_last_error().decode()}")
        self.tokens = expanded
        return self._logits
