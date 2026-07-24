#!/usr/bin/env python
"""Score a GPU logits dump against the float64 CPU oracle.

`qwen-gpu logits --out X.npy` writes f64 [T, V]; the oracle writes
`logits.bin` + `meta.json` into a directory. Bitwise agreement is impossible
between a finite-precision GPU stack and the f64 reference, so the gate is the
one the rest of this repo uses for candidate kernels: the size of the logit
error and whether the decision (argmax, and the top-k set) still matches.

Usage: diff_gpu_oracle.py GPU.npy ORACLE_DIR [--topk 5]
"""

import argparse
import json
import os
import sys

import numpy as np


def load_oracle(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    logits = np.fromfile(os.path.join(d, "logits.bin"), dtype=np.float64)
    return meta, logits.reshape(meta["T"], meta["V"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gpu_npy")
    p.add_argument("oracle_dir")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--assert-max-abs", type=float, default=None)
    args = p.parse_args()

    gpu = np.load(args.gpu_npy).astype(np.float64)
    meta, ref = load_oracle(args.oracle_dir)
    if gpu.shape != ref.shape:
        print(f"shape mismatch: gpu {gpu.shape} vs oracle {ref.shape}")
        return 2

    d = np.abs(gpu - ref)
    am_gpu, am_ref = gpu.argmax(1), ref.argmax(1)
    agree = int((am_gpu == am_ref).sum())
    k = args.topk
    top_gpu = np.argsort(-gpu, axis=1)[:, :k]
    top_ref = np.argsort(-ref, axis=1)[:, :k]
    overlap = np.mean([len(set(a) & set(b)) / k
                       for a, b in zip(top_gpu, top_ref)])

    print(f"positions   : {gpu.shape[0]}   vocab {gpu.shape[1]}")
    print(f"mean|d|     : {d.mean():.6f}")
    print(f"max|d|      : {d.max():.6f}")
    print(f"argmax      : {agree}/{gpu.shape[0]} MATCH"
          if agree == gpu.shape[0] else
          f"argmax      : {agree}/{gpu.shape[0]} match")
    print(f"top{k} overlap: {overlap * 100:.1f}%")
    if args.assert_max_abs is not None and d.max() > args.assert_max_abs:
        print(f"FAIL: max|d| {d.max():.6f} > {args.assert_max_abs}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
