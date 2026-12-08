#!/usr/bin/env python3
"""Four-engine B70 comparison on identical token streams.

Engines: this repo, irun, llama.cpp (SYCL) and IAIS. Each one receives the
same prompt token ids -- [bos] + [" benchmark"] * (T - 1) for the synthetic
prefill/decode rows, and one chat-rendered code prompt for the speculative
rows -- batch 1, greedy. Engines run strictly one after another; nothing else
may hold the cards. Results accumulate in a JSON file, so a run can be resumed
engine by engine, and `report` prints the markdown tables.

  tools/compare4.py ours   [--q8]
  tools/compare4.py irun
  tools/compare4.py llama  [--q8] [--configs layer-fa-off,tensor-fa-on,...]
  tools/compare4.py report

IAIS serves Qwen3.8-27B only from its int4 checkpoint and needs a newer
compute runtime than this box has, so it has no live runner: `report` prints
its published figures as a reference row, labelled as such.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("COMPARE4_DIR", "/tmp/compare4"))
RESULTS = OUT / "results.json"
PY = os.environ.get("QWEN_PYTHON", "/home/muks/torch/bin/python")
MODEL = os.environ.get("COMPARE4_MODEL", "Qwen/Qwen3.8-27B")
GGUF_DIR = Path(os.environ.get("COMPARE4_GGUF", "/home/muks/models/qwen3.8-27b"))
GGUF = {"bf16": GGUF_DIR / "Qwen3.8-27B-BF16.gguf",
        "q8": GGUF_DIR / "Qwen3.8-27B-Q8_0.gguf",
        "bf16-legacy": GGUF_DIR / "Qwen3.8-27B-BF16-legacy.gguf"}
LLAMA_BIN = Path(os.environ.get(
    "COMPARE4_LLAMA", "/home/muks/llama.cpp/build-sycl-bench/bin"))
IRUN = Path(os.environ.get("COMPARE4_IRUN", "/home/muks/code/irun"))
ONEAPI = "set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; "
BOS, FILLER = 248046, 27502
LENGTHS = [int(x) for x in os.environ.get(
    "COMPARE4_LENGTHS", "512,2048,8192").split(",")]
DECODE = 64
CODE_PROMPT = ("Write a Python class implementing an LRU cache with get and "
               "put in O(1), with type hints, docstrings and a small pytest "
               "test suite.")
PORT = 8099


def load():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save(key, value):
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    data[key] = value
    RESULTS.write_text(json.dumps(data, indent=2) + "\n")


def gpu_busy():
    out = subprocess.run(
        "ps -eo cmd | grep -E 'qwen-gpu|tools/bench.py|llama-server|"
        "llama-bench|irun-chat|irun-serve|b70-|serve\\.server|longctx' "
        "| grep -v grep", shell=True, capture_output=True, text=True).stdout
    return out.strip()


def synth_ids(n):
    return [BOS] + [FILLER] * (n - 1)


def ids_file(name, ids):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"ids_{name}.txt"
    p.write_text(" ".join(str(i) for i in ids) + "\n")
    return p


def code_ids():
    p = OUT / "ids_code.txt"
    if not p.exists():
        sys.path.insert(0, str(ROOT))
        from serve.chatlib import load_tokenizer, render
        tok = load_tokenizer(MODEL)
        ids = render(tok, [{"role": "user", "content": CODE_PROMPT}],
                     add_generation_prompt=True, enable_thinking=False)
        ids_file("code", ids)
    return [int(x) for x in p.read_text().split()]


def sh(cmd, log, timeout=3600):
    with open(log, "w") as fh:
        return subprocess.run(["bash", "-c", ONEAPI + cmd], stdout=fh,
                              stderr=subprocess.STDOUT, timeout=timeout).returncode


# ---- this repo -----------------------------------------------------------
def run_ours(q8):
    tier = "q8" if q8 else "bf16"
    res = {}
    js = OUT / f"ours_{tier}_plain.json"
    cmd = (f"cd {ROOT} && {PY} tools/bench.py --model {MODEL} --gpus 2 "
           f"{'--q8 ' if q8 else ''}--prompt-tokens "
           f"{','.join(map(str, LENGTHS))} --decode {DECODE} --repeats 3 "
           f"--warmup 1 --max-seq 16384 --json-out {js}")
    rc = sh(cmd, OUT / f"ours_{tier}_plain.log")
    if rc == 0 and js.exists():
        b = json.loads(js.read_text())["benchmark"]
        res["plain"] = {n: {"pp": r["prefill_tok_s"], "tg": r["decode_tok_s"]}
                        for n, r in b["prompts"].items()}
        res["free_vram_gib"] = [x / 2 ** 30 for x in b["free_vram_bytes"]]
    else:
        res["plain_error"] = f"rc={rc}, see ours_{tier}_plain.log"
    res.update(run_ours_mtp(q8))
    save(f"ours-{tier}", res)
    return res


def run_ours_mtp(q8):
    """MTP on the exact code-prompt ids llama.cpp receives (one engine load,
    every draft length)."""
    tier = "q8" if q8 else "bf16"
    code_ids()
    js = OUT / f"ours_{tier}_mtp.json"
    cmd = (f"cd {ROOT} && {PY} tools/compare4.py _mtp_worker "
           f"{'--q8' if q8 else ''} > {js}")
    rc = sh(cmd, OUT / f"ours_{tier}_mtp.log")
    if rc == 0 and js.exists():
        return json.loads(js.read_text().strip().splitlines()[-1])
    return {"mtp_error": f"rc={rc}, see ours_{tier}_mtp.log"}


def mtp_worker(q8):
    sys.path.insert(0, str(ROOT))
    from serve.chatlib import load_tokenizer
    from serve.generate import GenParams
    from serve.sampler import SampleParams
    from serve.spec import SpecEngine, spec_stream
    ids = code_ids()
    tok = load_tokenizer(MODEL)
    spec = SpecEngine(MODEL, gpus=2, max_seq=16384, chunk=1024, q8=q8,
                      fast_verify=True, prewarm=True, seal_allocations=True)
    out = {}
    try:
        for k in (2, 3, 4, 6):
            rows = []
            for _ in range(4):  # first is warm-up
                spec.tokens = None
                gp = GenParams(sampling=SampleParams(temperature=0),
                               max_tokens=192, stop_ids=set(), stop_strings=[])
                for ev in spec_stream(spec, tok, ids, gp, k):
                    if ev["type"] == "done":
                        rows.append(ev["usage"])
            rows = sorted(rows[1:], key=lambda u: u["decode_tok_s"])
            med = rows[len(rows) // 2]
            out[f"mtp_k{k}"] = {"tg": med["decode_tok_s"],
                                "accept": med["spec_accept_rate"]}
    finally:
        spec.close()
    print(json.dumps(out))


# ---- irun (BF16 GGUF only) -------------------------------------------------
def run_irun():
    model = next((GGUF[k] for k in ("bf16-legacy", "bf16")
                  if GGUF[k].exists()), None)
    res = {"model": str(model), "plain": {}}
    pat = re.compile(r"prefill (\d+) tok: [\d.]+ ms \(([\d.]+) tok/s\) \| "
                     r"decode (\d+) tok: [\d.]+ ms \(([\d.]+) tok/s\)")
    for n in LENGTHS:
        f = ids_file(str(n), synth_ids(n))
        log = OUT / f"irun_{n}.log"
        rows = []
        for _ in range(2):
            cmd = (f"cd {IRUN} && ./build/irun-chat {model} build/ops.bin.bin "
                   f"--ids-file {f} -n {DECODE + 1} -W 2 --greedy "
                   f"--ctx {n + DECODE + 64}")
            rc = sh(cmd, log, timeout=1800)
            m = pat.search(log.read_text(errors="replace"))
            if rc != 0 or not m:
                res["plain"][str(n)] = {"error": f"rc={rc}, see {log.name}"}
                break
            rows.append((float(m.group(2)), float(m.group(4))))
        if rows:
            res["plain"][str(n)] = {"pp": max(r[0] for r in rows),
                                    "tg": max(r[1] for r in rows)}
        save("irun-bf16", res)
    return res


# ---- llama.cpp SYCL ----------------------------------------------------------
LLAMA_CONFIGS = {
    "layer-fa-off": ["-sm", "layer", "-fa", "off"],
    "layer-fa-on": ["-sm", "layer", "-fa", "on"],
    "tensor-fa-on": ["-sm", "tensor", "-fit", "off", "-fa", "on"],
    "tensor-fa-on-mtp": ["-sm", "tensor", "-fit", "off", "-fa", "on",
                         "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
    "layer-fa-on-mtp": ["-sm", "layer", "-fa", "on",
                        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
}


def run_llama(q8, configs):
    import urllib.request
    tier = "q8" if q8 else "bf16"
    model = GGUF[tier]
    env = dict(os.environ, LD_LIBRARY_PATH=f"{LLAMA_BIN}:" +
               os.environ.get("LD_LIBRARY_PATH", ""))

    def post(path, body, timeout):
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    for name in configs:
        mtp = name.endswith("-mtp")
        key = f"llama-{tier}-{name}"
        res = {"flags": LLAMA_CONFIGS[name], "plain": {}}
        ctx = max(LENGTHS) + DECODE + 256
        cmd = (f"exec {LLAMA_BIN}/llama-server -m {model} -ngl 99 "
               f"--host 127.0.0.1 --port {PORT} -c {ctx} -np 1 -ub 512 "
               f"--no-webui " + " ".join(LLAMA_CONFIGS[name]))
        log = open(OUT / f"{key}.log", "w")
        proc = subprocess.Popen(["bash", "-c", ONEAPI + cmd], stdout=log,
                                stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            ok, deadline = False, time.time() + 1500
            while time.time() < deadline and proc.poll() is None:
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{PORT}/health", timeout=5)
                    ok = True
                    break
                except Exception:
                    time.sleep(3)
            if not ok:
                res["error"] = f"server did not start (rc={proc.poll()})"
                save(key, res)
                continue
            cases = ([("code", code_ids(), 192)] if mtp else
                     [(str(n), synth_ids(n), DECODE) for n in LENGTHS])
            for label, ids, n_predict in cases:
                rows = []
                try:
                    for _ in range(3):
                        t = post("/completion", {
                            "prompt": ids, "n_predict": n_predict,
                            "temperature": 0, "cache_prompt": False,
                            "stream": False}, 1200)["timings"]
                        rows.append(t)
                except Exception as e:  # timeout / server death
                    res["plain"][label] = {"error": repr(e)[:200]}
                    break
                rows.sort(key=lambda t: t["predicted_per_second"])
                med = rows[len(rows) // 2]
                res["plain"][label] = {
                    "pp": max(t["prompt_per_second"] for t in rows),
                    "tg": med["predicted_per_second"],
                    "prompt_n": med["prompt_n"],
                    "draft_n": med.get("draft_n"),
                    "draft_n_accepted": med.get("draft_n_accepted")}
                save(key, res)
        finally:
            if proc.poll() is None:
                # SIGTERM only: a hard-killed two-GPU process wedges the next
                # Level-Zero context on this box.
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                try:
                    proc.wait(timeout=240)
                except subprocess.TimeoutExpired:
                    res["warning"] = "server did not exit after SIGTERM"
            log.close()
            save(key, res)
            time.sleep(5)


# ---- report --------------------------------------------------------------------
IAIS_REFERENCE = {
    "note": ("published, not run here: int4 (W4A16) only, PCIe 3.0 box, "
             "its own prompts; docs/benchmarks.md and docs/05-perf-model.md"),
    "plain_tg_2card": 53.95, "plain_tg_1card": 33.49,
    "pp_4k_2card_bf16act": 2985, "pp_4k_1card_bf16act": 2032,
    "mtp_code_2card": 138, "dflash_code_2card": 178,
}


def report():
    data = load()

    def cell(v):
        return "—" if v is None else (f"{v:,.0f}" if v >= 100 else f"{v:.2f}")

    print(f"| engine / config | " + " | ".join(
        f"pp{n}" for n in LENGTHS) + " | " + " | ".join(
        f"tg@{n}" for n in LENGTHS) + " |")
    print("|---|" + "---:|" * (2 * len(LENGTHS)))
    for key in sorted(data):
        plain = data[key].get("plain", {})
        if not any(str(n) in plain for n in LENGTHS):
            continue
        pp = [plain.get(str(n), {}).get("pp") for n in LENGTHS]
        tg = [plain.get(str(n), {}).get("tg") for n in LENGTHS]
        print(f"| {key} | " + " | ".join(map(cell, pp + tg)) + " |")
    print("\n| speculative, code prompt | tok/s | acceptance |")
    print("|---|---:|---:|")
    for key in sorted(data):
        for k, row in data[key].items():
            if k.startswith("mtp_k") and isinstance(row, dict):
                print(f"| {key} {k} | {row['tg']:.1f} | {row['accept']:.2f} |")
        code = data[key].get("plain", {}).get("code")
        if code and "tg" in code:
            acc = (code["draft_n_accepted"] / code["draft_n"]
                   if code.get("draft_n") else float("nan"))
            print(f"| {key} | {code['tg']:.1f} | {acc:.2f} |")
    print("\nIAIS reference:", json.dumps(IAIS_REFERENCE))
    errs = {k: v for k, v in data.items()
            if "error" in json.dumps(v)}
    if errs:
        print("\nerrors:", json.dumps(errs, indent=1)[:3000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=("ours", "ours-mtp", "irun", "llama", "report",
                                      "_mtp_worker"))
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--configs", default="layer-fa-off,layer-fa-on,"
                    "tensor-fa-on,tensor-fa-on-mtp")
    a = ap.parse_args()
    if a.engine == "report":
        return report()
    if a.engine == "_mtp_worker":
        return mtp_worker(a.q8)
    busy = gpu_busy()
    if busy:
        sys.exit("refusing to run: another GPU job is active:\n" + busy)
    if a.engine == "ours":
        run_ours(a.q8)
    elif a.engine == "ours-mtp":
        tier = "q8" if a.q8 else "bf16"
        res = load().get(f"ours-{tier}", {})
        res = {k: v for k, v in res.items() if not k.startswith("mtp")}
        res.update(run_ours_mtp(a.q8))
        save(f"ours-{tier}", res)
    elif a.engine == "irun":
        run_irun()
    else:
        run_llama(a.q8, [c for c in a.configs.split(",") if c])
    report()


if __name__ == "__main__":
    main()
