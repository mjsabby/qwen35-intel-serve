#!/usr/bin/env python3
"""Drive llama.cpp's SYCL server over the EXACT token stream used for the
other three engines, and read its own timings back.

/completion accepts `prompt` as an array of token ids, so this bypasses
tokenization entirely: llama.cpp sees byte-for-byte the ids that
qwen-intel-serve, irun and qwen35-f64-oracle were fed.
"""
import json
import subprocess
import sys
import time
import os
import signal

import httpx

BIN = "/home/muks/llama.cpp/build-sycl-bench/bin/llama-server"
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"
IDS_DIR = ("/tmp/claude-1000/-home-muks-qwen-intel-serve/"
           "5518e9a9-3ec4-4296-8b4b-a6392b6ff437/scratchpad/bench")


def load_ids(n):
    return [int(x) for x in open(f"{IDS_DIR}/ids_{n}.txt").read().split()]


def wait_health(proc, timeout_s=1200):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            r = httpx.get(BASE + "/health", timeout=5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def run(model, extra, label, lengths=(512, 2048), n_predict=32, repeats=2):
    cmd = [BIN, "-m", model, "-ngl", "99", "--host", "127.0.0.1",
           "--port", str(PORT), "-c", "4096", "--no-webui",
           "-np", "1"] + extra
    print(f"\n=== {label} ===")
    print(" ".join(cmd), flush=True)
    log = open(f"/tmp/llama_server_{label.replace(' ', '_')}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    out = {}
    try:
        if not wait_health(proc):
            print(f"  SERVER FAILED TO START (rc={proc.returncode}); "
                  f"see the log", flush=True)
            return None
        with httpx.Client(base_url=BASE, timeout=900) as c:
            for n in lengths:
                ids = load_ids(n)
                rows = []
                for _ in range(repeats):
                    try:
                        r = c.post("/completion", json={
                            "prompt": ids, "n_predict": n_predict,
                            "temperature": 0, "cache_prompt": False,
                            "stream": False})
                    except httpx.ReadTimeout:
                        print(f"  T={n}: TIMED OUT after 900s", flush=True)
                        break
                    if r.status_code != 200:
                        print(f"  T={n}: HTTP {r.status_code} {r.text[:200]}",
                              flush=True)
                        break
                    t = r.json()["timings"]
                    rows.append(t)
                if not rows:
                    continue
                rows.sort(key=lambda t: t["prompt_per_second"])
                med = rows[len(rows) // 2]
                out[n] = {"pp": med["prompt_per_second"],
                          "tg": med["predicted_per_second"],
                          "prompt_n": med["prompt_n"],
                          "predicted_n": med["predicted_n"]}
                print(f"  T={n}: prompt_n={med['prompt_n']} "
                      f"pp={med['prompt_per_second']:.2f} tok/s  "
                      f"tg={med['predicted_per_second']:.2f} tok/s", flush=True)
    finally:
        if proc.poll() is None:
            # SIGTERM, never SIGKILL: a hard-killed 2-GPU process wedges the
            # next Level-Zero context creation on this box.
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                print("  server did not exit within 180s of SIGTERM")
        log.close()
    return out


BF16 = "/home/muks/models/qwen3.6-mtp/Qwen3.6-27B-BF16.gguf"
Q8 = "/home/muks/models/qwen3.6-mtp/Qwen3.6-27B-UD-Q8_K_XL.gguf"

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = {}
    plan = []
    if which in ("all", "bf16"):
        plan += [
            (BF16, ["-sm", "tensor", "-fit", "off", "-fa", "off",
                    "-ub", "512"], "bf16 tensor fa-off"),
            (BF16, ["-sm", "tensor", "-fit", "off", "-fa", "on",
                    "-ub", "512"], "bf16 tensor fa-on"),
        ]
    if which in ("all", "q8"):
        plan += [
            (Q8, ["-sm", "tensor", "-fit", "off", "-fa", "off",
                  "-ub", "512"], "q8 tensor fa-off"),
            (Q8, ["-sm", "tensor", "-fit", "off", "-fa", "on",
                  "-ub", "512"], "q8 tensor fa-on"),
        ]
    if which == "layer":
        plan = [
            (BF16, ["-sm", "layer", "-fa", "off", "-ub", "512"],
             "bf16 layer fa-off"),
            (BF16, ["-sm", "layer", "-fa", "on", "-ub", "512"],
             "bf16 layer fa-on"),
            (Q8, ["-sm", "layer", "-fa", "off", "-ub", "512"],
             "q8 layer fa-off"),
            (Q8, ["-sm", "layer", "-fa", "on", "-ub", "512"],
             "q8 layer fa-on"),
        ]
    for model, extra, label in plan:
        results[label] = run(model, extra, label)
    print("\n=== SUMMARY ===")
    print(json.dumps(results, indent=2))
