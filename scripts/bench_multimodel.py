#!/usr/bin/env python3
"""多模型完整压测编排：引擎基准（大 batch）+ HTTP 压测 + 长稳

每个模型依次执行：
  1. bench_batched: 32 序列，batch 1/2/4/8/16/32（引擎级并发扫描）
  2. 启动 server（batch-size 8），bench_server: 并发 1/2/4/8，流式 TTFT
  3. bench_server 长稳 120s（并发 8）

用法:
    python scripts/bench_multimodel.py \
        --models 0.6B,1.7B,4B,8B --device cuda:2 --outdir results/multimodel
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url + "/v1/models", timeout=2).read()
            return True
        except Exception:
            time.sleep(2)
    return False


def run(cmd, log, timeout=None) -> bool:
    print("  $ " + " ".join(cmd), flush=True)
    try:
        r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"  [timeout] {cmd[1]}", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="0.6B,1.7B,4B,8B")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--outdir", default="results/multimodel")
    ap.add_argument("--engine-batch-sizes", default="1,2,4,8,16,32")
    ap.add_argument("--num-requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--stability-s", type=int, default=120)
    ap.add_argument("--server-batch-size", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, args.outdir), exist_ok=True)
    log_dir = os.path.join(ROOT, args.outdir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    summary = {}
    for name in [x.strip() for x in args.models.split(",") if x.strip()]:
        model_path = f"/data/hjt1/Qwen3-{name}"
        if not os.path.isdir(model_path):
            print(f"[skip] {name}: {model_path} 不存在", flush=True)
            continue
        print(f"\n{'=' * 60}\n[model] Qwen3-{name}\n{'=' * 60}", flush=True)
        item = {"model": f"Qwen3-{name}", "device": args.device}

        # ---- 1. 引擎级（大 batch 扫描）----
        eng_json = os.path.join(args.outdir, f"engine_{name}.json")
        logf = open(os.path.join(log_dir, f"{name}_engine.log"), "w")
        ok = run([PY, "bench_batched.py", "--model", model_path,
                  "--device", args.device, "--num-seqs", "32",
                  "--min-input-len", "32", "--max-input-len", "128",
                  "--min-output-len", "16", "--max-output-len", "64",
                  "--batch-sizes", args.engine_batch_sizes, "--warmup",
                  "--json-out", eng_json], logf)
        logf.close()
        item["engine_ok"] = ok
        if ok:
            item["engine_json"] = eng_json
            d = json.load(open(os.path.join(ROOT, eng_json)))
            item["engine"] = {
                r["batch_size"]: {
                    "tok_s": round(r["n_tokens"] / r["total_s"], 1),
                    "decode_ms": round(r["decode_ms"] / r["n_tokens"], 2),
                } for r in d["results"] if r["mode"] == "batched"}

        # ---- 2. HTTP 压测 + 3. 长稳 ----
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        srv_log = open(os.path.join(log_dir, f"{name}_server.log"), "w")
        proc = subprocess.Popen(
            [PY, "server.py", "--model", model_path, "--port", str(port),
             "--device", args.device, "--batch-size", str(args.server_batch_size),
             "--max-tokens", str(args.max_tokens), "--no-log-file"],
            cwd=ROOT, stdout=srv_log, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            ready = wait_ready(url, timeout=900)
            item["server_ready_s"] = round(time.time() - t0, 1)
            item["server_ok"] = ready
            if ready:
                srv_json = os.path.join(args.outdir, f"server_{name}.json")
                logf = open(os.path.join(log_dir, f"{name}_server_bench.log"), "w")
                item["http_ok"] = run(
                    [PY, "bench_server.py", "--url", url,
                     "--num-requests", str(args.num_requests),
                     "--concurrency", "1,2,4,8",
                     "--max-tokens", str(args.max_tokens), "--stream",
                     "--json-out", srv_json], logf)
                logf.close()
                if item["http_ok"]:
                    item["http_json"] = srv_json
                    d = json.load(open(os.path.join(ROOT, srv_json)))
                    item["http"] = {
                        r["concurrency"]: {
                            "qps": round(r["qps"], 2),
                            "tok_s": round(r["tokens_per_s"], 1),
                            "ttft_p50_ms": round(r["ttft_p50_ms"], 1),
                            "err_rate": round(r["error_rate"], 4),
                        } for r in d["results"]}

                stab_json = os.path.join(args.outdir, f"stability_{name}.json")
                logf = open(os.path.join(log_dir, f"{name}_stability.log"), "w")
                item["stability_ok"] = run(
                    [PY, "bench_server.py", "--url", url,
                     "--duration", str(args.stability_s),
                     "--concurrency", "8",
                     "--max-tokens", str(args.max_tokens), "--stream",
                     "--json-out", stab_json], logf, timeout=args.stability_s + 300)
                logf.close()
                if item["stability_ok"]:
                    item["stability_json"] = stab_json
                    d = json.load(open(os.path.join(ROOT, stab_json)))
                    r = d["results"][0]
                    item["stability"] = {
                        "requests": r["requests"], "errors": r["errors"],
                        "tok_s": round(r.get("steady_tok_s", r["tokens_per_s"]), 1),
                        "ttft_p50_ms": round(r["ttft_p50_ms"], 1),
                        "lat_p95_ms": round(r["lat_p95_ms"], 1),
                        "drain_s": r.get("drain_s"),
                    }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            srv_log.close()

        summary[name] = item
        with open(os.path.join(ROOT, args.outdir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[done] {name}: engine={item.get('engine_ok')} "
              f"http={item.get('http_ok')} stability={item.get('stability_ok')}",
              flush=True)

    print("\n" + "=" * 60)
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:2000])
    print(f"\n汇总: {os.path.join(args.outdir, 'summary.json')}")


if __name__ == "__main__":
    main()
