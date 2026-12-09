#!/usr/bin/env python3
"""64K 单前缀池化性能客户端（32 条 / 并发 16 / A-B 吞吐口径）。

负载构造（对齐 DSV4.1 64K perf）：
- 每请求总长 65,536 token；
- 共享前缀 59,008 token（461 × 128 block，90.04%），所有请求逐 token 相同；
- 每个请求独有 tail 6,528 token（51 × 128 block），互不相同，必须重算。

采样（对齐 tests/e2e/pull_request/kv_pool_watch.py）：
1) seed：并发 16 发同一 shared+seed tail，灌满各 DP rank 的本地/池前缀；
2) warmup：2 轮 × 2 条；
3) settle 1 s；
4) 计时：32 条、并发 16（2 波 × 16），每波墙钟算 input throughput
   = 16 × 65,536 / 波耗时；总吞吐 = 32 × 65,536 / 两波总耗时。

用法（在 26 宿主运行，容器内有 tokenizer）：
  python3 perf_64k_32x16.py --base-url http://195.121.10.26:8200 \
      --tokenizer-path /home/weight/DeepSeek-V4.1-Flash-1017 \
      --out raw/perf.json

局限：
- 请求经 proxy 分发到 8 个 P rank；B 腿（无池）的本地命中依赖 seed 是否覆盖全部 rank，
  若部分 rank 未覆盖，B 腿吞吐会偏低，需结合 P 侧 prefix_cache_hits 判读。
- 只测 input throughput，不采 TTFT/TPOT。
"""

import argparse
import json
import random
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CORPUS_CANDIDATES = [
    "/vllm-workspace/vllm-ascend/docs/source/tutorials/models/DeepSeek-V4-Flash.md",
    "/vllm-workspace/vllm-ascend/README.md",
]


def load_corpus_ids(tokenizer):
    for path in CORPUS_CANDIDATES:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            continue
        ids = tokenizer.encode(text)
        if len(ids) > 8192:
            return ids
    raise RuntimeError("no usable corpus for tokenizer")


def tile(ids, length):
    if not ids:
        raise ValueError("empty pattern")
    out = []
    while len(out) < length:
        out.extend(ids[: length - len(out)])
    return out


def build_tail(base_ids, length, index, tokenizer):
    # 每请求唯一：从 base 的不同 offset 起切片再循环，首个 block 必然不同
    offset = (index * 131) % max(1, len(base_ids) - length)
    pattern = base_ids[offset:] + base_ids[:offset]
    tail = tile(pattern, length)
    # 再插入请求号对应的少量 token，确保 tail 首块唯一
    uniq_prefix = tokenizer.encode(" tail-%04d " % index)
    if len(uniq_prefix) < length:
        tail[: len(uniq_prefix)] = uniq_prefix
    return tail


def post_completion(base_url, model, prompt_ids, max_tokens, timeout):
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8", "replace"))
    return {
        "latency_s": round(time.time() - t0, 3),
        "usage": body.get("usage", {}),
        "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
    }


def run_batch(base_url, model, prompts, concurrency, max_tokens, timeout):
    results = [None] * len(prompts)
    lock = threading.Lock()
    idx = 0

    def worker():
        nonlocal idx
        while True:
            with lock:
                i = idx
                idx += 1
            if i >= len(prompts):
                return
            try:
                results[i] = post_completion(base_url, model, prompts[i], max_tokens, timeout)
            except Exception as exc:  # noqa: BLE001 - 原样记录失败
                results[i] = {"error": repr(exc)}

    t0 = time.time()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - t0
    return results, elapsed


def get_master_key_count(url, timeout=5):
    text = urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8", "replace")
    for line in text.splitlines():
        if line.startswith("master_key_count "):
            return int(float(line.split()[1]))
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://195.121.10.26:8200")
    ap.add_argument("--tokenizer-path", default="/home/weight/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--model", default="dsv41")
    ap.add_argument("--total-tokens", type=int, default=65536)
    ap.add_argument("--shared-tokens", type=int, default=59008)
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--warmup-rounds", type=int, default=2)
    ap.add_argument("--warmup-requests", type=int, default=2)
    ap.add_argument("--seed-concurrency", type=int, default=16)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--master-metrics", default="http://195.121.10.26:30052/metrics")
    ap.add_argument("--wait-pool-keys-min", type=int, default=0,
                    help=">0 时在 warmup 后等待 master_key_count 达到该值再计时")
    ap.add_argument("--wait-pool-keys-timeout", type=float, default=600.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    base_ids = load_corpus_ids(tokenizer)
    shared = tile(base_ids, args.shared_tokens)
    tail_len = args.total_tokens - args.shared_tokens
    tails = [build_tail(base_ids, tail_len, i, tokenizer) for i in range(args.requests)]
    prompts = [shared + tail for tail in tails]

    result = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": vars(args),
        "token_check": {"shared": len(shared), "tail": len(tails[0]), "total": len(prompts[0])},
        "phases": {},
    }

    if args.seed_concurrency > 0:
        print("[1/5] seed x%d" % args.seed_concurrency, flush=True)
        seed_prompts = [prompts[0]] * args.seed_concurrency
        res, elapsed = run_batch(args.base_url, args.model, seed_prompts,
                                 args.seed_concurrency, args.max_tokens, args.timeout)
        result["phases"]["seed"] = {"elapsed_s": round(elapsed, 3), "results": res}

    print("[2/5] warmup %d x %d" % (args.warmup_rounds, args.warmup_requests), flush=True)
    warm = []
    for rnd in range(args.warmup_rounds):
        res, elapsed = run_batch(args.base_url, args.model,
                                 [prompts[0]] * args.warmup_requests,
                                 args.warmup_requests, args.max_tokens, args.timeout)
        warm.append({"round": rnd + 1, "elapsed_s": round(elapsed, 3), "results": res})
    result["phases"]["warmup"] = warm

    print("[3/5] settle %.1fs" % args.settle, flush=True)
    if args.wait_pool_keys_min > 0:
        deadline = time.time() + args.wait_pool_keys_timeout
        keys = -1
        while time.time() < deadline:
            try:
                keys = get_master_key_count(args.master_metrics)
            except Exception:  # noqa: BLE001
                keys = -1
            print("  pool keys=%d (target %d)" % (keys, args.wait_pool_keys_min), flush=True)
            if keys >= args.wait_pool_keys_min:
                break
            time.sleep(5)
        result["phases"]["pool_wait"] = {"keys": keys, "target": args.wait_pool_keys_min}
    time.sleep(args.settle)

    print("[4/5] timed %d requests, concurrency %d" % (args.requests, args.concurrency), flush=True)
    waves = []
    total_elapsed = 0.0
    for start in range(0, args.requests, args.concurrency):
        chunk = prompts[start:start + args.concurrency]
        res, elapsed = run_batch(args.base_url, args.model, chunk,
                                 args.concurrency, args.max_tokens, args.timeout)
        total_elapsed += elapsed
        waves.append({
            "start_index": start,
            "requests": len(chunk),
            "elapsed_s": round(elapsed, 3),
            "throughput_tokens_per_s": round(len(chunk) * args.total_tokens / elapsed, 3),
            "results": res,
        })

    errors = sum(1 for w in waves for r in w["results"] if r and "error" in r)
    prompt_tokens = sorted({r["usage"].get("prompt_tokens") for w in waves for r in w["results"] if r and "usage" in r})
    result["phases"]["timed"] = {
        "waves": waves,
        "elapsed_s": round(total_elapsed, 3),
        "throughput_tokens_per_s": round(args.requests * args.total_tokens / total_elapsed, 3),
        "errors": errors,
        "prompt_tokens_seen": prompt_tokens,
    }
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps({
        "elapsed_s": result["phases"]["timed"]["elapsed_s"],
        "throughput_tokens_per_s": result["phases"]["timed"]["throughput_tokens_per_s"],
        "errors": errors,
        "prompt_tokens_seen": prompt_tokens,
        "waves": [w["elapsed_s"] for w in waves],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
