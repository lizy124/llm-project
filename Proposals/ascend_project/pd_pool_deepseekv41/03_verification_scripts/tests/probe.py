#!/usr/bin/env python3
"""DSV4.1-Flash 1P1D 冷 rank 池命中探针（仅标准库）。

目标：区分“本地 prefix cache 变快”与“AscendStore 池命中”。
流程：
  1) warmup：小请求触发首次编译（不计入结果）。
  2) cold_first：probe prompt 第一次请求，记录端到端时延与 TTFT。
  3) warm_second：同一 prompt 立即第二次，记录时延（本地缓存生效）。
  4) 抓取 P/D/master 指标快照（before）。
  5) filler：不同内容长 prompt（max_tokens=256）异步占住热 rank。
  6) 0.8 s 后发同一 probe prompt（max_tokens=8），期望落到冷 rank；filler 结束后回收其结果。
  7) 再抓指标快照（after），输出前后差值与 JSON。

判读：只有 pool_probe 阶段 P 侧 external_prefix_cache_queries/hits、
ascend_store_load_get_keys_total 增长，且 master key_count > 0，才说明池读成立。
端到端时延仅作参考，不能单独作为池命中依据。

局限：
- proxy 粘滞使 probe 未必落到冷 rank；本脚本输出逐端口差值，需人工确认实际服务端口。
- 本地 prefix cache 开启时，cold_first/warm_second 的差值反映本地缓存，不代表池。
"""

import argparse
import json
import threading
import time
import urllib.request

METRIC_NAMES = [
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total",
    "vllm:ascend_store_load_get_keys_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
]

PROBE_VOCAB = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
    "omicron pi rho sigma tau upsilon phi chi psi omega"
).split()

FILLER_VOCAB = (
    "network memory compute storage kernel driver socket packet buffer thread "
    "process schedule queue latency throughput cluster node service request"
).split()


def build_text(vocab, words, prefix):
    tokens = []
    i = 0
    while len(tokens) < words:
        tokens.append(vocab[i % len(vocab)])
        i += 1
    return prefix + " ".join(tokens)


def chat(base, text, max_tokens, timeout=1800):
    payload = {
        "model": "dsv41",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    ttft = None
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                    ttft = time.time() - t0
    return {
        "latency_s": round(time.time() - t0, 3),
        "ttft_s": None if ttft is None else round(ttft, 3),
        "usage": usage,
    }


def fetch_instance_metrics(host, port, timeout=10):
    url = "http://%s:%d/metrics" % (host, port)
    text = urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8", "replace")
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        for name in METRIC_NAMES:
            if line.startswith(name + "{") or line.startswith(name + " "):
                try:
                    values[name] = values.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return values


def fetch_master_metrics(url, timeout=10):
    try:
        text = urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 - 记录而不是中断
        return {"error": str(exc)}
    kept = []
    for line in text.splitlines():
        if line.startswith("#") or not line:
            continue
        if any(k in line.lower() for k in ("key", "evict", "segment", "lease")):
            kept.append(line)
    return {"lines": kept[:300], "line_count_total": len(kept)}


def snapshot(p_host, d_host, ports, master_url):
    p = {port: fetch_instance_metrics(p_host, port) for port in ports}
    d = {port: fetch_instance_metrics(d_host, port) for port in ports}
    return {"p": p, "d": d, "master": fetch_master_metrics(master_url)}


def delta(before, after):
    out = {}
    for side in ("p", "d"):
        out[side] = {}
        for port, vals in after[side].items():
            prev = before[side].get(port, {})
            diff = {}
            for name, value in vals.items():
                diff[name] = round(value - prev.get(name, 0.0), 3)
            non_zero = {k: v for k, v in diff.items() if v != 0}
            out[side][port] = non_zero
    return out


def main():
    ap = argparse.ArgumentParser(description="DSV4.1 1P1D 冷 rank 池命中探针")
    ap.add_argument("--proxy", default="195.121.10.26:8200")
    ap.add_argument("--p-host", default="195.121.12.28")
    ap.add_argument("--d-host", default="195.121.10.26")
    ap.add_argument("--ports", default="7100-7107")
    ap.add_argument("--master-metrics", default="http://195.121.10.26:30052/metrics")
    ap.add_argument("--probe-words", type=int, default=2200)
    ap.add_argument("--filler-words", type=int, default=2200)
    ap.add_argument("--probe-max-tokens", type=int, default=8)
    ap.add_argument("--filler-max-tokens", type=int, default=256)
    ap.add_argument("--filler-wait", type=float, default=0.8, help="filler 发出后到 probe 的等待秒数")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lo, hi = args.ports.split("-")
    ports = list(range(int(lo), int(hi) + 1))
    base = "http://" + args.proxy
    result = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": vars(args),
        "phases": {},
    }

    probe_text = build_text(PROBE_VOCAB, args.probe_words, "Observation one: ")
    filler_text = build_text(FILLER_VOCAB, args.filler_words, "Filler session two: ")

    print("[1/7] warmup", flush=True)
    result["phases"]["warmup"] = chat(base, "你好", 8)

    print("[2/7] cold_first", flush=True)
    result["phases"]["cold_first"] = chat(base, probe_text, args.probe_max_tokens)

    print("[3/7] warm_second", flush=True)
    result["phases"]["warm_second"] = chat(base, probe_text, args.probe_max_tokens)

    print("[4/7] metrics before filler", flush=True)
    before = snapshot(args.p_host, args.d_host, ports, args.master_metrics)

    print("[5/7] filler on hot rank (async)", flush=True)
    filler_result = {}

    def _filler():
        filler_result.update(chat(base, filler_text, args.filler_max_tokens))

    filler_thread = threading.Thread(target=_filler, daemon=True)
    filler_thread.start()

    print("[6/7] pool probe after %.1fs" % args.filler_wait, flush=True)
    time.sleep(args.filler_wait)
    result["phases"]["pool_probe"] = chat(base, probe_text, args.probe_max_tokens)
    filler_thread.join(timeout=900)
    result["phases"]["filler"] = filler_result

    print("[7/7] metrics after probe", flush=True)
    after = snapshot(args.p_host, args.d_host, ports, args.master_metrics)

    result["metrics"] = {
        "before": before,
        "after": after,
        "delta": delta(before, after),
    }
    served = [
        port for port, diff in result["metrics"]["delta"]["p"].items()
        if diff.get("vllm:prefix_cache_queries_total", 0) > 0
    ]
    result["served_p_ports"] = served
    result["cold_rank_valid"] = any(port != 7100 for port in served)
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps(result["phases"], ensure_ascii=False, indent=2))
    print("delta:", json.dumps(result["metrics"]["delta"], ensure_ascii=False))
    print("written:", args.out)


if __name__ == "__main__":
    main()
