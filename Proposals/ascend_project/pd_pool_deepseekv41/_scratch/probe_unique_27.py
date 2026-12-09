#!/usr/bin/env python3
"""27 单机池化：唯一前缀写池 + 跨 rank 读池验证。

用法：python3 probe_unique.py <max_tokens>
输出：两次请求的耗时/usage，master key_count，以及各 rank 的 external hits/load_keys。
"""
import json
import re
import sys
import time
import uuid
import urllib.request

PROXY = "http://195.121.11.27:8200"
RANKS = ["http://195.121.11.27:%d" % p for p in range(7100, 7108)]
MASTER = "http://127.0.0.1:50052/metrics"


def get(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode()
    except Exception:
        return ""


def ask(prompt, max_tokens, timeout=1800):
    payload = {"model": "dsv41", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(PROXY + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read())
        return {"status": 200, "sec": round(time.time() - t0, 2), "usage": j.get("usage") or {}}
    except Exception as e:
        return {"status": "ERR", "sec": round(time.time() - t0, 2), "error": str(e)[:300]}


def master_keys():
    txt = get(MASTER)
    m = re.search(r"^master_key_count\s+([0-9.]+)", txt, re.M)
    a = re.search(r"^master_allocated_bytes\s+([0-9.]+)", txt, re.M)
    return {"keys": float(m.group(1)) if m else None,
            "bytes": float(a.group(1)) if a else None}


def rank_snapshot():
    out = {}
    for i, base in enumerate(RANKS):
        txt = get(base + "/metrics")
        vals = {}
        for name in ("vllm:external_prefix_cache_queries_total",
                     "vllm:external_prefix_cache_hits_total",
                     "vllm:ascend_store_load_get_keys_total",
                     "vllm:ascend_store_save_put_keys_total",
                     "vllm:num_requests_running"):
            m = re.search(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)", txt, re.M)
            if m:
                vals[name.split(":")[1].replace("ascend_store_", "")] = float(m.group(1))
        out["rank%d" % i] = vals
    return out


def main():
    max_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tag = uuid.uuid4().hex[:12]
    body = ("在分布式推理系统中，KV Cache 池化通过把已经计算好的键值缓存保存到远端存储，"
            "让后续具有相同前缀的请求跳过重复的 prefill 计算，从而显著降低首 token 延迟。")
    prompt = "UNIQUE-SESSION-%s " % tag + body * 60
    print("tag=%s prompt_chars=%d" % (tag, len(prompt)), flush=True)

    ask("你好，请用一句话介绍杭州。", 8)
    base = master_keys(); rs0 = rank_snapshot()
    print("before:", base, flush=True)

    r1 = ask(prompt, max_tokens)
    time.sleep(5)
    w = master_keys(); rs1 = rank_snapshot()
    print("write:", r1, flush=True)
    print("after_write:", w, flush=True)

    r2 = ask(prompt, max_tokens)
    time.sleep(5)
    rd = master_keys(); rs2 = rank_snapshot()
    print("read:", r2, flush=True)
    print("after_read:", rd, flush=True)

    for k in sorted(rs0):
        dq = rs2[k].get("external_prefix_cache_queries_total", 0) - rs0[k].get("external_prefix_cache_queries_total", 0)
        dh = rs2[k].get("external_prefix_cache_hits_total", 0) - rs0[k].get("external_prefix_cache_hits_total", 0)
        dl = rs2[k].get("load_get_keys_total", 0) - rs0[k].get("load_get_keys_total", 0)
        ds = rs2[k].get("save_put_keys_total", 0) - rs0[k].get("save_put_keys_total", 0)
        if dq or dh or dl or ds:
            print("%s dq=%.0f dh=%.0f dload=%.0f dsave=%.0f" % (k, dq, dh, dl, ds), flush=True)


if __name__ == "__main__":
    main()
