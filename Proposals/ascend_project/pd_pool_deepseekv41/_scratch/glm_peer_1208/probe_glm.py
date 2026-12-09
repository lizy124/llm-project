#!/usr/bin/env python3
"""GLM TP8 单进程池化探针：唯一前缀写池 + 同 prompt 读池。

用法：python3 probe_glm.py [repeat]
输出：两次请求耗时、master key/bytes、vllm 侧 external hits/load_keys 增量。
"""
import json
import re
import sys
import time
import uuid
import urllib.request

API = "http://195.121.12.28:8000"
MASTER = "http://127.0.0.1:50052/metrics"


def get(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode()
    except Exception as e:
        return "ERR:" + str(e)


def ask(prompt, max_tokens=8, timeout=1800):
    payload = {"model": "glm", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(API + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read())
        return {"status": 200, "sec": round(time.time() - t0, 2), "usage": j.get("usage") or {}}
    except Exception as e:
        return {"status": "ERR", "sec": round(time.time() - t0, 2), "error": str(e)[:300]}


def master():
    txt = get(MASTER)
    out = {}
    for k in ("master_key_count", "master_allocated_bytes", "master_active_clients"):
        m = re.search(r"^" + k + r"\s+([0-9.]+)", txt, re.M)
        out[k] = float(m.group(1)) if m else None
    return out


def api_metrics():
    txt = get(API + "/metrics")
    out = {}
    for name in ("vllm:external_prefix_cache_queries_total",
                 "vllm:external_prefix_cache_hits_total",
                 "vllm:ascend_store_load_get_keys_total",
                 "vllm:ascend_store_save_put_keys_total",
                 "vllm:prefix_cache_hits_total"):
        vals = re.findall(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)", txt, re.M)
        out[name.split(":")[1]] = round(sum(float(v) for v in vals), 1)
    return out


def main():
    repeat = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    tag = uuid.uuid4().hex[:12]
    body = ("在分布式推理系统中，KV Cache 池化通过把已经计算好的键值缓存保存到远端存储，"
            "让后续具有相同前缀的请求跳过重复的 prefill 计算。")
    prompt = "GLM-UNIQUE-%s " % tag + body * repeat
    print("tag=%s chars=%d" % (tag, len(prompt)), flush=True)

    ask("你好", 4)
    m0, a0 = master(), api_metrics()
    print("before:", m0, a0, flush=True)

    r1 = ask(prompt)
    time.sleep(5)
    m1, a1 = master(), api_metrics()
    print("write:", r1, flush=True)
    print("after_write:", m1, a1, flush=True)

    r2 = ask(prompt)
    time.sleep(5)
    m2, a2 = master(), api_metrics()
    print("read:", r2, flush=True)
    print("after_read:", m2, a2, flush=True)

    print("delta_after_read:", {k: round(a2[k] - a0[k], 1) for k in a0}, flush=True)
    print("keys_delta:", (m2.get("master_key_count") or 0) - (m0.get("master_key_count") or 0), flush=True)


if __name__ == "__main__":
    main()
