import json
import time
import urllib.request

BASE = "http://127.0.0.1:18002"
PROMPT_TOKENS = 16388
NAMES = [
    "vllm:external_prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:ascend_store_load_get_keys_total",
    "vllm:ascend_store_load_get_duration_seconds_count",
]


def http(path, body=None, timeout=900):
    if body is None:
        req = urllib.request.Request(BASE + path)
    else:
        req = urllib.request.Request(
            BASE + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode()


def metrics():
    text = http("/metrics", timeout=60)
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in NAMES:
            try:
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return out


ids = [(i % 1000) + 100 for i in range(PROMPT_TOKENS)]
before = metrics()
print("metrics_before:", before, flush=True)

body = {"model": "qwen38-27b-w8a8-pool", "prompt": ids, "max_tokens": 8, "temperature": 0}
t0 = time.time()
raw = http("/v1/completions", body)
elapsed = time.time() - t0
resp = json.loads(raw)
after = metrics()
print(f"request: elapsed={elapsed:.2f}s usage={resp.get('usage')}", flush=True)
print("metrics_after:", after, flush=True)

for name in NAMES:
    print(f"  delta {name} = {after.get(name, 0.0) - before.get(name, 0.0):.0f}", flush=True)
