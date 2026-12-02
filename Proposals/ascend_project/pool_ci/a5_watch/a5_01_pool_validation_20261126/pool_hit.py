import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18001"
LABEL = sys.argv[2] if len(sys.argv) > 2 else BASE
PROMPT_TOKENS = 16388
NAMES = [
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:ascend_store_load_get_keys_total",
    "vllm:ascend_store_load_get_duration_seconds_count",
    "vllm:ascend_store_delayed_release_blocks",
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


def show(tag, m):
    print(f"[{LABEL}] {tag}: " + " ".join(f"{k.split(':')[1]}={m.get(k, 0):.0f}" for k in NAMES), flush=True)


ids = [(i % 1000) + 100 for i in range(PROMPT_TOKENS)]
body = {"model": "qwen38-27b-w8a8-pool", "prompt": ids, "max_tokens": 8, "temperature": 0}

m0 = metrics()
show("before", m0)

t0 = time.time()
resp = json.loads(http("/v1/completions", body))
t1 = time.time() - t0
m1 = metrics()
show("after_req1", m1)
print(f"[{LABEL}] req1 elapsed={t1:.2f}s usage={resp.get('usage')}", flush=True)

try:
    r = http("/reset_prefix_cache", body={}, timeout=60)
    print(f"[{LABEL}] reset_prefix_cache rc={r[:120]!r}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[{LABEL}] reset_prefix_cache ERROR {exc}", flush=True)

m2 = metrics()
t0 = time.time()
resp2 = json.loads(http("/v1/completions", body))
t2 = time.time() - t0
m3 = metrics()
show("after_req2", m3)
print(f"[{LABEL}] req2 elapsed={t2:.2f}s usage={resp2.get('usage')}", flush=True)

for tag, a, b in (("req1", m0, m1), ("req2", m2, m3)):
    print(
        f"[{LABEL}] DELTA {tag}: " + " ".join(f"{k.split(':')[1]}={b.get(k, 0) - a.get(k, 0):.0f}" for k in NAMES),
        flush=True,
    )

