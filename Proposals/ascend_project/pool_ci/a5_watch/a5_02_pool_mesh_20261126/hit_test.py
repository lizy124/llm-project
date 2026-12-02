import json
import time
import urllib.request

BASE = "http://127.0.0.1:18001"
METRICS = [
    "vllm:external_prefix_cache_hits",
    "vllm:external_prefix_cache_queries",
    "vllm:ascend_store_load_get_keys",
    "vllm:ascend_store_delayed_release_blocks",
]
PROMPT_TOKENS = 16388


def _http(path, body=None, timeout=900):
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
    text = _http("/metrics", timeout=60)
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        for name in METRICS:
            if line.startswith(name + "{") or line.startswith(name + " "):
                try:
                    value = float(line.rsplit(" ", 1)[1])
                except ValueError:
                    continue
                out[name] = out.get(name, 0.0) + value
    return out


def complete(ids):
    body = {
        "model": "qwen38-27b-w8a8-pool",
        "prompt": ids,
        "max_tokens": 8,
        "temperature": 0,
    }
    t0 = time.time()
    raw = _http("/v1/completions", body)
    return json.loads(raw), time.time() - t0


def delta(a, b, name):
    return b.get(name, 0.0) - a.get(name, 0.0)


ids = [(i % 1000) + 100 for i in range(PROMPT_TOKENS)]
print(f"prompt_token_ids={len(ids)}", flush=True)

m0 = metrics()
print("metrics_before:", m0, flush=True)

d1, t1 = complete(ids)
m1 = metrics()
print(f"request1: elapsed={t1:.2f}s usage={d1.get('usage')} text={d1['choices'][0]['text']!r}", flush=True)
print("metrics_after_1:", m1, flush=True)

reset = "not attempted"
try:
    reset = _http("/reset_prefix_cache", body={}, timeout=120)
except Exception as exc:  # noqa: BLE001
    reset = f"ERROR {exc}"
print("reset_prefix_cache:", reset, flush=True)

m2 = metrics()
d2, t2 = complete(ids)
m3 = metrics()
print(f"request2: elapsed={t2:.2f}s usage={d2.get('usage')} text={d2['choices'][0]['text']!r}", flush=True)
print("metrics_after_2:", m3, flush=True)

hits = delta(m2, m3, "vllm:external_prefix_cache_hits")
queries = delta(m2, m3, "vllm:external_prefix_cache_queries")
loads = delta(m2, m3, "vllm:ascend_store_load_get_keys")
ratio = hits / queries if queries else 0.0
print(
    f"COLD->HIT delta: hits={hits:.0f} queries={queries:.0f} "
    f"load_keys={loads:.0f} ratio={ratio:.4f}",
    flush=True,
)
print(f"total_hits_after_first={delta(m0, m1, 'vllm:external_prefix_cache_hits'):.0f}", flush=True)
