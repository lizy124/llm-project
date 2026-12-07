import concurrent.futures
import json
import sys
import time
import urllib.request

URL = "http://195.121.10.26:8000/v1/chat/completions"
MODEL = "qwen38"
PROMPT = "请详细介绍杭州的历史文化与旅游景点。"


def one(idx):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT + " 这是第%d个请求。" % idx}],
        "max_tokens": 256,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        return (idx, r.status, round(time.time() - t0, 2), len(data))
    except Exception as e:
        return (idx, "ERR", round(time.time() - t0, 2), str(e))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "warmup"
    if mode == "warmup":
        print(one(-1), flush=True)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(one, i) for i in range(20)]
        for f in concurrent.futures.as_completed(futs):
            print(f.result(), flush=True)
    print("LOAD_DONE", flush=True)


if __name__ == "__main__":
    main()
