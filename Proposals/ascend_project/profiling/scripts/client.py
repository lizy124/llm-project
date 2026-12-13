#!/usr/bin/env python3
"""Profiling 负载客户端。

warmup: 发 1 条请求预热。
load:   按 --concurrency 并发发 --requests 条请求，全部结束后打印 LOAD_DONE。
"""

import argparse
import concurrent.futures
import json
import time
import urllib.request


def one(idx, url, model, prompt, max_tokens):
    text = prompt if idx < 0 else f"{prompt} 这是第{idx}个请求。"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        return (idx, r.status, round(time.time() - t0, 2), len(data))
    except Exception as e:
        return (idx, "ERR", round(time.time() - t0, 2), str(e))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="warmup", choices=["warmup", "load"])
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="qwen38")
    parser.add_argument("--prompt", default="请详细介绍杭州的历史文化与旅游景点。")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()

    if args.mode == "warmup":
        print(one(-1, args.url, args.model, args.prompt, args.max_tokens), flush=True)
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [
            ex.submit(one, i, args.url, args.model, args.prompt, args.max_tokens)
            for i in range(args.requests)
        ]
        for f in concurrent.futures.as_completed(futures):
            print(f.result(), flush=True)
    print("LOAD_DONE", flush=True)


if __name__ == "__main__":
    main()
