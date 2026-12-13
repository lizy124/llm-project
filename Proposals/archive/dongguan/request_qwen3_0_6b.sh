#!/bin/bash
# 向本机 Qwen3-0.6B 服务发送一次 chat 请求

export PORT=${PORT:-8000}

curl -sS "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
      "model": "qwen3-0.6b",
      "messages": [
          {"role": "user", "content": "Give me a short introduction to large language models."}
      ],
      "temperature": 0.6,
      "top_p": 0.95,
      "top_k": 20,
      "max_completion_tokens": 1024
  }'

echo
