#!/usr/bin/env python3
"""Decode throughput at a few context depths, read from the engine's own log lines.

Env:
  RADIANCE_URL   e.g. http://127.0.0.1:8080
  RADIANCE_KEY   API key (auth header), optional
  RADIANCE_MODEL model id, default qwen4-35b-a3b-iq4r
"""
import json
import os
import time
import urllib.request

URL = os.environ.get("RADIANCE_URL", "http://127.0.0.1:8080")
KEY = os.environ.get("RADIANCE_KEY", "")
MODEL = os.environ.get("RADIANCE_MODEL", "qwen4-35b-a3b-iq4r")

FILLER = ("架构 带宽 缓存 并行 矩阵 推理 显存 调度 流水线 吞吐 索引 分块 "
          "预填 解码 注意力 路由 专家 量化 拓扑 稀疏 ")


def prompt(chars: int) -> str:
    return (FILLER * (chars // len(FILLER) + 1))[:chars] + "\n\n总结这段文字。"


def call(text: str, max_tokens: int):
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "user", "content": text}],
                       "max_tokens": max_tokens, "temperature": 0.2}).encode()
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = f"Bearer {KEY}"
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body, headers=headers)
    t0 = time.perf_counter()
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    dt = time.perf_counter() - t0
    u = d["usage"]
    return u["prompt_tokens"], u["completion_tokens"], dt


if __name__ == "__main__":
    for target in (4000, 12000, 50000):
        p, c, dt = call(prompt(target // 2), 100)
        print(f"prompt={p:6d}  gen={c:4d}  total={dt:6.2f}s  decode={c / dt:6.1f} tok/s")
