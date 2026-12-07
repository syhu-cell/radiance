#!/usr/bin/env python3
"""Long-context prefill/decode probe (52K and 300K). See bench_decode.py for env vars."""
import json
import os
import time
import urllib.request

URL = os.environ.get("RADIANCE_URL", "http://127.0.0.1:8080")
KEY = os.environ.get("RADIANCE_KEY", "")
MODEL = os.environ.get("RADIANCE_MODEL", "qwen4-35b-a3b-iq4r")
FILLER = ("架构 带宽 缓存 并行 矩阵 推理 显存 调度 流水线 吞吐 索引 分块 "
          "预填 解码 注意力 路由 专家 量化 拓扑 稀疏 ")


def call(chars: int, max_tokens: int, label: str) -> None:
    text = (FILLER * (chars // len(FILLER) + 1))[:chars] + "\n\n总结。"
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
    prefill = u["prompt_tokens"] / dt if u["completion_tokens"] <= 1 else None
    note = f"prefill={prefill:8.0f} tok/s" if prefill else f"total={dt:6.1f}s"
    print(f"{label}: prompt={u['prompt_tokens']:7d} gen={u['completion_tokens']:3d} {note}")


if __name__ == "__main__":
    call(80000, 1, "52K")
    call(445000, 1, "300K")
