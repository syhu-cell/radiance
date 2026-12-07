#!/usr/bin/env python3
"""Restart the service with a different kv-resident and time a 300K prefilling run.

Usage:  python3 ring_sweep.py 65536 [more values...]
Env:    RADIANCE_SERVICE (systemd unit, default radiance-qwen4)
        RADIANCE_CONFIG  (yaml path the unit runs)
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

SERVICE = os.environ.get("RADIANCE_SERVICE", "radiance-qwen4")
CONFIG = os.environ.get("RADIANCE_CONFIG", "/path/to/qwen4-radiance.yaml")
URL = os.environ.get("RADIANCE_URL", "http://127.0.0.1:8080")
KEY = os.environ.get("RADIANCE_KEY", "")
MODEL = os.environ.get("RADIANCE_MODEL", "qwen4-35b-a3b-iq4r")


def set_ring(value: int) -> None:
    with open(CONFIG, encoding="utf-8") as fh:
        txt = fh.read()
    txt = re.sub(r"kv-resident:\s*\d+", f"kv-resident: {value}", txt)
    with open(CONFIG, "w", encoding="utf-8") as fh:
        fh.write(txt)


def wait_ready(timeout: float = 600) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(f"{URL}/v1/models")
            if KEY:
                req.add_header("Authorization", f"Bearer {KEY}")
            if b"qwen4" in urllib.request.urlopen(req, timeout=3).read():
                return True
        except Exception:
            pass
        time.sleep(5)
    return False


def measure() -> None:
    body = json.dumps({"model": MODEL, "max_tokens": 1, "temperature": 0.2,
                       "messages": [{"role": "user",
                                     "content": "架构 带宽 缓存 " * 60000 + "\n\n总结。"}]}).encode()
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = f"Bearer {KEY}"
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body, headers=headers)
    t0 = time.perf_counter()
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    dt = time.perf_counter() - t0
    n = d["usage"]["prompt_tokens"]
    print(f"  prompt={n} total={dt:.1f}s prefill={n / dt:.0f} tok/s")


if __name__ == "__main__":
    for v in sys.argv[1:] or ["65536"]:
        set_ring(int(v))
        subprocess.run(["sudo", "systemctl", "restart", SERVICE], check=False)
        if not wait_ready():
            print(f"  ring={v}: service did not come up")
            continue
        print(f"  ring={v}:")
        measure()
