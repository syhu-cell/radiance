# Radiance on RDNA3 (gfx1100): Qwen4-35B-A3B port notes and kernels

An overlay that makes [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.6.0 serve
**Qwen4-35B-A3B** on **AMD RDNA3** cards — validated on a single **RX 7900 XTX 24 GB
(gfx1100)** — with a 320K context, i8 KV and KV streaming.

Upstream ships this model's geometry for **RDNA4 only** (`libr4d`). RDNA3 has no FP8 tensor
core, so the FP8 path the `qwen4exp_fp8` arch plugin assumes needs software decode plus a
handful of kernels the RDNA3 library did not have. This repo carries those kernels.

| | Strata (previous stack) | **Radiance + these kernels** |
|---|---:|---:|
| 300K prefill | 3 573 tok/s | **4 429 tok/s** (+24%) |
| 52K prefill | 3 946 tok/s | **6 494 tok/s** (+65%) |
| 4K decode | 104–136 tok/s | **179 tok/s** (+32~72%) |
| 300K decode | 104 tok/s | 97–106 tok/s (parity) |
| VRAM | 24 GiB | **20.0 GiB** (−17%) |
| context | 327 680 | 327 680 |

Measured on Ubuntu 24.04, kernel 6.8, ROCm 10.2, `gfx1100`; decode figures are engine-reported
tokens/s, single stream, `num-speculative-tokens: 2`.

## What was missing

First load against a Qwen4-35B-A3B container fails with `no loaded kernel plugin declares op
'hc_write_read'` and nine more. The gap was **3 op families / 94 call sites**:

| op | purpose | here |
|---|---|---|
| `hc_enter`, `hc_write` | gated residual (hyper-connection) entry/write | `r3dh_hc.hip` (hand-written) |
| `qsa_score` | QSA indexer block score | `r3dh_hc.hip` (hand-written, WMMA) |
| `hc_read`, `mtp_enter` | residual read-back, MTP entry | `r3d_hc_read.hip`, `r3d_mtp_enter.hip` (ported from libhalo) |
| `attn_*` with `block_size=4` | 4-token QSA pages | `r3d_attn_bs4_{decode,prefill}.hip` |
| layout hooks | joined-E4M3 weight placement | `r3d_fp8_layout.cpp` |

`r3d_rows.cpp` registers the rows and their constraint arrays; `CMakeLists.txt` adds the
translation units.

### The `block_size=4` trick

The bundled attention kernels are written for 16-token pages, but the page size is a macro.
A rename-include unit renames every exported symbol and includes the 16-token source:

```cpp
#define r3d_attn_decode_kernel  bs4_r3d_attn_decode_kernel
#define A_BLOCK_SIZE            4
#include "r3d_attn_decode_h256.hip"
```

Same source, two page geometries, two rows.

### `qsa_score`: a 16× WMMA rewrite

The first hand-written version was numerically right and 200× off the memory bound: its
`grid = (nb/16, M)` shape re-read the whole block table once per query row (128× redundancy),
and each block did 16 MACs behind 20 shuffles. It ate **72% of prefill time** (79.4 ms a call
against 21 MB of keys). The checked-in version tiles **16 queries × 16 blocks** per wave, stages
q and k in LDS once, and issues `wmma_f32_16x16x16_bf16` per 16-wide k step:

| | v1 (per-row) | v2 (per-thread) | **v3 (WMMA)** |
|---|---:|---:|---:|
| `qsa_score` per call | 79.4 ms | 47.8 ms | **4.96 ms** |
| 300K prefill | 167 s | 150 s | **68–72 s** |
| 300K prefill rate | 1 888 tok/s | 2 059 | **4 365–4 429** |

Decode steps (`M < 16`) fall back to the per-thread form so a 16-row tile never computes rows
nobody reads; a tile whose rows span two sequences falls back to a scalar path.

## Build

Against a clean Radiance 2.6.0 tree, overlay this repo's `libr3d/` and `CMakeLists.txt`:

```bash
cp -r radiance-r3d-gfx1100/libr3d/*        ../radiance/libr3d/
cp    radiance-r3d-gfx1100/libr3d/CMakeLists.txt ../radiance/libr3d/

cd ../radiance
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1100
ninja -C build radiance_home/kernels/libr3d.so
```

`libr3d` does not declare `hc_write_read`; both the server and `rad-kbench` need

```bash
export RADIANCE_HC_WRITE_READ=0
```

## Run

`configs/qwen4-radiance.yaml` is the validated 320K streaming configuration:

```yaml
server: {host: 0.0.0.0, port: 8080, log: info, api-key: <key>}
memory: {gpu-headroom-mib: 512, host-headroom-mib: 2048}
models:
  qwen4-35b-a3b-iq4r:
    model: /path/qwen4-35b-a3b-iq4r-v4.rad
    tp: 1
    kv-cache-dtype: i8
    max-num-seqs: 2
    max-model-len: 327680
    num-speculative-tokens: 2       # 0/1/2/3/4 swept; 2 is the knee
    kv-host-tokens: 344064
    kv-resident: 65536              # 8192..131072 swept; 65536 is the knee
    ngram-placement: disk=/path/to/ngram   # the 19 GiB PLE table must stay on disk
```

Three knobs actually move the needle — `num-speculative-tokens: 2` (+30% decode),
`kv-resident: 65536` (+7~18% long-context decode), and keeping the PLE table on disk.
Everything else (`max-num-seqs`, `max-num-batched-tokens`, `gpu-headroom-mib`, `placement`)
lands inside ±10% single-run noise.

## Reproduce the numbers

```bash
python3 scripts/bench_decode.py    # 4K/12K/52K decode, engine-logged tokens/s
python3 scripts/bench_context.py   # 52K/300K prefill + decode
python3 scripts/ring_sweep.py 65536   # restart with a given kv-resident and time it
```

For per-op timing, add `profile-ops: true` to the model block and set
`RADIANCE_PROFILE_EVERY=4` (use 4, not 1 — a 300K prefill under `EVERY=1` has been observed to
fault the GPU). `RADIANCE_KV_STAGE_TRACE=1` prints one line per stage pass with bytes moved
against live history; `debug-graph: true` prints, per band, why each row was rejected.

## Known limitations

- **RDNA3 has no FP8 WMMA.** Weights are decoded in software; no FP8 KV either
  (`kv-cache-dtype: fp8` is refused by the arch plugin for this model).
- **`i6r`/`i4r` KV has no RDNA3 attention kernel yet** — the graph builds, 66 bands resolve to
  nothing. This is a memory/context lever, not a speed one: prefill does not change with KV
  width (measured: Strata int8 3 764 vs q4_0 3 573 tok/s).
- **`qsa_score` still has an LDS bank conflict** (`q_sh` row pitch 1024 B ≡ 0 mod 32 banks →
  sixteen lanes hit one bank). Worth an estimated 5–8% prefill.
- **300K decode varies** between runs (97–131 tok/s) while short-context decode is stable;
  cause not yet isolated.

## Roadmap

Tracked on a GitHub project board: <https://github.com/users/hushiyang111-lang/projects/2>

## License

Apache-2.0, same as upstream. `LICENSE` and `NOTICE` are carried over unchanged; model weights
keep their own licenses. Upstream: <https://codeberg.org/StillDeadcode/radiance>.

---

## 中文摘要

这个仓库是把 [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.6.0 移植到 **RDNA3
（gfx1100，RX 7900 XTX）** 上跑 **Qwen4-35B-A3B 320K** 的那部分代码：补了 3 个算子族、
94 个调用点，并把 `qsa_score` 从朴素实现重写成 WMMA 分块（单次 79.4 ms → 4.96 ms）。

实测：300K 预填 **4 429 tok/s**、52K 预填 **6 494 tok/s**、4K 解码 **179 tok/s**，显存
20.0 GiB。配置、压测脚本、移植与调优记录都在 `configs/`、`scripts/`、`docs/`。
