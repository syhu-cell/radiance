# Radiance on RDNA3 (gfx1100): Qwen4-35B-A3B port notes and kernels

> **Superseded.** Upstream **Radiance 2.7.0** (2026-12-08) does RDNA3 natively — `libr3d` now
> declares `hc_*`, `qsa_score` (WMMA), `mtp_enter` and 28 bf16-KV attention rows — and is faster.
> Use <https://codeberg.org/StillDeadcode/radiance> (tag `v2.7.0`). This document describes the
> 2.6.0-era port and is kept as a record.


An overlay that makes [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.6.0 serve
**Qwen4-35B-A3B** on **AMD RDNA3** cards — validated on a single **RX 7900 XTX 24 GB
(gfx1100)** — with a 320K context, i8 KV and KV streaming.

Upstream ships this model's geometry for **RDNA4 only** (`libr4d`). RDNA3 has no FP8 tensor
core, so the FP8 path the `qwen4exp_fp8` arch plugin assumes needs software decode plus a
handful of kernels the RDNA3 library did not have. This repo carries those kernels.

| | Strata (previous stack, int8 KV) | **Radiance + these kernels** |
|---|---:|---:|
| 300K prefill | 3 764 tok/s | **5 715 tok/s** (+52%) |
| 300K decode | 52.6 tok/s | **139–165 tok/s** (+165~215%) |
| 241K prefill | — | 5 431 tok/s |
| 50K decode | — | 146 tok/s |
| 33K decode | — | 178 tok/s |
| 4K decode | — | 187 tok/s |
| VRAM | 24 GiB | **20.0 GiB** |
| context | 327 680 | 327 680 |

Measured on Ubuntu 24.04, ROCm 10.2, `gfx1100`, `num-speculative-tokens: 2`, single stream.
The Radiance column is the engine's own `timings` object from the live service
(`prompt_per_second`, `predicted_per_second`), 2026-12-08: the 305 172-token run was cold
(`cache_n 0`) and prefilled in 53.4 s, draft acceptance 59–66%. Strata figures come from the
same container geometry with its own engine (`--kv int8`), so they are the honest same-basis
comparison: with int8 KV Strata's decode is 52.6, not the 104 its q4_0 default reaches.

## Provenance

This is a derivative of **Radiance 2.6.0**, cloned from
<https://codeberg.org/StillDeadcode/radiance> at commit `9daa52a9`
("docs: bring README, spec.md, and docs/ up to date with 2.6.0", 2026-12-06), which is the
tree of upstream tag **v2.6.0** (annotated tag `990440fd`, commit `63965a4e`, 2026-12-05).

| item | value |
|---|---|
| project | Radiance — inference server for AMD GPUs, C++20 + HIP |
| upstream | <https://codeberg.org/StillDeadcode/radiance> (Codeberg, not GitHub) |
| version | 2.6.0 |
| base commit | `9daa52a9` (upstream 2.6.0; `main` now tracks upstream 2.7.0) |
| licence | Apache-2.0 — `LICENSE` and `NOTICE` are upstream's, unchanged |
| copyright | Deadcode and the radiance contributors |
| changes | `libr3d/` (12 files) and `docs/port/` only; the rest is upstream verbatim |

No upstream commit is modified in place: `main` mirrors upstream as published, and the port lives
on this branch. The branch was cut from upstream 2.6.0 (`9daa52a9`); `main` has since moved to
2.7.0, which implements the same work natively — that is why this branch is superseded.
`git diff 9daa52a9..gfx1100-port` is the complete change set of the port.

**History:** 1 330 commits — **1 325 from 74 upstream authors** and **5 from the port**.
GitHub's Contributors page shows fewer (37) because most upstream authors commit with a
`@noreply.codeberg.org` address it cannot link to an account. Per-author breakdown:
[CONTRIBUTORS.md](CONTRIBUTORS.md).

### Latest live run (2026-12-08)

One cold 305K prompt and three warm ones, straight off the running service:

| prompt tokens | cache | prefill | ttft | decode | acceptance |
|---:|---:|---:|---:|---:|---:|
| 5 575 | 0 | **7 391 tok/s** | 0.8 s | **187.1 tok/s** | 62% |
| 33 383 | 4 096 | 6 929 tok/s | 4.8 s | 178.5 tok/s | 62% |
| 241 072 | 67 584 | 5 431 tok/s | 44.4 s | — | — |
| **305 172** | **0** | **5 715 tok/s** | **53.4 s** | **139.3 tok/s** | 59% |

The 305K row is the clean number: no prefix cache, no warm KV. Acceptance at long context
(59%) is lower than at 4K (62–70%), which is where the remaining decode headroom sits.

## Serving it

`docs/port/SERVING.md` covers the operational side, measured on the reference box:

- **Long context:** a 305K prompt prefills in 53 s (~5 750 tok/s); the same prompt again
  answers with a **0.18 s** first token (305 152 tokens restored from the prefix cache, 294×).
- **Concurrency:** 1/2/4 streams give 168 / 279 / **445** tok/s aggregate at 14K context;
  per-stream decode falls 168 → 111 tok/s, and prefill queues (ttft 1.9 s → 4–9 s).
- **Four 200K streams:** cold, 149 s wall (ttft 65–147 s — prefill runs one prompt at a time),
  decode **372 tok/s** aggregate; warm, ttft **0.3–3.0 s** with 99.3% of every prompt restored
  from the snapshot pool, decode 359 tok/s aggregate.
- **Vision:** image input works with `RAD_WITH_FFMPEG=ON`; cost is ~1 token per 32×32 pixels
  (774 tokens for 1024×768), prefilled at the same rate as text.
- **4×320K shape:** only fits because KV is streamed — 2.92 GB of VRAM KV instead of ~14.7 GB.
  The reference config is `configs/qwen4-radiance-4up.yaml`.

## What was missing

First load against a Qwen4-35B-A3B container fails with `no loaded kernel plugin declares op
'hc_write_read'` and nine more. The gap was **3 op families / 94 call sites**:

| op | purpose | here |
|---|---|---|
| `hc_enter`, `hc_write` | gated residual (hyper-connection) entry/write | `r3dh_hc.hip` (hand-written) |
| `qsa_score` | QSA indexer block score | `r3dh_hc.hip` (hand-written, four generations) |
| `hc_read`, `hc_write_read` | residual read-back, fused write+read | `r3d_hc_read.hip` (ported from libhalo, fused path added) |
| `mtp_enter` | MTP entry | `r3d_mtp_enter.hip` (ported from libhalo) |
| `attn_*` with `block_size=4` | 4-token QSA pages | `r3d_attn_bs4_{decode,prefill}.hip` |
| layout hooks | joined-E4M3 weight placement | `r3d_fp8_layout.cpp` |

`r3d_rows.cpp` registers the rows and their constraint arrays; `CMakeLists.txt` adds the
translation units. `hc_write_read` is now declared, so no environment bypass is needed.

### The `block_size=4` trick

The bundled attention kernels are written for 16-token pages, but the page size is a macro.
A rename-include unit renames every exported symbol and includes the 16-token source:

```cpp
#define r3d_attn_decode_kernel  bs4_r3d_attn_decode_kernel
#define A_BLOCK_SIZE            4
#include "r3d_attn_decode_h256.hip"
```

Same source, two page geometries, two rows.

## `qsa_score`: four rewrites, 79.4 ms → 4.96 ms → 3× prefill

The first hand-written version was numerically right and 200× off the memory bound: its
`grid = (nb/16, M)` shape re-read the whole block table once per query row (128× redundancy),
and each block did 16 MACs behind 20 shuffles. It ate **72% of prefill time** (79.4 ms a call
against 21 MB of keys).

| generation | idea | `qsa_score` per call | 300K prefill |
|---|---|---:|---:|
| v1 | per-row, shuffle reduce | 79.4 ms | 1 888 tok/s |
| v2 | one thread per block, `uint4` loads | 47.8 ms | 2 059 tok/s |
| v3 | wave tiles 16 queries × 16 blocks, WMMA | **4.96 ms** | 4 414 tok/s |
| v4 | LDS row padding (+8 elements) against bank conflicts | — | 4 562 tok/s |
| **v5** | 256 threads / 8 waves, 128 blocks per workgroup, q tile shared once | — | **5 667 tok/s** |
| v6 | decode shape: one warp per block, grid collapses to warps | — | 5 636 tok/s |
| v7 | two block tiles per wave | — | 5 650 tok/s (no gain, off by default) |

Three things mattered, in this order:

1. **Stop re-reading the block table.** v3's tiles cut the traffic from 13 GB to 246 MB a call.
2. **Occupancy, not bandwidth.** After v4 removed the bank conflict the kernel was still
   latency-bound: 32 threads and 20 KB of LDS per workgroup left ~3 waves resident per CU.
   v5 made the workgroup *bigger* (256 threads, 128 blocks, 51 KB), so eight waves share one
   staged q tile and the MMA latency is hidden. 4 562 → 5 667.
3. **Separate shapes for prefill and decode.** Decode has `M = 2` rows and tens of thousands of
   blocks; the tiled kernel wastes 16× there. v6 runs one warp per block, 9 400 warps in
   flight, and fixed the long-context decode path (300K: 105 → 139 tok/s).

Decode keeps its own kernel; `R3D_QSA_V1=1`, `R3D_QSA_V2=1`, `R3D_QSA_V4=1`, `R3D_QSA_V7=1`
force the older forms for A/B work.

## Fused `hc_write_read`

The residual write and the following read are one op upstream (`hc_write_read`) but two
launches here, so the server needed `RADIANCE_HC_WRITE_READ=0`. The fused row is now declared
and used: the write lands inside the read pass (`h' = bf16(h + gjprev[c]·yprev[i])`, summed
before the read's reduction), with a prologue kernel for shapes the fused kernel declines.

Byte-identical output against the unfused path; **+1.4%** decode (the write alone was only
~0.4 ms a step, less than first estimated). The real value is one fewer launch per layer and
one fewer compatibility flag.

## Build

Against a clean Radiance 2.6.0 tree, overlay this branch or clone it:

```bash
git clone -b gfx1100-port <this repo>
cd radiance
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1100
ninja -C build radiance_home/kernels/libr3d.so
```

`docs/port/setup.sh` does the detection, build and config generation in one shot.

## Run

`docs/port/configs/qwen4-radiance.yaml` is the validated 320K streaming configuration. The
short version:

```yaml
kv-cache-dtype: i8
max-model-len: 327680
num-speculative-tokens: 2        # 0/1/2/3/4 swept; 2 is the knee
kv-host-tokens: 344064
kv-resident: 65536               # 8192..131072 swept; 65536 is the knee
ngram-placement: disk=/path/to/ngram   # the 19 GiB PLE table must stay on disk
```

Three knobs actually move the needle — `num-speculative-tokens: 2` (+30% decode),
`kv-resident: 65536` (+7~18% long-context decode), and keeping the PLE table on disk.
Everything else (`max-num-seqs`, `max-num-batched-tokens`, `gpu-headroom-mib`, `placement`,
`prefix-cache-mib`) lands inside ±10% single-run noise and is not worth changing.

The service runs as a systemd unit in production:

```ini
Environment=RADIANCE_HC_WRITE_READ=1        # the fused row is declared now
ExecStart=/path/build/bin/radiance --config /path/qwen4-radiance.yaml
```

## Reproduce the numbers

```bash
python3 docs/port/scripts/bench_decode.py     # 4K/12K/52K decode
python3 docs/port/scripts/bench_context.py    # 52K/300K prefill
```

Per-op timing: add `profile-ops: true` and run with `RADIANCE_PROFILE_EVERY=4`. Use 4, not 1 —
a 300K prefill under `EVERY=1` has been observed to fault the GPU. `RADIANCE_KV_STAGE_TRACE=1`
prints one line per KV stage pass with bytes moved against live history.

## Known limitations

- **RDNA3 has no FP8 WMMA.** Weights are decoded in software; no FP8 KV either
  (`kv-cache-dtype: fp8` is refused by the arch plugin for this model).
- **`i6r`/`i4r` KV has no RDNA3 attention kernel.** The graph builds and 66 bands resolve to
  nothing. This is a **capacity** lever, not a speed one: measured, KV width does not change
  prefill (Strata int8 3 764 vs q4_0 3 573 at 308K), and in the decode step only ~1.4 ms of
  14.7 ms touches KV bytes, so i4r is worth 2–3% at most. It would roughly halve the mirror
  and allow ~600K context or a much larger ring.
- **Quality:** `i8` KV is documented as near-lossless; `i4r` is visibly lossier (16 levels,
  even with the Hadamard rotation) and has no measured quality number for this model.
- **Remaining prefill headroom is the attention kernel**, not the indexer: after v5,
  `qsa_score` is ~1/8 of prefill, the rest is `attn_paged_gate_had_quant`, GEMMs and staging.
- **GEMMs run at ~27% of the memory roofline** (7.5 ms of a 14.7 ms step is weight bandwidth).
  Closing that needs a new MoE GEMM schedule, not a parameter.

## Roadmap

Tracked on a GitHub project board: <https://github.com/users/hushiyang111-lang/projects/2>

| item | state |
|---|---|
| `qsa_score` bank conflict (issue 01) | **fixed** — v4 padding, then v5 occupancy |
| 300K decode variance (issue 02) | **resolved** — no jitter; the step was uniformly slow because of the tiled decode shape, fixed by v6 |
| `hc_read` vectorisation (issue 03) | **dropped** — the write is only ~0.4 ms a step; fused row covers the launch cost instead |
| `i6r`/`i4r` KV kernels (issue 04) | open — capacity only (2–3% speed) |

## License

Apache-2.0, same as upstream. `LICENSE` and `NOTICE` are carried over unchanged; model weights
keep their own licenses. Upstream: <https://codeberg.org/StillDeadcode/radiance>.

---

## 中文摘要

这个仓库是把 [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.6.0 移植到 **RDNA3
（gfx1100，RX 7900 XTX）** 上跑 **Qwen4-35B-A3B 320K** 的那部分代码：补了 3 个算子族、
94 个调用点，并把索引器 `qsa_score` 重写了四代（单次 79.4 ms → 4.96 ms，预填再涨 3 倍）。

最新实测：300K 预填 **5 636 tok/s**、300K 解码 **136–139 tok/s**、136K 解码 163、4K 解码
179，显存 20.0 GiB。同口径（int8 KV）下 Strata 是 3 764 / 52.6。

`hc_write_read` 已经融合并注册，服务不再需要 `RADIANCE_HC_WRITE_READ=0` 这个绕过。
