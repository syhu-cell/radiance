# Serving it: concurrency, prefix cache, vision

Everything below was measured on the reference box — one RX 7900 XTX 24 GB (gfx1100),
Ubuntu 24.04, ROCm 10.2, Qwen4-35B-A3B IQ4R-V4, i8 KV, `num-speculative-tokens: 2` — over
the HTTP API on 2026-12-08 evening. All throughput numbers are the engine's own `timings`
fields (`prompt_per_second`, `predicted_per_second`, `cache_n`, `ttft_ms`), not client
estimates.

## What the engine reports for this deployment

Straight from `/metrics`:

| gauge | value | meaning |
|---|---:|---|
| `kv_cache_max_tokens` | **1 310 720** | 4 sequences × 327 680 |
| `kv_cache_max_bytes` | 2.92 GB | streamed KV pool |
| `kv_resident_blocks` | 32 768 | ×4 tokens = **131 072 resident** |
| `cache_dtype` / `block_size` | `i8` / `4` | QSA 4-token pages |
| `enable_prefix_caching` | `True` | prefix snapshots on |

The 4×320K shape only fits because KV is streamed: the VRAM pool is 2.92 GB rather than the
~14.7 GB the worst case would need.

## Long context: cold prefill and cache hit

One 305 180-token prompt, sent twice:

| | ttft | wall | decode | cached |
|---|---:|---:|---:|---:|
| first (cold) | **53.02 s** | 53.60 s | **165.0 tok/s** | 0 |
| second (same prompt) | **0.18 s** | 0.75 s | 141.6 tok/s | **305 152** |

A **294×** reduction in time to first token, with 305 152 of 305 180 tokens restored from the
prefix snapshot. This is the number that makes multi-turn and agent work usable at 320K: the
first pass pays 53 s, every later turn on the same prefix pays 0.18 s.

Prefill throughput on the cold pass is ~5 750 tok/s; run-to-run decode at this depth has been
observed between **139 and 165 tok/s** depending on how predictable the generated text is
(draft acceptance 59–70%), so treat a single sample as ±10%.

## Concurrency: 1, 2 and 4 streams

Four independent 14K-token prompts, 200 tokens each, all in flight at once:

| streams | per-stream decode | aggregate | ttft |
|---:|---:|---:|---|
| 1 | 168.0 tok/s | 168 tok/s | 1.94 s |
| 2 | 139.7 tok/s | 279 tok/s | 3.34 / 4.66 s |
| 4 | 111.2 tok/s | **445 tok/s** | 3.33 / 6.62 / 8.90 / 9.17 s |

Decode is weight-bandwidth bound, so extra streams ride the same weight reads: four streams
cost 34% per stream and return **2.6×** the aggregate. Prefill does not parallelise as well —
the four 14K prompts queue behind each other, and ttft goes from 1.9 s to 4–9 s. If first-token
latency at concurrency matters, batch short prompts rather than long ones.

## Four streams at 200K each

The shape that matters for a team: four independent ~200K prompts in flight at once, on the
4 x 327 680 deployment.

### Cold (nothing cached)

| stream | prompt | ttft | decode | acceptance |
|---:|---:|---:|---:|---:|
| 0 | 200 146 | 147.2 s | 101.4 tok/s | 77% |
| 1 | 200 146 | 147.5 s | 108.9 tok/s | 57% |
| 2 | 200 146 | 64.9 s | 71.9 tok/s | 68% |
| 3 | 200 146 | 106.1 s | 90.3 tok/s | 68% |

Wall clock for all four: **149.4 s**. Decode aggregate **372 tok/s** (93 per stream).

The interesting number is the ttft: 65 s for the first, 147 s for the last. **Prefill does not
run in parallel** — the four prompts are worked through one at a time, so four 200K prompts cost
about four single-prompt prefills (4 x ~37 s of work spread over 149 s of wall clock). Aggregate
prefill throughput is unchanged at ~5 400 tok/s; what you lose is latency, not throughput. If
you need four long documents ingested quickly, they will not overlap; if you need throughput,
you already have it.

### Warm (same four prompts again)

| stream | cached | ttft | decode | wall |
|---:|---:|---:|---:|---:|
| 0 | 198 656 | 3.00 s | 138.6 tok/s | 4.6 s |
| 1 | 198 656 | 2.07 s | 86.1 tok/s | 4.2 s |
| 2 | 198 656 | **0.32 s** | 52.0 tok/s | 3.5 s |
| 3 | 198 656 | 0.81 s | 82.5 tok/s | 3.0 s |

All four sessions restored **198 656 of 200 146 tokens (99.3%)** from the snapshot pool — that is
288 bf16 slots doing their job. Wall clock drops from 149 s to 3–5 s, and decode still aggregates
359 tok/s while four snapshots are being pulled in. This is the case the slot count was bought
for, and it holds under concurrency, not just for one session.

## Vision

Image input works through the OpenAI-style content parts; `RAD_WITH_FFMPEG=ON` is required at
build time (the log then says `media decoders libavformat`). Measured cost:

| image | image tokens | prompt total | prefill | result |
|---|---:|---:|---:|---|
| 240×120, "7391" | ≈78 | 105 | 45 ms | `7391` correct |
| 512×512, "4826" | ≈262 | 289 | 69 ms | `4828` — **one digit misread** |
| 1024×768, "90517" | ≈774 | 801 | 118 ms | `90517` correct |

The token cost is close to **one token per 32×32 pixels** (262 tokens for 512², 774 for
1024×768), so a 1024×768 image spends about as much context as 800 characters of text. Vision
tokens prefill at the same rate as text.

The 512×512 miss is worth knowing about: the glyphs were large and clean, so this is a
resolution/tiling effect rather than a legibility limit. If a workload depends on small text,
test at the exact size you will send.

## Vision tower placement

`--vision-tower-placement ram` works and saves about 0.65 GiB of VRAM, but image latency goes
from ~0.5 s to ~1.4 s per image (the tower then reads weights over PCIe). Keep it in VRAM
unless you are short of memory.

## Reference configuration for the 4×320K shape

`configs/qwen4-radiance-4up.yaml` in this directory carries the keys that matter for serving
several long sessions at once:

| key | value | why |
|---|---|---|
| `max-num-seqs` | 4 | four concurrent sequences |
| `max-model-len` | 327 680 | 320K per sequence |
| `kv-host-tokens` | 1 310 720 | 4 × 320K of host mirror (~14.7 GB RAM) |
| `kv-resident` | 131 072 | the largest ring that still fits next to the experts |
| `prefix-cache-mib` | 10 240 | snapshot budget |
| `checkpoint-slots` | 288 | `auto` caps at 1/8 of RAM (~44 slots); explicit wins |
| `checkpoint-dtype` | `bf16` | halves each slot (62.5 → 32.5 MiB) for the same memory |

With 288 bf16 slots, roughly **eight** 320K sessions stay warm. The cost is RAM: the snapshot
pool takes ~9 GB, leaving a few GB of page cache. Drop to 240 slots if the box starts
swapping.
