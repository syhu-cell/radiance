# Quickstart: Radiance on RDNA3 (gfx1100) with Qwen4-35B-A3B

This branch builds the RDNA3 kernel library for Qwen4-35B-A3B. It is source code only —
you bring the ROCm stack and the model container. Read the four rows below before you start.

## 0. What you need

| item | requirement | how to check |
|---|---|---|
| GPU | **RDNA3** (`gfx1100`/`gfx1101`/`gfx1102`, e.g. RX 7900 XTX 24 GB) | `rocminfo \| grep gfx` |
| ROCm | 6.x or 7.x with `hipcc` (validated on ROCm 10.2 / HIP 7.17 / clang 24) | `hipcc --version` |
| build tools | `cmake` ≥ 3.20, `ninja` | `cmake --version`, `ninja --version` |
| VRAM | **20 GiB** for the 320K config (23 GiB+ for 131K full-resident KV) | `rocm-smi --showmeminfo vram` |
| RAM | **10 GiB** free (plus page cache) | `free -g` |
| disk | **40 GiB** for the container + **20 GiB** for the PLE spill | `df -h` |
| model | a `.rad` container, e.g. IQ4R-V4 (39.8 GiB) | see step 3 |

`RDNA4` cards are a different kernel library (`libr4d`) — this branch does not affect them.

## 1. Get the code

```bash
git clone -b gfx1100-port https://github.com/<owner>/radiance.git
cd radiance
```

`libr3d/` on this branch carries the port; everything else is upstream 2.6.0.

## 2. Build

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1100
ninja -C build radiance_home/kernels/libr3d.so
```

`-DRAD_GPU_TARGETS` must match your card's architecture; for a mixed rig list them comma
separated (`gfx1100,gfx1101`). A full `ninja -C build` also builds the server binary and
the tests, and takes considerably longer.

## 3. Get a model container

Pre-built IQ4R-V4 (39.8 GiB, includes the 19 GiB PLE table):

- <https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4>

```bash
huggingface-cli download davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4 \
  --local-dir /models/qwen4-35b-a3b-iq4r-v4
```

Any Radiance `qwen4exp` container with the same geometry works. The PLE table lives inside
the container; the 20 GiB spill directory below is a cache, not a second download.

## 4. Configure

```bash
cp docs/port/configs/qwen4-radiance.yaml ./qwen4.yaml
$EDITOR qwen4.yaml
```

Three values must be yours:

```yaml
server: {host: 0.0.0.0, port: 8080, log: info, api-key-env: RADIANCE_API_KEY}
models:
  qwen4-35b-a3b-iq4r:
    model: /models/qwen4-35b-a3b-iq4r-v4/<file>.rad
    ngram-placement: disk=/var/lib/radiance/ngram    # ~20 GiB of free space
```

Everything else in that file is the validated 320K streaming configuration — leave it alone
until you have a baseline.

## 5. Run

```bash
export RADIANCE_API_KEY=<your key>   # optional; omit the api-key-env line to serve open
./build/bin/radiance --config ./qwen4.yaml
```

`hc_write_read` is declared on this branch (the fused row), so no `RADIANCE_HC_WRITE_READ=0`
workaround is needed. Setting it to `0` still works and forces the two-launch path.

First start loads in ~45 s and prints a memory plan, then:

```
I model qwen4-35b-a3b-iq4r: loaded on card(s) 0 in 43.2 s, holding 20.02 GiB a card
I server: listening on http://0.0.0.0:8080
```

Verify:

```bash
curl -s -H "Authorization: Bearer $RADIANCE_API_KEY" \
  http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-iq4r","max_tokens":64,
       "messages":[{"role":"user","content":"2+2 等于几？只回答数字。"}]}'
```

A working build answers `4`. Throughput on one RX 7900 XTX, 320K config:

| context | prefill | decode |
|---:|---:|---:|
| 4K | — | 179 tok/s |
| 27K | 7 040 tok/s | 181 tok/s |
| 136K | 6 430 tok/s | 163 tok/s |
| 301K | 5 636 tok/s | 136–139 tok/s |

## 6. When it does not work

| symptom | cause | fix |
|---|---|---|
| `no kernel plugin declares op 'hc_write_read'` | you are on upstream `main`, where `libr3d` never declared it | clone `gfx1100-port`, or `export RADIANCE_HC_WRITE_READ=0` to fall back to two launches |
| `attn_paged ... -> head_dim == 128; kv_dtype in {fp8_e4m3}; block_size == 16` | the 4-token page rows are not registered | you are on upstream `main`, not `gfx1100-port` |
| `kv_dtype=i4r ... 66 device band(s) resolved to no kernel` | no RDNA3 kernel for i4r/i6r KV | use `kv-cache-dtype: i8` |
| loads, then 300K decode falls to ~90 tok/s with RAM exhausted | PLE table in RAM | `ngram-placement: disk=/...` |
| `out of memory` at load | other process on the card, or headroom too small | `gpu-headroom-mib: 512`, free VRAM, check `rocm-smi` |
| a band is refused | unknown | add `debug-graph: true` to the model block; it prints why each row was rejected |
| numbers look wrong | candidate kernel | `R3D_QSA_V1=1` or `R3D_QSA_V2=1` force the older `qsa_score` kernels for A/B |

## 7. Measuring

```bash
python3 docs/port/scripts/bench_decode.py     # 4K/12K/52K decode
python3 docs/port/scripts/bench_context.py    # 52K/300K prefill
```

Per-op timing: add `profile-ops: true` to the model block and run with
`RADIANCE_PROFILE_EVERY=4`. Use 4, not 1 — a 300K prefill under `EVERY=1` has been observed
to fault the GPU. `RADIANCE_KV_STAGE_TRACE=1` prints one line per KV stage pass.

## 8. Next

`docs/port/PATCHES.md` lists every touched file and why. `docs/port/PORTING-AND-TUNING.md`
is the full porting and tuning log, including the three hypotheses that were falsified before
the real bottleneck (`qsa_score`) was found. Open issues are in `docs/port/issues/`.
