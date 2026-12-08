# Files in this overlay

Overlay onto a clean Radiance 2.6.0 tree (or just use branch `gfx1100-port`).

| file | status | why |
|---|---|---|
| `libr3d/r3dh_hc.hip` | new | `hc_enter`, `hc_write`, and `qsa_score` in four generations (v1 per-row, v2 per-thread, v3–v5 WMMA tiles, v6 warp-per-block for decode, v7 two-tile variant off by default) |
| `libr3d/r3d_hc_read.hip` | ported from libhalo (2053 lines) + fused path | `hc_read` device row, plus the fused `hc_write_read` pass (`h' = bf16(h + gjprev[c]·yprev[i])` landed inside the read) and `hcwr_prologue_kernel` for shapes the fused kernel declines |
| `libr3d/r3d_mtp_enter.hip` | ported from libhalo (592 lines) | `mtp_enter` (MTP head entry) |
| `libr3d/r3dh_hc_fp8.h`, `r3dh_hc_f16.h`, `r3dh_fp8_lm.h` | ported | headers the two ports need |
| `libr3d/r3d_fp8_layout.cpp` | new | layout hooks for joined-E4M3 planes (`layout_hc_e4m3` etc.) |
| `libr3d/r3d_attn_bs4_decode.hip` | new | rename-include unit: 4-token page decode |
| `libr3d/r3d_attn_bs4_prefill.hip` | new | rename-include unit: 4-token page prefill |
| `libr3d/r3d_attn_paged_h128.hip` | patched | third cache form for the h128 decode kernel: the **int8 cache** (`2*head_dim` codes + two f16 scales per slot), read four dwords at a time because a slot row is only 4-byte aligned |
| `libr3d/r3d_rows.cpp` | patched | rows + constraint arrays: `hc_enter`, `hc_write`, `qsa_score`, `hc_read`, `hc_write_read`, `mtp_enter`, five `bs4` attention rows, and `attn_decode_h128_i8` (head_dim 128, q_len <= 16, kv i8) |
| `libr3d/r3dh_moe_gemm_iqr.hip` | patched | `R3D_MOEIQR_WIDE=0/1` forces the wide-K MoE form either way, to measure what the decode launch costs against the four-tile form; unset keeps the original heuristic |
| `libr3d/r3dh_common.h` | patched | `r3dh_ldg` helper (address_space(1)) |
| `libr3d/CMakeLists.txt` | patched | new translation units in `R3D_UNITS` / `R3D_DECLARATION` |

## Notes

- `r3dh_hc.hip` also wraps `r3d_attn_decode_h256.hip`'s `A_BLOCK_SIZE` guard in `#ifndef`
  so the rename-include units can override it.
- `qsa_score` picks its kernel at launch:
  - prefill (`M >= 16`): v5 WMMA, 256 threads / 8 waves, 128 blocks per workgroup, q tile
    staged once and shared; `R3D_QSA_V4=1` forces the 32-thread v4 tile.
  - decode (`M < 16`): v6, one warp per block (9 400 warps in flight at 300K).
  - tiles that straddle two sequences: scalar row fallback.
  - `R3D_QSA_V1=1` / `R3D_QSA_V2=1` force the older naive forms for A/B;
    `R3D_QSA_V7=1` enables the two-tile-per-wave variant (measured identical to v5).
- `hc_write_read` is declared, so `RADIANCE_HC_WRITE_READ=1` (the default) uses the fused row.
  `=0` still forces the separate `hc_write` + `hc_read` pair.
- The fused row is byte-identical to the unfused one; the gain is one launch fewer per layer
  (~1.4% decode), not a change in arithmetic.

## The drafter's int8 cache

`attn_decode_h128_i8` exists so the DFlash2 drafter's windowed attention can use the trunk's int8
cache instead of needing a bf16 second cache. It reuses the fp8 decode kernel's walk, swapping
the E4M3 table for a sign-extend-and-multiply on the int8 code and reading the two f16 scales
from the end of each slot row.

Measured outcome on the reference box: DFlash2 starts and produces coherent output with the
int8 cache, but it is **slower** than MTP (118–128 tok/s at 4K vs 165–183; 68.6 at 150K vs 165),
because depth 7 is fixed in the container and each step verifies 7 drafts — 64 routed rows
against MTP's 16. The kernel is kept because it is a capability the engine did not have, not
because it is the faster path.

Two experiments were reverted and are **not** in this tree: padding the h128 int8 cache row from
260 to 272 bytes for 16-byte loads (no speed change at all), and two register-level MoE tweaks
in `r3dh_iqr_dec.h` (byte-identical but neutral).
