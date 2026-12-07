# Files in this overlay

Overlay onto a clean Radiance 2.6.0 tree. Drop `libr3d/` contents and `CMakeLists.txt` in.

| file | status | why |
|---|---|---|
| `libr3d/r3dh_hc.hip` | new | `hc_enter`, `hc_write` (hand-written), `qsa_score` (hand-written, WMMA v3) |
| `libr3d/r3d_hc_read.hip` | ported from libhalo (2053 lines) | `hc_read` device row for joined-E4M3 weights |
| `libr3d/r3d_mtp_enter.hip` | ported from libhalo (592 lines) | `mtp_enter` (MTP head entry) |
| `libr3d/r3dh_hc_fp8.h`, `r3dh_hc_f16.h`, `r3dh_fp8_lm.h` | ported | headers the two ports need |
| `libr3d/r3d_fp8_layout.cpp` | new | layout hooks for joined-E4M3 planes (`layout_hc_e4m3` etc.) |
| `libr3d/r3d_attn_bs4_decode.hip` | new | rename-include unit: 4-token page decode |
| `libr3d/r3d_attn_bs4_prefill.hip` | new | rename-include unit: 4-token page prefill |
| `libr3d/r3d_rows.cpp` | patched | 9 rows + constraint arrays (hc_*, qsa_score, 5x bs4 attention, mtp_enter) |
| `libr3d/r3dh_common.h` | patched | `r3dh_ldg` helper (address_space(1)) |
| `libr3d/CMakeLists.txt` | patched | new translation units in `R3D_UNITS` / `R3D_DECLARATION` |

Notes:

- `r3dh_hc.hip` also carries a `hp` copy of `r3d_attn_decode_h256.hip`'s `A_BLOCK_SIZE`
  guard (`#ifndef`) so the rename-include units can override it.
- `qsa_score` selects between three kernels at launch: WMMA (`M >= 16`), per-thread
  (`M < 16`), and a scalar row fallback for tiles that straddle two sequences.
  `R3D_QSA_V1=1` / `R3D_QSA_V2=1` force the older forms for A/B.
