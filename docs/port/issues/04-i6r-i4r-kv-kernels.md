# [open] i6r / i4r KV cache kernels for h256 gqa8 block_size=4

RDNA3 has no i6r or i4r attention kernel. The arch plugin accepts the dtype and the graph
builds, but 66 bands resolve to no kernel:

    attn_paged head_dim=256 gqa=8 block_size=4 q_dtype=bf16 kv_dtype=i4r q_len=2048
      [device] -> 66 device band(s) resolved to no kernel

**This is a capacity lever, not a speed lever.** Measured:

- prefill does not change with KV width (Strata int8 3 764 vs q4_0 3 573 tok/s at 308K);
- in a 300K decode step only ~1.4 ms of 14.7 ms touches KV bytes, and the attention read is
  already bounded by the 512-block budget (≈13 MiB/step, independent of context).

So i4r buys roughly 2–3% decode and halves the mirror: ~600K context instead of 320K, or a
much larger `kv-resident` ring. Quality: `i8` is documented as near-lossless, `i4r` is
visibly lossier (16 levels even with the Hadamard rotation) with no measured number for this
model — a needle-in-haystack test at 100K/300K is required before adopting it.

Scope: decode, prefill and the gate variant; 4-bit codes + per-group scales + the Hadamard
rotation. `libref/ref_attn.cpp` and `libavx/avx_attn.cpp` carry the semantics; there is no
device reference in `libgeneric`. Effort 3–5 days.
