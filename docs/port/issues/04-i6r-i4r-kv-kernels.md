# i6r / i4r KV cache kernels for h256 gqa8 block_size=4

RDNA3 has no i6r or i4r attention kernel. The arch plugin accepts the dtype and the graph
builds, but 66 bands resolve to no kernel:

    attn_paged head_dim=256 gqa=8 block_size=4 q_dtype=bf16 kv_dtype=i4r q_len=2048
      [device] -> 66 device band(s) resolved to no kernel

Scope: decode, prefill and the gate variant, 4-bit codes + per-group scales + the Hadamard
rotation (libref/ref_attn.cpp and libavx/avx_attn.cpp are the semantics; there is no device
reference in libgeneric).

Value is **memory, not speed**: prefill does not change with KV width (measured on Strata:
int8 3 764 vs q4_0 3 573 tok/s at 308K). i4r would halve the KV mirror, buying a larger
`kv-resident` ring or more context.

- effort: 3~5 days
- validation: `rad-kbench` numerics against libref, then token-identical greedy output
