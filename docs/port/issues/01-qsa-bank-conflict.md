# qsa_score: remove the LDS bank conflict in the WMMA tile

`qsh` rows are staged at pitch `heads * n` bf16 = 1024 B for this geometry, which is
`256 words ≡ 0 (mod 32 banks)`. Sixteen lanes therefore read sixteen different rows that
all land in the same bank, so the fragment load serialises.

Fix: pad the row pitch by 4 elements (1032 B = 258 words ≡ 2 mod 32 → conflict free) and
load each 16-wide fragment as four `uint2` reads (1032 is 8-byte aligned).

- measured now: 4.96 ms a call at 300K, ~11% of prefill
- target: 1~2 ms a call, prefill 68 s → ~60 s (4 900~5 200 tok/s)
- validation: temperature=0 output must stay token-identical to the current kernel
