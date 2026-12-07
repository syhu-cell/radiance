# [done] qsa_score: remove the LDS bank conflict in the WMMA tile

**Resolved in v4 + v5.** The pitch padding removed the conflict (v3 4 414 → v4 4 562 tok/s),
but the larger win came from occupancy: v5 made the workgroup 256 threads / 8 waves with 128
blocks, sharing one staged q tile → 5 667 tok/s. The kernel is now latency-bound by design,
not bank-bound.

- `q_sh` row pitch was `heads * n` bf16 = 1024 B ≡ 0 (mod 32 banks); padded to +8 elements.
- v5 keeps the padded layout and stages q once per 128 blocks.
