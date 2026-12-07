# 300K decode varies between runs (97–131 tok/s)

Short and mid context decode is stable (179 / 181 / 169 tok/s), but three consecutive 300K
runs produced 97.2, 105.8 and 130.9 tok/s on the same configuration. Either the streamed KV
hit rate moves between runs, or there is scheduling jitter worth chasing.

Plan:
1. run 5× with `kv_stream_misses_total` and `decode_step_seconds_best` sampled before/after
2. if variance stays >20%, correlate with `kv_stream_misses_total` delta per step
3. only then decide whether it is a kernel problem

- expected: unknown; this is the only place a two-digit gain could still hide
- cost: 5 × ~70 s prefill
