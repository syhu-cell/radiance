# hc_read: vectorise the ported kernel

`r3d_hc_read.hip` came over from libhalo with a `sed` rename and was never tuned for gfx11.
Its inner loop is element-at-a-time. Quantify the per-call cost at 40 layers first, then
vectorise 8 bf16 per load.

- measured: not isolated yet (profiles so far folded it into "everything else")
- expected: low single digits of decode time
- prerequisite: one `--profile-ops` run with prefill and decode separated
