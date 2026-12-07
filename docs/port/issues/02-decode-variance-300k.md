# [resolved] 300K decode looked slow and variable

**Not jitter.** Sampling `/metrics` every 150 ms at 300K gave 19.56–21.73 ms per step — a 2 ms
range, stable. The `decode_step_seconds_best` of 12.36 ms was the process-wide best from an
earlier short-context request, not a 300K step.

The step was uniformly slow because the tiled `qsa_score` wastes 16× at `M = 2`. v6 (one
warp per block) took 300K decode from 105 to **136–139 tok/s**.

Remaining spread (136 vs 139) is run-to-run noise, not a defect.
