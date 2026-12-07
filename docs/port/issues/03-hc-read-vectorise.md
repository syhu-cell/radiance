# [dropped] hc_read: vectorise the ported kernel

Measured properly: `hc_write` is only **~0.4 ms per step** (40 layers), and `hc_read` about
1.9 ms including its synchronisation. Blind micro-optimisation of the elementwise loop was
worth 0.2–0.4 ms — below noise.

Superseded by the fused `hc_write_read` row, which removes one launch per layer for +1.4%.

If this is ever revisited, measure with a cached-prefix run so only decode is in the profile.
