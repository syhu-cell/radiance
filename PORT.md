# Port: RDNA3 (gfx1100)

This branch carries the RDNA3 port of Radiance 2.6.0 for Qwen4-35B-A3B on RX 7900 XTX:
the kernels the RDNA3 library was missing, the 320K streaming config, the benchmark scripts
and the tuning record.

See **[docs/port/README.md](docs/port/README.md)** for what changed, how to build, and the
measured numbers.

Branch layout:

| path | contents |
|---|---|
| `libr3d/` | the 12 touched/new kernel sources (everything else is upstream) |
| `docs/port/QUICKSTART.md` | step-by-step setup, prerequisites, troubleshooting table |
| `docs/port/setup.sh` | one-shot: detect card, build libr3d, generate a config |
| `docs/port/README.md` | overview, results, build and run instructions |
| `docs/port/PATCHES.md` | per-file change list |
| `docs/port/CONTRIBUTORS.md` | upstream authors (1 325 commits) vs the port (5 commits) |
| `docs/port/SERVING.md` | concurrency, prefix cache, vision — measured on the reference box |
| `docs/port/PORTING-AND-TUNING.md` | full porting and tuning log |
| `docs/port/article-zh.md` | write-up (Chinese) |
| `docs/port/configs/` | validated 320K configuration |
| `docs/port/scripts/` | reproducible benchmarks |
| `docs/port/issues/` | roadmap items |
