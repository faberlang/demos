# Faber Demos

Point-in-time, self-contained, reproducible demonstrations of [Faber](https://faberlang.dev) running on real hardware.

## Archive Contract

Faber 1.x evolves rapidly. Rather than silently breaking older walkthroughs, every demo in this repository lives under a date-stamped directory (`YYYY/MM/<slug>/`) and records:

- **Self-contained source:** the exact `.fab` program evaluated by the demo, so it does not drift when external suites evolve.
- **Pinned toolchain provenance:** the exact prebuilt `faber` release/commit and SHA-256 checksum from [`faberlang/releases`](https://github.com/faberlang/releases).
- **Reproducible runner:** a zero-dependency script (`run.sh` / `bench.py`) that downloads the pinned `faber` binary, runs the workload, checks its correctness oracles, and emits metered runtime and cost receipts.
- **Point-in-time honesty:** results reflect the recorded date, hardware, driver, and compiler commit—not a permanent compatibility guarantee.

## Index

| Date | Demo | Hardware / Backend | Summary |
| --- | --- | --- | --- |
| 2026-12 | [`2026/12/b300-global-flood`](2026/12/b300-global-flood/) | 1× NVIDIA B300 SXM6 288 GB (`--device cuda`, direct PTX) | Planetary-scale native-FP64 cubed-sphere flood solver scaling from 0.84 GB (`C512`) to **211.20 GB** (`C8192`, ~1.13 km global grid, 403M cells, **173.3M cells/s**, `0 ppb` mass error, **23¢/run**) |
| 2026-12 | [`2026/12/b300-8x-nvlink-stencil`](2026/12/b300-8x-nvlink-stencil/) | 1×–8× NVIDIA B300 SXM6 NVLink (`--device cuda --partitions N`) | 2.15B-cell native-FP64 2D diffusion PDE across 1, 2, 4, and 8 B300 GPUs (`NV18`) with one CLI flag, zero MPI/NCCL, **100.2 Gcells/s** on 1×, **14.55 TB** direct NVLink peer transfers on 8× (`0.0` seam error), plus metered `own-write-gather` bottleneck analysis |

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
