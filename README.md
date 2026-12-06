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
| 2026-12 | [`2026/12/b300-global-flood`](2026/12/b300-global-flood/) | NVIDIA B300 SXM6 288 GB (`--device cuda`, direct PTX) | Planetary-scale native-FP64 cubed-sphere shallow-water simulation scaling from 0.84 GB (`C512`) to 211+ GB (`C8192`, ~1.2 km global grid) on a single GPU |

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
