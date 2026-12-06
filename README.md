<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demos-hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/demos-hero-light.svg" />
  <img alt="Faber Demos — Reproducible hardware workloads compiled directly from .fab to PTX with metered GPU receipts" src="assets/demos-hero-light.svg" width="100%" />
</picture>

<p><strong>Point-in-time, self-contained, reproducible demonstrations of <a href="https://faberlang.dev">Faber</a> running on real GPU hardware—complete with metered telemetry, physics oracles, and actual dollar costs.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber-c48a3a?style=flat-square" /></a>
  <a href="https://github.com/faberlang/releases"><img alt="Prebuilt Releases" src="https://img.shields.io/badge/toolchain-faber--edge%20(30%20MB)-0284c7?style=flat-square" /></a>
  <a href="#featured-hardware-runs"><img alt="Verified on NVIDIA B300" src="https://img.shields.io/badge/verified-1%C3%97%20%26%208%C3%97%20B300%20(SM%2010.3)-10b981?style=flat-square" /></a>
  <a href="#license"><img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-334155?style=flat-square" /></a>
</p>

<p>
  <a href="#featured-hardware-runs"><strong>Featured Runs</strong></a> ·
  <a href="#30-second-repro"><strong>30-Second Repro</strong></a> ·
  <a href="#archive-index"><strong>Archive Index</strong></a> ·
  <a href="#archive-contract"><strong>Archive Contract</strong></a> ·
  <a href="#license"><strong>License</strong></a>
</p>

</div>

---

<table>
<tr>
<td width="50%" valign="top">
<img src="assets/icon-ptx.svg" width="28" height="28" align="left" alt="" />

**&nbsp; Direct `.fab` → PTX, Zero Toolchain**

<br/>

No `nvcc`, no PyTorch, no cuBLAS, and no Rust build. Each harness downloads one SHA-256 verified ~30 MB `faber` binary in ~3.7 s and lets the NVIDIA driver JIT straight to Blackwell `sm_103` SASS.

</td>
<td width="50%" valign="top">
<img src="assets/icon-vram.svg" width="28" height="28" align="left" alt="" />

**&nbsp; Real High-Memory Scaling**

<br/>

Scale one CLI integer to sweep from 0.84 GB up to **211.20 GB** of native IEEE binary64 (`f64`) on a single NVIDIA B300—crossing every consumer and datacenter VRAM ceiling cleanly.

</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="assets/icon-nvlink.svg" width="28" height="28" align="left" alt="" />

**&nbsp; Single-Flag Multi-GPU NVLink**

<br/>

Span 1, 2, 4, or 8 GPUs in one process via `--device cuda --partitions N` with zero MPI or NCCL boilerplate, metered across all 56 `NV18` peer links.

</td>
<td width="50%" valign="top">
<img src="assets/icon-receipt.svg" width="28" height="28" align="left" alt="" />

**&nbsp; Metered Receipts &amp; Real Costs**

<br/>

Every published number is backed by committed `faber --stats-file` JSON receipts, exact mathematical oracles (`0 ppb` / `0.0` error), and actual cloud billing from pod create through teardown.

</td>
</tr>
</table>

## Featured Hardware Runs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="2026/12/b300-global-flood/assets/vram-scaling-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="2026/12/b300-global-flood/assets/vram-scaling-light.svg" />
  <img alt="Measured FP64 VRAM scaling of global-flood from 0.84 GB to 211.20 GB on a single NVIDIA B300" src="2026/12/b300-global-flood/assets/vram-scaling-light.svg" width="100%" />
</picture>

| Demo | Target Hardware | Headline Measured Result | Brief &amp; Cost (`$9.29` / `$74.32` per hr) |
| --- | --- | --- | --- |
| [**2026/12/b300-global-flood**](2026/12/b300-global-flood/) | `1× NVIDIA B300 SXM6` (`288 GB`) | **211.20 GB** native FP64 whole-Earth (~1.13 km, 403M cells), **173.3M cells/s**, `448 B` H2D, `0 ppb` mass error | [**4-Page Brief (PDF)**](2026/12/b300-global-flood/b300-global-flood-deck.pdf) · **23.3¢** per `C8192` run (**$1.09** sweep) |
| [**2026/12/b300-8x-nvlink-stencil**](2026/12/b300-8x-nvlink-stencil/) | `8× NVIDIA B300 SXM6` (`2.31 TB`, `NV18`) | **100.2 Gcells/s (1.60 TB/s)** on 1×; **14.55 TB** direct NVLink peer copies across 56 links (`13.6 KB` host-staged, `0.0` seam error) on 8× | [**4-Page Brief (PDF)**](2026/12/b300-8x-nvlink-stencil/b300-8x-nvlink-stencil-deck.pdf) · **17.4¢–63.6¢** / run (**$2.55** sweep) |

## 30-Second Repro

Spin up any Ubuntu 24.04 + NVIDIA driver (`>= 570`) pod (zero `nvcc` or Python packages required) and run:

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-global-flood
./run.sh --preset full --hourly-rate 9.29
```

```text
[setup] Verified SHA-256 6c1afabd27711f1d... -> .cache/faber-edge-6c1afabd2771/faber
[run] C512  (Δx=18.01 km,   1.60M cells) ... peak=  0.84 GB | 155.5 Mcells/s | EXACT (0 ppb)
[run] C4096 (Δx= 2.25 km, 100.86M cells) ... peak= 52.85 GB | 172.2 Mcells/s | EXACT (0 ppb)
[run] C8192 (Δx= 1.13 km, 403.05M cells) ... peak=211.20 GB | 173.3 Mcells/s | EXACT (0 ppb)
```

<details>
<summary>Run on a smaller GPU (RTX 4090 / A100 / H100) or test locally on CPU</summary>

**Auto-skip rungs above your GPU's VRAM:**

```bash
cd demos/2026/12/b300-global-flood
./run.sh --preset full --continue-on-oom
```

**Fast local CPU smoke check (`C8`, `C16`):**

```bash
cd demos/2026/12/b300-global-flood
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 5 --steps-hi 10
```

**Preview the VRAM ladder without running anything:**

```bash
cd demos/2026/12/b300-global-flood
./run.sh --preset full --dry-run
```

</details>

## Execution Pipeline

```mermaid
flowchart LR
    A["Self-Contained .fab"] --> B["bench.py (stdlib only)"]
    B --> C["SHA-256 Verified faber-edge (~30 MB)"]
    C --> D["Direct PTX Emission (sm_80+)"]
    D --> E["NVIDIA Driver JIT (SM 10.3 SASS)"]
    E --> F["1x B300 · 211 GB FP64"]
    E --> G["8x B300 · NV18 Peer Links"]
    F --> H["receipt.json + REPORT.md"]
    G --> H
```

## Archive Index

| Date | Demo | Hardware / Backend | Summary |
| --- | --- | --- | --- |
| `2026-12` | [`2026/12/b300-global-flood`](2026/12/b300-global-flood/) | `1× NVIDIA B300 SXM6` (`--device cuda`) | Planetary-scale native-FP64 cubed-sphere flood solver scaling `0.84 GB` (`C512`) → **`211.20 GB`** (`C8192`, ~1.13 km, **173.3M cells/s**, `0 ppb` mass error, **23.3¢/run**) · [Technical Brief (PDF)](2026/12/b300-global-flood/b300-global-flood-deck.pdf) |
| `2026-12` | [`2026/12/b300-8x-nvlink-stencil`](2026/12/b300-8x-nvlink-stencil/) | `1×–8× NVIDIA B300 SXM6` (`--partitions N`) | 2.15B-cell FP64 2D diffusion PDE across 1, 2, 4, and 8 B300 GPUs (`NV18`) with one flag, **100.2 Gcells/s** on 1×, **14.55 TB** direct NVLink peer transfers across 56 links on 8× (`0.0` seam error) · [Technical Brief (PDF)](2026/12/b300-8x-nvlink-stencil/b300-8x-nvlink-stencil-deck.pdf) |

## Archive Contract

> [!NOTE]
> **Point-in-time accuracy, never silent drift.** Faber 1.x evolves rapidly. Each directory under `YYYY/MM/<slug>/` snapshots its own `.fab` source, pins exact toolchain provenance (`faber` commit + archive SHA-256), and preserves raw metered receipts from the date it ran.

- **Self-contained workloads:** Every demo carries its own `sim/` package so future language or library changes elsewhere never silently break a published walkthrough.
- **Zero external dependencies:** Harness scripts use Python 3 stdlib only and pull prebuilt `faber` binaries directly from [`faberlang/releases`](https://github.com/faberlang/releases).
- **Metered hardware receipts:** Every benchmark table is backed by its raw `faber --stats-file` JSON output alongside the exact command and cloud pricing used to produce it.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
