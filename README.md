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
  <a href="#b300-december-2026-evaluations-on-runpod"><strong>B300 Dec 2026 (RunPod)</strong></a> ·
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

## B300 December 2026 Evaluations on RunPod

Reproduce the frozen December 2026 `faber-v1.33.0` NVIDIA B300 evaluation suite directly on RunPod with zero manual setup—one slim `106.2 MiB` OCI image (`ghcr.io/faberlang/demos-b300:2026-12-v1.33.0`, ~4 s pull on RunPod, zero CUDA Toolkit / PyTorch), a live results dashboard + `receipt.json` downloads on **Connect → HTTP Service [8080]**, and automatic pod termination 180 seconds after completion.

<p>
  <a href="https://console.runpod.io/deploy?gpu=B300&amp;template=3an2r6kj6m&amp;ref=ky9do3ue&amp;utm_source=ian-zepp&amp;utm_medium=creator&amp;utm_campaign=b300-supply-dec2026&amp;utm_content=faber-demos">
    <img alt="Deploy on RunPod (NVIDIA B300)" src="https://img.shields.io/badge/Deploy%20on%20RunPod-NVIDIA%20B300%20One--Click-673ab7?style=for-the-badge" />
  </a>
  &nbsp;
  <a href="https://console.runpod.io/hub/template/3an2r6kj6m?ref=ky9do3ue&amp;utm_source=ian-zepp&amp;utm_medium=creator&amp;utm_campaign=b300-supply-dec2026&amp;utm_content=faber-demos">
    <img alt="RunPod Hub Template 3an2r6kj6m" src="https://img.shields.io/badge/RunPod%20Template-3an2r6kj6m-0284c7?style=for-the-badge" />
  </a>
  &nbsp;
  <a href="2026/12/container/">
    <img alt="Container Source &amp; Docs" src="https://img.shields.io/badge/Container%20Source-2026%2F12%2Fcontainer-334155?style=for-the-badge" />
  </a>
</p>

- **Direct one-click deploy:** [Launch on RunPod (NVIDIA B300)](https://console.runpod.io/deploy?gpu=B300&template=3an2r6kj6m&ref=ky9do3ue&utm_source=ian-zepp&utm_medium=creator&utm_campaign=b300-supply-dec2026&utm_content=faber-demos)
- **Container definition, runner & template spec:** [`2026/12/container/`](2026/12/container/) (`PRESET=auto` scales automatically to `1× B300` (~4 min, ~$1 total) or `8× B300` full multi-TB suite)

### Included December 2026 Demo Workloads

| Key | Repository Folder | `1× B300` (`PRESET=auto`) | `8× B300` (`PRESET=auto`) |
| --- | --- | --- | --- |
| `stencil` | [`2026/12/b300-8x-nvlink-stencil-v2/`](2026/12/b300-8x-nvlink-stencil-v2/) | 2.15B FP64 cells (`34.35 GB`, `P=1`, `1.65 TB/s`) | `P=1,2,4,8` NVLink ladder (`12.77 TB/s`, `7.97×` scaling) |
| `flood` | [`2026/12/b300-global-flood-v2/`](2026/12/b300-global-flood-v2/) | `C1024 → C8192` (`204.75 GB` single-card FP64, `0 ppb`) | Full `C512 → C8192` ladder (`204.75 GB`, `0 ppb`) |
| `exl3` | [`2026/12/b300-8x-exl3-quantization/`](2026/12/b300-8x-exl3-quantization/) | Single-GPU trellis (`1Mx1`, `17.18B`, `1.98 TB/s` real) | `1× → 8×` up to `3.85T` params (`1.926 TB`, `15.11 TB/s` real) |
| `fusion` | [`2026/12/b300-8x-fusion-containment/`](2026/12/b300-8x-fusion-containment/) | Single-GPU 3D tokamak (`33.6Mx6`, `100%` GPU sat.) | `1× → 8×` up to `52.43B` particles (`1.70 TB` `f32`) |

## Featured Hardware Runs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="2026/12/b300-global-flood/assets/vram-scaling-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="2026/12/b300-global-flood/assets/vram-scaling-light.svg" />
  <img alt="Measured FP64 VRAM scaling of global-flood from 0.84 GB to 211.20 GB on a single NVIDIA B300" src="2026/12/b300-global-flood/assets/vram-scaling-light.svg" width="100%" />
</picture>

| Demo | Target Hardware | Headline Measured Result (`faber 1.33.0`) | Brief &amp; Receipts |
| --- | --- | --- | --- |
| [**2026/12/b300-8x-nvlink-stencil-v2**](2026/12/b300-8x-nvlink-stencil-v2/) | `8× NVIDIA B300 SXM6` (`NV18`) | **`2.691 ms` `loop`** (`12.76 TB/s`, **7.98×**, **101.2% `nvcc`**) / **`2.951 ms` `exec`** (`7.28×`, `92.3%` `nvcc`), `7.34 MB/step` peer halo, `0.0` seam err | [Brief (PDF)](2026/12/b300-8x-nvlink-stencil-v2/b300-8x-nvlink-stencil-v2-deck.pdf) · [`receipts/`](2026/12/b300-8x-nvlink-stencil-v2/receipts/) |
| [**2026/12/b300-global-flood-v2**](2026/12/b300-global-flood-v2/) | `1× NVIDIA B300 SXM6` (`288 GB`) | **`204.75 GB`** FP64 whole-Earth (`C8192`, `403M` cells, **`223.3 Mcells/s`** `exec`, `25 GB` less VRAM than `torch.compile`), `0 ppb` mass err; **2.65×–4.57×** over `torch.compile` on A100 | [Brief (PDF)](2026/12/b300-global-flood-v2/b300-global-flood-v2-deck.pdf) · [`receipts/`](2026/12/b300-global-flood-v2/receipts/) |
| [**2026/12/b300-8x-exl3-quantization**](2026/12/b300-8x-exl3-quantization/) | `8× NVIDIA B300 SXM6` (`2.3 TB`) | **`15.13 TB/s` `loop`** / **`13.24 TB/s` `exec`**, **`3.85T` live params** (`1.925 TB` 4-bit weights), **101.5%–101.6% `nvcc` `loop`**, **97.2% / 96.3%** M5 STREAM, `0` mismatches | [Brief (PDF)](2026/12/b300-8x-exl3-quantization/b300-8x-exl3-quantization-deck.pdf) · [`receipts/`](2026/12/b300-8x-exl3-quantization/receipts/) |
| [**2026/12/b300-8x-fusion-containment**](2026/12/b300-8x-fusion-containment/) | `8× NVIDIA B300 SXM6` (`2.3 TB`) | **`1.70 TB`** (`52.43B` `f32`, **`99.05%`** `nvcc` `gpu_busy` / **`96.4%`** `exec`) &amp; **`1.12 TB`** (`16.78B` `f64`, `95.9%` Boris), `0` mismatches | [Brief (PDF)](2026/12/b300-8x-fusion-containment/b300-8x-fusion-containment-deck.pdf) · [`receipts/`](2026/12/b300-8x-fusion-containment/receipts/) |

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
| `2026-12-07` | [`2026/12/b300-8x-nvlink-stencil-v2`](2026/12/b300-8x-nvlink-stencil-v2/) | `M5` → `RTX 5070` → `2× A100` → `8× B300` | **V2 (`faber 1.33.0`, Paper 01 Rev. 2):** Identical 119-line `.fab` promoted to owned-slab halo exchange — **48.8× faster** at `P=8` (`2.691 ms` `loop` / `2.951 ms` `exec`, **7.98×** `loop` / **7.28×** `exec`, **12.76 TB/s**, **101.2% `nvcc` `loop`**, `7.34 MB/step` peer halo, `0.0` seam err) · [Technical Brief (PDF)](2026/12/b300-8x-nvlink-stencil-v2/b300-8x-nvlink-stencil-v2-deck.pdf) |
| `2026-12-07` | [`2026/12/b300-global-flood-v2`](2026/12/b300-global-flood-v2/) | `M5` → `RTX 5070` → `1× A100` → `1× B300` | **V2 (`faber 1.33.0`, Paper 01 Rev. 2):** Cubed-sphere FP64 flood solver — **1.29×–1.30× faster** and `-6.45 GB` VRAM (`204.75 GB` at `C8192`, `223.3 Mcells/s` `exec` on B300, `750.8 Mcells/s` on A100, `0 ppb` mass err, **2.65×–4.57×** over `torch.compile` on A100, `25 GB` less VRAM than `torch.compile` on B300) · [Technical Brief (PDF)](2026/12/b300-global-flood-v2/b300-global-flood-v2-deck.pdf) |
| `2026-12-07` | [`2026/12/b300-8x-exl3-quantization`](2026/12/b300-8x-exl3-quantization/) | `M1` → `M5` → `RTX 5070` → `8× B300` | **(`faber 1.33.0`, Paper 01 Rev. 2):** Single-source EXL3 4.000 bpw trellis quantization (`K=16,384`) from M1 (`35.7 GB/s`) &amp; M5 Max (`97.2%/96.3%` STREAM) to `8× B300` (**15.13 TB/s** `loop` / **13.24 TB/s** `exec`, **3.85T** live params / `1.925 TB` weights, **101.5%–101.6% `nvcc` `loop`**, `0` mismatches) · [Technical Brief (PDF)](2026/12/b300-8x-exl3-quantization/b300-8x-exl3-quantization-deck.pdf) |
| `2026-12-07` | [`2026/12/b300-8x-fusion-containment`](2026/12/b300-8x-fusion-containment/) | `M1` → `M5` → `RTX 5070` → `8× B300` | **(`faber 1.33.0`, Paper 01 Rev. 2):** Single-source 3D tokamak alpha-particle containment from M1 (`8 GB` Metal) to `8× B300` (**1.70 TB** `f32` / `52.43B` particles, **99.05%** `nvcc` `gpu_busy` / **96.4%** `exec`; **1.12 TB** `f64` / `16.78B` particles, **95.9%** Boris, `0` mismatches) · [Technical Brief (PDF)](2026/12/b300-8x-fusion-containment/b300-8x-fusion-containment-deck.pdf) |
| `2026-12-06` | [`2026/12/b300-global-flood`](2026/12/b300-global-flood/) | `1× NVIDIA B300 SXM6` (`--device cuda`) | **V1 (`faber 1.31.0`, preserved):** Planetary-scale native-FP64 cubed-sphere flood solver scaling `0.84 GB` (`C512`) → **`211.20 GB`** (`C8192`, ~1.13 km, **173.3M cells/s**, `0 ppb` mass error, **23.3¢/run**) · [Technical Brief (PDF)](2026/12/b300-global-flood/b300-global-flood-deck.pdf) |
| `2026-12-06` | [`2026/12/b300-8x-nvlink-stencil`](2026/12/b300-8x-nvlink-stencil/) | `1×–8× NVIDIA B300 SXM6` (`--partitions N`) | **V1 (`faber 1.31.0`, preserved):** 2.15B-cell FP64 2D diffusion PDE across 1, 2, 4, and 8 B300 GPUs (`NV18`) with one flag, **100.2 Gcells/s** on 1×, **14.55 TB** direct NVLink peer transfers across 56 links on 8× (`0.0` seam error) · [Technical Brief (PDF)](2026/12/b300-8x-nvlink-stencil/b300-8x-nvlink-stencil-deck.pdf) |

## Archive Contract

> [!NOTE]
> **Point-in-time accuracy, never silent drift.** Faber 1.x evolves rapidly. Each directory under `YYYY/MM/<slug>/` snapshots its own `.fab` source, pins exact toolchain provenance (`faber` commit + archive SHA-256), and preserves raw metered receipts from the date it ran.

- **Self-contained workloads:** Every demo carries its own `sim/` package so future language or library changes elsewhere never silently break a published walkthrough.
- **Zero external dependencies:** Harness scripts use Python 3 stdlib only and pull prebuilt `faber` binaries directly from [`faberlang/releases`](https://github.com/faberlang/releases).
- **Metered hardware receipts:** Every benchmark table is backed by its raw `faber --stats-file` JSON output alongside the exact command and cloud pricing used to produce it.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
