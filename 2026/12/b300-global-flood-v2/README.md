<div align="center">

<h1>Planetary-Scale FP64 Global Flood on 1× NVIDIA B300 (V2)</h1>

<p><strong>A whole-Earth cubed-sphere shallow-water PDE solver in native IEEE binary64 scaling from 0.81 GB (<code>C512</code>) to 204.75 GB (<code>C8192</code>, ~1.13 km global grid, 403.05M cells) on a single GPU—compiled directly from pure Faber to PTX with zero <code>nvcc</code>, zero PyTorch, exact <code>0 ppb</code> mass conservation, and <code>25 GB</code> lower VRAM than <code>torch.compile</code> at <code>C8192</code>.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.33.0-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-1x-3way.json"><img alt="Peak VRAM" src="https://img.shields.io/badge/C8192%20VRAM-204.75%20GB%20(508%20B%2Fcell)-0f6e6e?style=flat-square" /></a>
  <a href="b300-global-flood-v2-deck.pdf"><img alt="Technical Brief" src="https://img.shields.io/badge/technical%20brief-PDF%20(4%20pages)-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-1x-3way.json"><img alt="Oracle" src="https://img.shields.io/badge/mass%20error-0%20ppb%20EXACT-334155?style=flat-square" /></a>
</p>

<p>
  <a href="b300-global-flood-v2-deck.pdf"><strong>Technical Brief (PDF)</strong></a> ·
  <a href="#v1-vs-v2-on-1x-nvidia-b300"><strong>V1 vs V2</strong></a> ·
  <a href="#three-way-comparison-faber-vs-nvcc--o3-vs-pytorch"><strong>3-Way Comparison</strong></a> ·
  <a href="#cross-hardware-scaling-ladder"><strong>Hardware Ladder</strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!NOTE]
> **Aligned with [Paper 01 Rev. 2](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) (`faber 1.33.0`, commit `c04070f4`, `2026-12-07`):** Supersedes V1 ([`2026/12/b300-global-flood`](../b300-global-flood/), `faber 1.31.0`, preserved unchanged). V2 reduces resident FP64 state by **6.45 GB** (`211.20 → 204.75 GB` at `C8192`, `508 B/cell`) and raises throughput **1.29×–1.30×** across every rung, evaluated alongside full `nvcc -O3` (`368 B/cell`) and `PyTorch 2.12.0+cu132` (`torch.compile` and Eager) baselines.

## V1 vs V2 on 1× NVIDIA B300

Measured on `1× NVIDIA B300 SXM6 PC` (`288 GB` HBM3e, `SM 10.3`, CUDA `13.2`). Raw receipt: [`receipts/2026-12-07-v1.33.0-b300-1x-3way.json`](receipts/2026-12-07-v1.33.0-b300-1x-3way.json).

| Rung | Mean Δx | Cells (`6×(N+4)²`) | V1 (`1.31.0`) `ms/step` | **V2 (`1.33.0`) `loop_gpu` / `exec`** | **Speedup** | V1 VRAM | **V2 VRAM** | Throughput (V2 `exec`) | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C512` | 18.01 km | `1.60M` | `10.27 ms` | **`7.889 ms`** / `8.015 ms` | **`1.30×`** | `0.84 GB` | **`0.81 GB`** | `199.3 Mcells/s` | `0 ppb` |
| `C1024` | 9.00 km | `6.34M` | `38.27 ms` | **`29.533 ms`** / `29.666 ms` | **`1.30×`** | `3.32 GB` | **`3.22 GB`** | `213.7 Mcells/s` | `0 ppb` |
| `C2048` | 4.50 km | `25.26M` | `148.53 ms` | **`114.863 ms`** / `115.026 ms` | **`1.29×`** | `13.24 GB` | **`12.84 GB`** | `219.6 Mcells/s` | `0 ppb` |
| `C4096` | 2.25 km | `100.86M` | `585.70 ms` | **`453.699 ms`** / `453.869 ms` | **`1.29×`** | `52.85 GB` | **`51.24 GB`** | `222.2 Mcells/s` | `0 ppb` |
| `C6144` | 1.50 km | `226.79M` | `1,311.08 ms` | **`1,016.736 ms`** / `1,016.776 ms` | **`1.29×`** | `118.84 GB` | **`115.21 GB`** | `223.1 Mcells/s` | `0 ppb` |
| **`C8192`** | **1.13 km** | **`403.05M`** | `2,325.23 ms` | **`1,804.028 ms`** / `1,804.926 ms` | **`1.29×`** | `211.20 GB` | **`204.75 GB`** | **`223.3 Mcells/s`** | **`0 ppb`** |

## Three-Way Comparison: Faber vs `nvcc -O3` vs PyTorch

Compared against [`reference/global_flood_nvcc.cu`](reference/global_flood_nvcc.cu) (`nvcc -O3`, `368 B/cell`) and [`reference/global_flood_pytorch.py`](reference/global_flood_pytorch.py) (`PyTorch 2.12.0+cu132`, eager and `torch.compile`).

**1× NVIDIA B300 SXM6 (`288 GB`, [`receipts/2026-12-07-v1.33.0-b300-1x-3way.json`](receipts/2026-12-07-v1.33.0-b300-1x-3way.json)):**

| Rung | Cells | **Faber `1.33.0` (`exec` / VRAM)** | `nvcc -O3` (`ms` / VRAM) | PyTorch `compile` (`ms` / VRAM) | PyTorch Eager (`ms` / VRAM) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C512` | `1.60M` | `8.015 ms` (`0.81 GB`) | `5.014 ms` (`0.68 GB`) | `6.662 ms` (`1.16 GB`) | `16.356 ms` (`1.38 GB`) |
| `C1024` | `6.34M` | `29.666 ms` (`3.22 GB`) | `19.653 ms` (`2.42 GB`) | `27.361 ms` (`3.77 GB`) | `52.164 ms` (`5.45 GB`) |
| `C2048` | `25.26M` | `115.026 ms` (`12.84 GB`) | `78.138 ms` (`9.36 GB`) | `108.423 ms` (`14.57 GB`) | `202.812 ms` (`21.73 GB`) |
| `C4096` | `100.86M` | `453.869 ms` (`51.24 GB`) | `311.788 ms` (`37.15 GB`) | `427.165 ms` (`57.66 GB`) | `791.123 ms` (`86.79 GB`) |
| `C6144` | `226.79M` | `1,016.776 ms` (`115.21 GB`) | `700.786 ms` (`83.54 GB`) | `969.865 ms` (`129.37 GB`) | `1,771.086 ms` (`195.04 GB`) |
| **`C8192`** | **`403.05M`** | **`1,804.926 ms`** (**`204.75 GB`**) | `1,245.971 ms` (`148.37 GB`) | `1,704.234 ms` (`229.75 GB`) | **OOM** |

**1× NVIDIA A100-SXM4 (`80 GB`, [`receipts/2026-12-07-v1.33.0-a100-1x-3way.json`](receipts/2026-12-07-v1.33.0-a100-1x-3way.json)) & RTX 5070 (`12 GB`, [`receipts/2026-12-07-v1.33.0-rtx5070-3way.json`](receipts/2026-12-07-v1.33.0-rtx5070-3way.json)):**

| Hardware | Rung | **Faber `1.33.0` (`exec` / VRAM)** | `nvcc -O3` (`ms` / VRAM) | PyTorch `compile` (`ms` / VRAM) | Faber vs `compile` |
| --- | --- | ---: | ---: | ---: | ---: |
| **A100-SXM4** (`80 GB`) | `C512` | **`2.749 ms`** (`0.81 GB`) | `1.759 ms` (`0.68 GB`) | `7.275 ms` (`1.00 GB`) | **`2.65×` faster** |
| **A100-SXM4** (`80 GB`) | `C2048` | **`33.952 ms`** (`12.84 GB`) | `25.105 ms` (`9.36 GB`) | `155.126 ms` (`14.48 GB`) | **`4.57×` faster** |
| **A100-SXM4** (`80 GB`) | **`C4096`** | **`134.344 ms`** (`51.24 GB`, **`750.8 M/s`**) | `100.343 ms` (`37.16 GB`) | `607.000 ms` (`57.57 GB`) | **`4.52×` faster** |
| **RTX 5070** (`12 GB`) | `C1024` | **`63.123 ms`** (`3.22 GB`) | `48.133 ms` (`2.42 GB`) | `107.239 ms` (`3.69 GB`) | **`1.70×` faster** |
| **RTX 5070** (`12 GB`) | **`C1536`** | **`140.006 ms`** (`7.23 GB`, `101.6 M/s`) | `108.147 ms` (`5.31 GB`) | `241.086 ms` (`8.22 GB`) | **`1.72×` faster** |

## Cross-Hardware Scaling Ladder

Same pure-Faber source across CPU and CUDA (`f64` native; Metal has no hardware `f64`).

| Hardware | Backend | Max Verified Rung | Cells | Peak State | Steady `loop_gpu` / `exec` | Throughput (`exec`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Apple M5 Max** (14 CPU threads) | Faber CPU | `C512` | `1.60M` | `0.81 GB` | `765.82 ms` (`exec`) | `2.09 Mcells/s` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | Faber CUDA | `C1536` | `14.23M` | `7.23 GB` | `139.98 ms` / `140.01 ms` | `101.64 Mcells/s` |
| **NVIDIA A100-SXM4** (`80 GB`, `9.7 TF` FP64) | Faber CUDA | `C4096` | `100.86M` | `51.24 GB` | `131.30 ms` / `134.34 ms` | **`750.76 Mcells/s`** |
| **NVIDIA B300 SXM6** (`288 GB` HBM3e) | Faber CUDA | **`C8192`** (~1.13 km) | **`403.05M`** | **`204.75 GB`** | `1,804.03 ms` / `1,804.93 ms` | `223.30 Mcells/s` |

*Architecture insight:* `global-flood` is FP64-compute-bound. A100's native `1:2` FP64 units deliver **`3.36×` higher per-cell speed** than B300's AI-first `sm_103` FP64 units, while B300's `288 GB` HBM3e unlocks **`4×` larger planetary grids** (`C8192`, `204.75 GB`) on a single card. On B300, Faber trails `nvcc -O3` (`69%`) and `torch.compile` (`94%`) while using **25 GB less VRAM** than `torch.compile` and leading `torch.compile` by **2.65×–4.57×** on A100 and **1.70×–1.72×** on RTX 5070 (`C1024–C1536`).

## Reproduce

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-global-flood-v2

# Full B300 ladder (C512 -> C8192, zero external dependencies)
./run.sh --preset full --hourly-rate 9.29

# Smaller GPU (auto-skip rungs above VRAM) or local CPU smoke check
./run.sh --preset full --continue-on-oom
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 5 --steps-hi 10
```

## Directory Contents

- `b300-global-flood-v2-deck.pdf` — 4-page Faber Silicon technical brief PDF
- `sim/` — self-contained pure-Faber cubed-sphere shallow-water package (`faber.toml`, `src/*.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only benchmark harness and pod template
- `reference/` — CUDA C++ (`global_flood_nvcc.cu`), PyTorch GPU (`global_flood_pytorch.py`), and pure-Python CPU (`flood_reference.py`) baselines
- `receipts/` — verified `2026-12-07` `faber-v1.33.0` JSON receipts (`apple-m5-max-cpu`, `rtx5070-3way`, `a100-1x-3way`, `b300-1x-3way`) plus archived `1.32.0` receipts
