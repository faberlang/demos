<div align="center">

<h1>Planetary-Scale FP64 Global Flood on 1× NVIDIA B300 (V2)</h1>

<p><strong>A whole-Earth cubed-sphere shallow-water PDE solver in native IEEE binary64 scaling from 0.81 GB (<code>C512</code>) to 204.75 GB (<code>C8192</code>, ~1.13 km global grid, 403M cells) on a single GPU—compiled directly from pure Faber to PTX with zero <code>nvcc</code>, zero PyTorch, and exact <code>0 ppb</code> mass conservation.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.32.0-c48a3a?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_1x_baselines.json"><img alt="Peak VRAM" src="https://img.shields.io/badge/C8192%20VRAM-204.75%20GB%20FP64-0284c7?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_1x_baselines.json"><img alt="Throughput" src="https://img.shields.io/badge/C8192-223.6M%20cells%2Fs%20(+29%25%20vs%20V1)-10b981?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_1x_baselines.json"><img alt="Oracle" src="https://img.shields.io/badge/mass%20error-0%20ppb%20EXACT-334155?style=flat-square" /></a>
</p>

<p>
  <a href="#v1-vs-v2-on-1x-nvidia-b300"><strong>V1 vs V2</strong></a> ·
  <a href="#cross-hardware-scaling-ladder"><strong>Hardware Ladder</strong></a> ·
  <a href="#faber-vs-pytorch-gpu"><strong>vs PyTorch GPU</strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!NOTE]
> **Supersedes V1 ([`2026/12/b300-global-flood`](../b300-global-flood/)):** V1 (`2026-12-06`, `faber 1.31.0`) is preserved unchanged for point-in-time reproducibility. V2 (`2026-12-07`, `faber 1.32.0` `7397183ca3`) snapshots the updated solver (dispatched `combine` modes, shared HLL celerities, hoisted shift views, reused mirror/corner tables, and 2 fewer resident `f64` planes = **-6.45 GB** VRAM and **1.29×–1.30×** higher throughput across every rung) alongside full M5 Max, RTX 5070, A100, and PyTorch GPU baselines.

## V1 vs V2 on 1× NVIDIA B300

Measured on `1× NVIDIA B300 SXM6 PC` (`288 GB` HBM3e, `SM 10.3`, driver `595.112.07`). Raw receipts: [`receipts/2026-12-07-b300_1x_baselines.json`](receipts/2026-12-07-b300_1x_baselines.json).

| Rung | Mean Δx | Cells (`6×(N+4)²`) | V1 (`1.31.0`) GPU `ms/step` | **V2 (`1.32.0`) GPU `ms/step`** | **Speedup** | V1 VRAM | **V2 VRAM** | Throughput (V2) | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C512` | 18.01 km | `1.60M` | `10.27 ms` | **`7.882 ms`** | **`1.30×`** | `0.84 GB` | **`0.81 GB`** | `202.7 Mcells/s` | `0 ppb` |
| `C1024` | 9.00 km | `6.34M` | `38.27 ms` | **`29.509 ms`** | **`1.30×`** | `3.32 GB` | **`3.22 GB`** | `214.9 Mcells/s` | `0 ppb` |
| `C2048` | 4.50 km | `25.26M` | `148.53 ms` | **`114.744 ms`** | **`1.29×`** | `13.24 GB` | **`12.84 GB`** | `220.2 Mcells/s` | `0 ppb` |
| `C4096` | 2.25 km | `100.86M` | `585.70 ms` | **`453.210 ms`** | **`1.29×`** | `52.85 GB` | **`51.24 GB`** | `222.6 Mcells/s` | `0 ppb` |
| `C6144` | 1.50 km | `226.79M` | `1,311.08 ms` | **`1,015.712 ms`** | **`1.29×`** | `118.84 GB` | **`115.21 GB`** | `223.3 Mcells/s` | `0 ppb` |
| **`C8192`** | **1.13 km** | **`403.05M`** | `2,325.23 ms` | **`1,802.201 ms`** | **`1.29×`** | `211.20 GB` | **`204.75 GB`** | **`223.6 Mcells/s`** | **`0 ppb`** |

## Cross-Hardware Scaling Ladder

Same pure-Faber source across CPU and CUDA (`f64` native; Metal has no hardware `f64`). Receipts in [`receipts/`](receipts/):

| Hardware | Backend | Max Verified Rung | Cells | Peak State | Steady `ms/step` | Throughput | vs Pure Python |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Pure Python CPU** ([`flood_reference.py`](reference/flood_reference.py)) | Python 1-thread | `C8` | `864` | `<0.01 GB` | `38.45 ms` | `0.0225 Mcells/s` | `1×` |
| **Apple M5 Max** (14 CPU threads) | Faber CPU | `C256` | `0.41M` | `0.21 GB` | `151.61 ms` | `2.68 Mcells/s` | `119×` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | Faber CUDA | `C1536` | `14.23M` | `7.23 GB` | `139.61 ms` | `101.93 Mcells/s` | `4,530×` |
| **NVIDIA A100-SXM4** (`80 GB`, `9.7 TF` FP64) | Faber CUDA | `C4096` | `100.86M` | `51.24 GB` | `130.21 ms` | **`774.58 Mcells/s`** | **`34,400×`** |
| **NVIDIA B300 SXM6** (`288 GB` HBM3e) | Faber CUDA | **`C8192`** (~1.13 km) | **`403.05M`** | **`204.75 GB`** | `1,802.20 ms` | `223.64 Mcells/s` | `9,940×` |

*Architecture insight:* `global-flood` is FP64-compute-bound. A100's native `1:2` FP64 units (`9.7 TFLOPS`) deliver **`3.46×` higher per-cell speed** than B300's AI-first `sm_103` FP64 units, while B300's `288 GB` HBM3e unlocks **`4×` larger planetary grids** (`C8192`, `204.75 GB`) on a single card.

## Faber vs PyTorch GPU

Compared against [`reference/global_flood_pytorch.py`](reference/global_flood_pytorch.py) (vectorized PyTorch `float64` eager & `torch.compile`; uses simplified single-donor ghost gathers and fixed `dt = 60 s` rather than 4-donor bilinear ghost interpolation and dynamic CFL reduction, doing slightly less work per step than Faber).

**On `NVIDIA RTX 5070` (`12 GB`, PyTorch `2.10.0+cu128`, [`receipts/2026-12-07-rtx5070_baselines.json`](receipts/2026-12-07-rtx5070_baselines.json)):**

| Rung | Cells | Faber `1.32.0` (`ms` / `VRAM`) | PyTorch `compile` (`ms` / `VRAM`) | PyTorch Eager (`ms` / `VRAM`) | Faber vs `compile` | Faber vs Eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C64` | `0.03M` | **`0.516 ms`** (`0.02 GB`) | `1.102 ms` (`0.07 GB`) | `20.959 ms` (`0.07 GB`) | **`2.14×`** | **`40.6×`** |
| `C256` | `0.41M` | **`4.516 ms`** (`0.21 GB`) | `5.723 ms` (`0.27 GB`) | `21.015 ms` (`0.36 GB`) | **`1.27×`** | **`4.65×`** |
| `C512` | `1.60M` | **`16.408 ms`** (`0.81 GB`) | `23.096 ms` (`0.86 GB`) | `72.104 ms` (`1.43 GB`) | **`1.41×`** | **`4.39×`** |
| `C1024` | `6.34M` | **`62.931 ms`** (`3.22 GB`) | `94.603 ms` (`3.42 GB`) | `488.177 ms` (`5.66 GB`) | **`1.50×`** | **`7.76×`** |
| **`C1536`** | `14.23M` | **`139.605 ms`** (`7.23 GB`) | `212.481 ms` (`7.68 GB`) | **OOM** | **`1.52×`** | *Faber fits* |

**On `1× NVIDIA B300 SXM6` (`288 GB`, PyTorch `2.8.0+cu128`, [`receipts/2026-12-07-b300_1x_baselines.json`](receipts/2026-12-07-b300_1x_baselines.json)):**

| Rung | Cells | Faber `1.32.0` (`ms` / `VRAM`) | PyTorch Eager (`ms` / `VRAM`) | PyTorch `compile` | Faber vs Eager |
| --- | ---: | ---: | ---: | --- | ---: |
| `C512` | `1.60M` | **`7.882 ms`** (`0.81 GB`) | `15.466 ms` (`1.43 GB`) | *Triton `sm_103a` err* | **`1.96×`** |
| `C1024` | `6.34M` | **`29.509 ms`** (`3.22 GB`) | `51.990 ms` (`5.66 GB`) | *Triton `sm_103a` err* | **`1.76×`** |
| `C2048` | `25.26M` | **`114.744 ms`** (`12.84 GB`) | `203.116 ms` (`22.56 GB`) | *Triton `sm_103a` err* | **`1.77×`** |
| `C4096` | `100.86M` | **`453.210 ms`** (`51.24 GB`) | `792.584 ms` (`90.12 GB`) | *Triton `sm_103a` err* | **`1.75×`** |
| `C6144` | `226.79M` | **`1,015.712 ms`** (`115.21 GB`) | `1,775.536 ms` (`202.52 GB`) | *Triton `sm_103a` err* | **`1.75×`** |
| **`C8192`** | **`403.05M`** | **`1,802.201 ms`** (`204.75 GB`) | **OOM** (`>288 GB`) | **OOM** | **Only Faber fits** |

## Reproduce

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-global-flood-v2

# Full B300 ladder (C512 -> C8192, zero external dependencies)
./run.sh --preset full --hourly-rate 9.29

# Smaller GPU (auto-skip rungs above VRAM)
./run.sh --preset full --continue-on-oom

# Local CPU smoke check (C8, C16) or dry-run preview
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 5 --steps-hi 10
./run.sh --preset full --dry-run

# Optional PyTorch GPU baseline comparison
python3 reference/global_flood_pytorch.py --rungs 512,1024,2048,4096,6144,8192
```

## Directory Contents

- `sim/` — self-contained pure-Faber cubed-sphere shallow-water package (`faber.toml`, `src/*.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only benchmark harness and pod template
- `reference/` — independent PyTorch GPU (`global_flood_pytorch.py`) and pure-Python CPU (`flood_reference.py`) baselines
- `receipts/` — verified `2026-12-07` JSON runs (`apple_m5_max_cpu`, `rtx5070_baselines`, `a100_1x_faber`, `b300_1x_baselines`)
