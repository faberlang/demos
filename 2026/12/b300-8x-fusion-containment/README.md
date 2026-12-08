<div align="center">

<h1>3D Tokamak Fusion Containment from Mac Mini M1 to 8× NVIDIA B300</h1>

<p><strong>A single-source pure-Faber 3D relativistic Boris alpha-particle containment simulation scaling unchanged from an 8 GB Apple M1 Mac Mini (Metal) through M5 Max and RTX 5070 to 8× NVIDIA B300 SXM6 at <code>1.70 TB</code> (<code>52.43B</code> particles in <code>f32</code>) and <code>1.12 TB</code> (<code>16.78B</code> particles in <code>f64</code>)—achieving <code>99.05%</code> of multi-GPU <code>nvcc -O3 --use_fast_math</code> aggregate <code>gpu_busy</code> (<code>96.4%</code> end-to-end <code>exec</code>) at <code>1.70 TB</code> with zero MPI/NCCL boilerplate.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.33.0-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-8x-2way.json"><img alt="8x B300 f32" src="https://img.shields.io/badge/8%C3%97%20B300%20f32-1.70%20TB%20%C2%B7%2052.4B%20particles-0f6e6e?style=flat-square" /></a>
  <a href="b300-8x-fusion-containment-deck.pdf"><img alt="Technical Brief" src="https://img.shields.io/badge/technical%20brief-PDF%20(4%20pages)-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-8x-2way.json"><img alt="Oracle" src="https://img.shields.io/badge/seam%20oracle-0%20mismatches%20(f64)-334155?style=flat-square" /></a>
</p>

<p>
  <a href="b300-8x-fusion-containment-deck.pdf"><strong>Technical Brief (PDF)</strong></a> ·
  <a href="#cross-hardware-scaling-ladder-m1-to-8x-b300"><strong>M1 → 8× B300</strong></a> ·
  <a href="#head-to-head-vs-hand-written-multi-gpu-nvcc--o3"><strong>vs Multi-GPU <code>nvcc</code></strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!IMPORTANT]
> **Aligned with [Paper 01 Rev. 2](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) (`faber 1.33.0`, commit `c04070f4`, `2026-12-07`):** Unchanged single-file source ([`sim/src/main.fab`](sim/src/main.fab), 1,182 lines) with a single-line `type Real = f32` / `f64` toggle on line 45, verified across Apple M1, Apple M5 Max, NVIDIA RTX 5070, and `8× NVIDIA B300 SXM6` (`mismatches = 0` on every run). Both aggregate `gpu_busy` and end-to-end `exec` times are reported co-equally.

## Cross-Hardware Scaling Ladder (M1 to 8× B300)

Receipts: [`2026-12-07-v1.33.0-apple-silicon.json`](receipts/2026-12-07-v1.33.0-apple-silicon.json), [`2026-12-07-v1.33.0-rtx5070-2way.json`](receipts/2026-12-07-v1.33.0-rtx5070-2way.json), [`2026-12-07-v1.33.0-b300-8x-2way.json`](receipts/2026-12-07-v1.33.0-b300-8x-2way.json). All runs use `epochs = 2`, `ripple_bps = 150`, `coll_bps = 0`, `mismatches = 0`:

| Hardware | Backend | Prec | Config (`N × banks`, `S`) | Total Particles | Peak VRAM | **End-to-End `exec`** | **Aggregate `gpu_busy`** | GPU Sat. |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `f32` | `16.8M × 4`, `S=256` | `67.1M` | `3.63 GB` | `21.76 s` | `21.63 s` | `99.4%` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `f32` | `16.8M × 4`, `S=256` | `67.1M` | `3.63 GB` | `1.46 s` *(14.9× M1)* | `1.42 s` | `97.3%` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `f32` | `67.1M × 8`, `S=256` | `536.9M` | `23.12 GB` | `11.42 s` | `11.29 s` | `98.9%` |
| **NVIDIA RTX 5070** (`12 GB`) | CUDA (`P=1`) | `f32` | `33.6M × 6`, `S=256` | `201.3M` | `9.41 GB` | `3.05 s` | `2.88 s` | `94.4%` |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA (`P=1`) | `f32` | `134.2M × 16`, `S=256` | `2.15B` | `80.61 GB` | `14.73 s` | `14.08 s` | `95.6%` |
| **2× NVIDIA B300 SXM6** (`550 GiB`) | CUDA (`P=2`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `35.84 s` | `68.96 s` | `96.2%` |
| **4× NVIDIA B300 SXM6** (`1.10 TiB`) | CUDA (`P=4`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `18.65 s` | `68.96 s` | `92.5%` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.77 GB` | `10.43 s` | `68.98 s` | `82.7%` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f32` | `262.1M × 200`, `S=512` | **`52.43B`** | **`1.70 TB`** | **`84.78 s`** | **`656.11 s`** | **`96.7%`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f64` | `262.1M × 64`, `S=32` | **`16.78B`** | **`1.12 TB`** | **`81.67 s`** | **`640.37 s`** | **`98.0%`** |

## Head-to-Head vs Hand-Written Multi-GPU `nvcc -O3`

Compared against the 5-kernel multi-GPU CUDA C++ port [`reference/fusion_scale.cu`](reference/fusion_scale.cu) (~120 lines of manual `cudaSetDevice`, per-GPU streams, global offsets, and pinned async gather to scale past 1 GPU, vs `0` lines changed in Faber). Note: `nvcc exec` excludes zero-clear and summary transfers that are included inside Faber `exec`.

| Hardware & Case (`prec`, `P`, `N × banks`, `S`) | Peak HBM | **Faber `gpu_busy` / `exec`** | `nvcc -O3` `gpu_busy` / `exec` | **Faber vs `nvcc` (`busy` / `exec`)** |
| --- | ---: | ---: | ---: | ---: |
| **RTX 5070** `f32 P=1` `33.6M × 6`, `S=256` | `9.41 GB` | `2.88 s` / `3.05 s` | `2.87 s` / `2.87 s` *(fast-math)* | **`99.5%`** / `94.2%` |
| **RTX 5070** `f64 P=1` `4.19M × 2`, `S=256` | `1.25 GB` | `4.54 s` / `4.57 s` | `4.30 s` / `4.30 s` | `94.7%` / `94.1%` |
| **8× B300** `f32 P=8` `262.1M × 40`, `S=256` | `358.77 GB` | `68.98 s` / `10.43 s` | `68.78 s` / `8.71 s` *(IEEE)* | **`99.7%`** / `83.5%` |
| **8× B300 `f32 P=8` `262.1M × 200`, `S=512`** | **`1.70 TB`** | **`656.11 s`** / **`84.78 s`** | `649.85 s` / `81.70 s` *(fast-math)* | **`99.05%`** / **`96.4%`** |
| **8× B300** `f64 P=8` `33.6M × 8`, `S=256` | `22.86 GB` | `67.92 s` / `8.70 s` | `64.50 s` / `8.10 s` | `95.0%` / `93.1%` |
| **8× B300 `f64 P=8` `262.1M × 64`, `S=32`** | **`1.12 TB`** | **`640.37 s`** / **`81.67 s`** | `561.62 s` / `70.45 s` | `87.7%` *(95.9% Boris)* / `86.3%` |

## Reproduce

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-fusion-containment

# Full 8x B300 f32 ladder up to 1.70 TB / 52.4B particles
./run.sh --preset full --hourly-rate 74.32

# Workstation ladder (Apple M1/M5 Metal or RTX 5070 CUDA)
./run.sh --preset workstation
./run.sh --preset smoke --device cpu --threads 4
```

## Directory Contents

- `b300-8x-fusion-containment-deck.pdf` — 4-page Faber Silicon technical brief PDF
- `sim/` — self-contained pure-Faber tokamak simulation (`faber.toml`, `src/main.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only multi-GPU scaling harness and pod template
- `reference/` — multi-GPU CUDA C++ baseline (`fusion_scale.cu`, `cli_args.hpp`, `cli_args_test.cpp`)
- `receipts/` — verified `2026-12-07` `faber-v1.33.0` JSON receipts (`apple-silicon`, `rtx5070-2way`, `b300-8x-2way`) plus archived `1.32.0` summary
