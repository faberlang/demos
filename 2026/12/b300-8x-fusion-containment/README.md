<div align="center">

<h1>3D Tokamak Fusion Containment from Mac Mini M1 to 8× NVIDIA B300</h1>

<p><strong>A single-source pure-Faber 3D relativistic Boris alpha-particle containment simulation scaling unchanged from an 8 GB Apple M1 Mac Mini (Metal) through M5 Max and RTX 5070 to 8× NVIDIA B300 SXM6 at <code>1.70 TB</code> (<code>52.43B</code> particles in <code>f32</code>, <code>348.7×</code> over M1) and <code>1.12 TB</code> (<code>16.78B</code> particles in <code>f64</code>)—matching hand-written multi-GPU <code>nvcc -O3</code> at <code>91.8%–100.2%</code> with zero MPI/NCCL boilerplate.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.32.0-c48a3a?style=flat-square" /></a>
  <a href="receipts/2026-12-07-cross-hardware-and-nvcc.json"><img alt="8x B300 f32" src="https://img.shields.io/badge/8%C3%97%20B300%20f32-1.70%20TB%20%C2%B7%2052.4B%20particles-10b981?style=flat-square" /></a>
  <a href="receipts/2026-12-07-cross-hardware-and-nvcc.json"><img alt="vs nvcc" src="https://img.shields.io/badge/vs%20nvcc%20-O3-91.8%25%20%E2%80%93%20100.2%25-0284c7?style=flat-square" /></a>
  <a href="receipts/2026-12-07-cross-hardware-and-nvcc.json"><img alt="Oracle" src="https://img.shields.io/badge/seam%20oracle-0%20mismatches%20(f64)-334155?style=flat-square" /></a>
</p>

<p>
  <a href="#cross-hardware-scaling-ladder-m1-to-8x-b300"><strong>M1 → 8× B300</strong></a> ·
  <a href="#head-to-head-vs-hand-written-multi-gpu-nvcc--o3"><strong>vs Multi-GPU <code>nvcc</code></strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!IMPORTANT]
> **Point-in-time verified run (`2026-12-07`):** Unchanged single-file source ([`sim/src/main.fab`](sim/src/main.fab)) with a single-line `type Real = f32` / `f64` toggle on line 45, verified across Apple M1, Apple M5 Max, NVIDIA RTX 5070, and `8× NVIDIA B300 SXM6` (`faber 1.32.0`, `mismatches = 0` on every run). Summary receipt: [`receipts/2026-12-07-cross-hardware-and-nvcc.json`](receipts/2026-12-07-cross-hardware-and-nvcc.json).

## Cross-Hardware Scaling Ladder (M1 to 8× B300)

All runs execute unchanged [`sim/src/main.fab`](sim/src/main.fab) with `epochs = 2`, `ripple_bps = 150`, `coll_bps = 0`, and `mismatches = 0`:

| Hardware | Backend | Prec | Config (`N × banks`, `S`) | Total Particles | Peak VRAM | Exec (`execution_ns`) | GPU Busy | Est. `Gsteps/s` (`exec`) | vs M1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `f32` | `16.8M × 4`, `S=256` | `67.1M` | `3.63 GB` | `21.99 s` | `21.78 s` | `1.33` | `1.0×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `f32` | `33.6M × 8`, `S=256` | `268.4M` | `11.56 GB` | `6.09 s` | `5.87 s` | `19.14` | `14.4×` |
| **Apple M5 Max** (`40`-core, `128 GB`) | Metal | `f32` | `67.1M × 8`, `S=256` | `536.9M` | `23.12 GB` | `9.86 s` | `9.48 s` | `23.66` | `17.8×` |
| **NVIDIA RTX 5070** (`12 GB`) | CUDA (`P=1`) | `f32` | `33.6M × 6`, `S=256` | `201.3M` | `9.42 GB` | `3.05 s` | `2.88 s` | `28.66` | `21.5×` |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA (`P=1`) | `f32` | `134.2M × 16`, `S=256` | `2.15B` | `80.61 GB` | `15.27 s` | `14.21 s` | `61.10` | `45.9×` |
| **2× NVIDIA B300 SXM6** (`550 GiB`) | CUDA (`P=2`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `37.58 s` | `72.46 s` *(96.4% sat)* | `121.25` | `91.2×` |
| **4× NVIDIA B300 SXM6** (`1.10 TiB`) | CUDA (`P=4`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `19.53 s` | `72.49 s` *(92.8% sat)* | `233.37` | `175.5×` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.77 GB` | `10.86 s` | `72.52 s` *(83.5% sat)* | `419.64` | `315.5×` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f32` | `262.1M × 200`, `S=512` | **`52.43B`** | **`1.70 TB`** | **`91.60 s`** | **`710.26 s`** *(96.9% sat)* | **`463.76`** | **`348.7×`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f64` | `262.1M × 64`, `S=32` | **`16.78B`** | **`1.12 TB`** | **`82.03 s`** | **`642.48 s`** *(97.9% sat)* | **`12.75`** | — |

## Head-to-Head vs Hand-Written Multi-GPU `nvcc -O3`

Compared against the 5-kernel multi-GPU CUDA C++ port [`reference/fusion_scale.cu`](reference/fusion_scale.cu) (which requires ~120 lines of manual `cudaSetDevice`, per-GPU streams, global offsets, and pinned async gather to scale past 1 GPU, vs `0` lines changed in Faber):

- **RTX 5070 (`nvcc 13.4 -O3 -arch=sm_120`):** **`100.16%`** (`f32`, `2,881 ms` vs `2,886 ms`) and **`94.0%`** (`f64`, `95.1%` on the Boris pusher).
- **`8× NVIDIA B300 SXM6` (`nvcc 12.8 -O3 -arch=compute_100`):**

| Case (`prec`, `P`, `N × banks`, `S`) | Peak HBM | **Faber `gpu_busy`** | `nvcc` `gpu_busy` | **Faber vs `nvcc`** | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `f32 P=2` `262.1M × 40`, `S=256` | `358.8 GB` | `72.46 s` | `68.94 s` | **`95.1%`** | `96.4%` GPU saturation |
| `f32 P=4` `262.1M × 40`, `S=256` | `358.8 GB` | `72.49 s` | `68.95 s` | **`95.1%`** | `2.00×` GPU / `1.92×` exec vs `P=2` |
| `f32 P=8` `262.1M × 40`, `S=256` | `358.8 GB` | `72.52 s` | `68.87 s` | **`95.0%`** | Bit-exact bank-0 census across `P=2,4,8` |
| **`f32 P=8` `262.1M × 200`, `S=512`** | **`1.70 TB`** | **`710.26 s`** | **`652.31 s`** | **`91.8%`** | Faber faster on `init` (`111.6%`) & `reduce` (`109.8%`) |
| `f64 P=2/4/8` `33.6M × 8`, `S=256` | `22.86 GB` | `68.02–68.17 s` | `64.37–64.54 s` | **`94.6%–94.7%`** | `3.93×` (`98.3%` linear) from `P=2 → 8` |
| **`f64 P=8` `262.1M × 64`, `S=32`** | **`1.12 TB`** | **`642.48 s`** | **`560.31 s`** | **`87.2%`** *(**`95.6%`** Boris)* | `3.60 × 10⁻¹⁵` bank-0 energy drift |

## Reproduce

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-fusion-containment

# Full 8x B300 f32 ladder up to 1.70 TB / 52.4B particles
./run.sh --preset full --hourly-rate 74.32

# Workstation ladder (Apple M1/M5 Metal or RTX 5070 CUDA)
./run.sh --preset workstation

# Fast smoke or dry-run preview
./run.sh --preset smoke --device cpu --threads 4
./run.sh --preset full --dry-run

# Optional multi-GPU CUDA C++ baseline
nvcc -O3 -arch=sm_100a reference/fusion_scale.cu -o /tmp/fusion_scale
```

## Directory Contents

- `sim/` — self-contained pure-Faber tokamak simulation (`faber.toml`, `src/main.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only multi-GPU scaling harness and pod template
- `reference/` — multi-GPU CUDA C++ baseline (`fusion_scale.cu`, `cli_args.hpp`, `cli_args_test.cpp`)
- `receipts/` — verified `2026-12-07` cross-hardware and `nvcc` summary receipt (`2026-12-07-cross-hardware-and-nvcc.json`)
