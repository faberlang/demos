<div align="center">

<h1>Multi-GPU NVLink Stencil on 8× NVIDIA B300 (V2)</h1>

<p><strong>The exact same 119-line pure-Faber FP64 2D diffusion PDE scaling <code>1.00× → 2.00× → 3.99× → 7.98×</code> isolated kernel (<code>7.28×</code> end-to-end <code>exec</code>, <code>12.76 TB/s</code>, <code>797.8 Gcells/s</code>) across 8 NVIDIA B300 GPUs via one CLI flag (<code>--partitions 1|2|4|8</code>)—with zero MPI, zero NCCL, and exact <code>0.0</code> seam verification.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.33.0-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-8x-3way.json"><img alt="8x B300" src="https://img.shields.io/badge/8%C3%97%20B300-2.691%20ms%20loop%20%C2%B7%202.951%20ms%20exec-0f6e6e?style=flat-square" /></a>
  <a href="b300-8x-nvlink-stencil-v2-deck.pdf"><img alt="Technical Brief" src="https://img.shields.io/badge/technical%20brief-PDF%20(4%20pages)-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-8x-3way.json"><img alt="Oracle" src="https://img.shields.io/badge/seam%20oracle-0.0%20EXACT%20(21%20seams)-334155?style=flat-square" /></a>
</p>

<p>
  <a href="b300-8x-nvlink-stencil-v2-deck.pdf"><strong>Technical Brief (PDF)</strong></a> ·
  <a href="#v1-vs-v2-the-488x-owned-slab-halo-jump"><strong>V1 vs V2 (48.8×)</strong></a> ·
  <a href="#8x-nvidia-b300-three-way-comparison"><strong>8× B300 3-Way</strong></a> ·
  <a href="#cross-hardware-scaling-ladder"><strong>Hardware Ladder</strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!NOTE]
> **Aligned with [Paper 01 Rev. 2](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) (`faber 1.33.0`, commit `c04070f4`, `2026-12-07`):** Supersedes V1 ([`2026/12/b300-8x-nvlink-stencil`](../b300-8x-nvlink-stencil/), `faber 1.31.0`, preserved unchanged). V2 executes the **identical 119-line [`sim/src/main.fab`](sim/src/main.fab)** where static placement promotes bounded clamped shifts (`±65536`, `±1`) to owned-slab partitioning (`align_rows = 1`, `512 KiB` halo per boundary). Both isolated kernel time (`loop_gpu`) and end-to-end execution time (`exec`) are reported co-equally.

## V1 vs V2: The 48.8× Owned-Slab Halo Jump

Grid: `32,760 × 65,536` = **2,146,959,360 FP64 cells** (`34.35 GB` ping-pong state, `21` seam oracle checks = `0.0` exact error).

| GPUs (`P`) | V1 (`1.31.0`) `ms/step` | **V2 (`1.33.0`) `loop_gpu` / `exec`** | **V2 Speedup (`loop`)** | V1 NVLink (120 steps) | **V2 NVLink (120 steps)** | V1 VRAM/GPU | **V2 VRAM/GPU** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P = 1` | `21.42 ms` | **`21.478 ms`** / `21.485 ms` | `1.00×` | `0 B` | `0 B` | `34.35 GB` | `34.35 GB` |
| `P = 2` | `32.88 ms` | **`10.758 ms`** / `10.734 ms` | **`3.06×`** | `2.08 TB` | **`125.8 MB`** (`1.05 MB/step`) | `34.35 GB` | **`17.18 GB`** |
| `P = 4` | `66.15 ms` | **`5.378 ms`** / `5.604 ms` | **`12.30×`** | `6.23 TB` | **`377.5 MB`** (`3.15 MB/step`) | `34.35 GB` | **`8.59 GB`** |
| **`P = 8`** | `131.27 ms` | **`2.691 ms`** / `2.951 ms` | **`48.78×`** | `14.55 TB` | **`880.8 MB`** (`7.34 MB/step`, `0` host) | `34.35 GB` | **`4.30 GB`** |

## 8× NVIDIA B300 Three-Way Comparison

Measured on `8× NVIDIA B300 SXM6 PC` (`NV18` NVLink 5, `SM 10.3`, CUDA `13.2`, PyTorch `2.12.0+cu132`, `faber 1.33.0` `c04070f4`) against hand-written multi-GPU CUDA C++ ([`reference/nvlink_stencil_nvcc.cu`](reference/nvlink_stencil_nvcc.cu), `nvcc -O3`) and PyTorch GPU ([`reference/nvlink_stencil_pytorch.py`](reference/nvlink_stencil_pytorch.py), `torch.distributed` NCCL P2P halo). Raw receipt: [`receipts/2026-12-07-v1.33.0-b300-8x-3way.json`](receipts/2026-12-07-v1.33.0-b300-8x-3way.json).

| GPUs (`P`) | **Faber `loop_gpu`** | **Faber `exec`** | `nvcc -O3` (CUDA P2P) | PyTorch `compile` (Triton) | PyTorch Eager (NCCL) | **Faber vs `nvcc` (`loop` / `exec`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`P = 1`** | `21.478 ms` (`1.60 TB/s`) | `21.485 ms` (`99.9 G/s`) | `21.453 ms` (`1.60 TB/s`) | `21.314 ms` (`100.7 G/s`) | `49.391 ms` (`43.5 G/s`) | `99.9%` / `99.9%` |
| **`P = 2`** | `10.758 ms` (`3.19 TB/s`) | `10.734 ms` (`200.0 G/s`) | `10.756 ms` (`3.19 TB/s`) | `10.706 ms` (`200.5 G/s`) | `24.755 ms` (`86.7 G/s`) | `100.0%` / `100.2%` |
| **`P = 4`** | `5.378 ms` (`6.39 TB/s`) | `5.604 ms` (`383.1 G/s`) | `5.402 ms` (`6.36 TB/s`) | `5.368 ms` (`400.0 G/s`) | `12.402 ms` (`173.1 G/s`) | `100.4%` / `96.4%` |
| **`P = 8`** | **`2.691 ms`** (**`12.76 TB/s`**, **`7.98×`**) | **`2.951 ms`** (`727.6 G/s`, `7.28×`) | `2.723 ms` (`12.61 TB/s`) | `2.702 ms` (`794.7 G/s`) | `6.217 ms` (`345.3 G/s`) | **`101.2%`** / `92.3%` |

*Timing transparency:* Under `CUDA 13.2` / `PyTorch 2.12.0+cu132`, `torch.compile` runs natively on `sm_103a` and leads `Faber exec` at every `P` (at `P = 8`, `Faber exec` is `92.3%` of `nvcc` and `91.6%` of `torch.compile`, due to `0.26 ms/step` host launch-submission overhead), while `Faber loop_gpu` reaches `101.2%` of `nvcc -O3` and `7.98×` scaling.

## Cross-Hardware Scaling Ladder

Receipts in [`receipts/`](receipts/):

| Hardware | Config (`rows × 65,536`, `P`) | State | **Faber `1.33.0` (`loop` / `exec`)** | `nvcc -O3` | PyTorch `compile` | PyTorch Eager |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Max** (14 CPU threads) | `4,096 × 65,536`, CPU | `4.30 GB` | `173.97 ms` (`1.54 G/s` `exec`) | — | — | — |
| **RTX 5070** (`12 GB` GDDR7) | `1,024 × 65,536`, `P=1` | `1.07 GB` | **`1.863 ms`** / `1.864 ms` (`576 GB/s`) | `1.867 ms` | `1.863 ms` | `18.358 ms` |
| **RTX 5070** (`12 GB` GDDR7) | `8,192 × 65,536`, `P=1` | `8.59 GB` | **`14.915 ms`** / `14.915 ms` (`100.1%` `nvcc`) | `14.934 ms` | **OOM** | **OOM** |
| **2× A100-SXM4-80GB** (`NV12`) | `32,760 × 65,536`, `P=1 → 2` | `34.35 GB` | `24.86 → 12.43 ms` (`12.67 ms` `exec`) | `21.64 → 10.89 ms` | `19.46 → 9.79 ms` | `OOM → 96.67 ms` |
| **8× B300 SXM6** (`NV18`) | `32,760 × 65,536`, `P=1 → 8` | `34.35 GB` | **`21.48 → 2.691 ms`** (`2.951 ms` `exec`) | `21.45 → 2.723 ms` | `21.31 → 2.702 ms` | `49.39 → 6.217 ms` |

## Reproduce

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-nvlink-stencil-v2

# Full 1->2->4->8 B300 sweep (zero external dependencies)
./run.sh --preset full --steps-lo 20 --steps-hi 120 --hourly-rate 74.32

# Local CPU smoke or dry-run preview
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 4 --steps-hi 8
./run.sh --preset full --dry-run

# Optional nvcc -O3 and PyTorch GPU baselines
nvcc -O3 -arch=sm_100a -Xcompiler -pthread reference/nvlink_stencil_nvcc.cu -o /tmp/nvlink_stencil_nvcc
/tmp/nvlink_stencil_nvcc --b300
python3 reference/nvlink_stencil_pytorch.py --mode b300
```

## Directory Contents

- `b300-8x-nvlink-stencil-v2-deck.pdf` — 4-page Faber Silicon technical brief PDF
- `sim/` — self-contained 119-line pure-Faber stencil package (`faber.toml`, `src/main.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only multi-GPU scaling harness and pod template
- `reference/` — multi-GPU CUDA C++ (`nvlink_stencil_nvcc.cu`) and PyTorch NCCL (`nvlink_stencil_pytorch.py`) baselines
- `receipts/` — verified `2026-12-07` `faber-v1.33.0` JSON receipts (`apple-m5-max-cpu`, `rtx5070-3way`, `a100-2x-3way`, `b300-8x-3way`) plus archived `1.32.0` receipts
