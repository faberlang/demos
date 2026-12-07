<div align="center">

<h1>Multi-GPU NVLink Stencil on 8× NVIDIA B300 (V2)</h1>

<p><strong>The exact same 119-line pure-Faber FP64 2D diffusion PDE scaling <code>1.00× → 1.99× → 3.99× → 7.97×</code> (99.6% parallel efficiency, <code>12.77 TB/s</code>, <code>797.9 Gcells/s</code>) across 8 NVIDIA B300 GPUs via one CLI flag (<code>--partitions 1|2|4|8</code>)—beating hand-written multi-GPU <code>nvcc -O3</code> (<code>101.15%</code>) with zero MPI, zero NCCL, and exact <code>0.0</code> seam verification.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.32.0-c48a3a?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_8x_3way.json"><img alt="8x B300" src="https://img.shields.io/badge/8%C3%97%20B300-2.69%20ms%20%C2%B7%2012.77%20TB%2Fs%20(7.97%C3%97)-10b981?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_8x_3way.json"><img alt="vs nvcc" src="https://img.shields.io/badge/vs%20nvcc%20-O3-101.15%25%20at%20P%3D8-0284c7?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_8x_3way.json"><img alt="Oracle" src="https://img.shields.io/badge/seam%20oracle-0.0%20EXACT%20(21%20seams)-334155?style=flat-square" /></a>
</p>

<p>
  <a href="#v1-vs-v2-the-488x-owned-slab-halo-jump"><strong>V1 vs V2 (48.8×)</strong></a> ·
  <a href="#8x-nvidia-b300-three-way-comparison"><strong>8× B300 3-Way</strong></a> ·
  <a href="#cross-hardware-scaling-ladder"><strong>Hardware Ladder</strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!NOTE]
> **Supersedes V1 ([`2026/12/b300-8x-nvlink-stencil`](../b300-8x-nvlink-stencil/)):** V1 (`2026-12-06`, `faber 1.31.0`) is preserved unchanged. V2 runs the **identical 119-line [`sim/src/main.fab`](sim/src/main.fab)** on **`faber 1.32.0`** (`7397183ca3`), where the placement planner promotes bounded rank-1 clamped shifts (`±65536`, `±1`) to owned-slab partitioning (`align_rows = 1`, `512 KB` halo per boundary). At `P = 8`, steady step time drops **`48.8×`** (`131.27 ms → 2.691 ms`) and NVLink traffic drops **`16,520×`** (`14.55 TB → 880.8 MB`) with zero source changes.

## V1 vs V2: The 48.8× Owned-Slab Halo Jump

Grid: `32,760 × 65,536` = **2,146,959,360 FP64 cells** (`34.35 GB` ping-pong state, `21` seam oracle checks = `0.0` exact error).

| GPUs (`P`) | V1 (`1.31.0`) `ms/step` | **V2 (`1.32.0`) `ms/step`** | **V2 Speedup** | V1 NVLink Traffic (120 steps) | **V2 NVLink Traffic (120 steps)** | V1 VRAM/GPU | **V2 VRAM/GPU** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P = 1` | `21.42 ms` | **`21.452 ms`** | `1.00×` | `0 B` | `0 B` | `34.35 GB` | `34.35 GB` |
| `P = 2` | `32.88 ms` | **`10.760 ms`** | **`3.06×`** | `2.08 TB` | **`125.8 MB`** (`1.05 MB/step`) | `34.35 GB` | **`17.18 GB`** |
| `P = 4` | `66.15 ms` | **`5.378 ms`** | **`12.30×`** | `6.23 TB` | **`377.5 MB`** (`3.15 MB/step`) | `34.35 GB` | **`8.59 GB`** |
| **`P = 8`** | `131.27 ms` | **`2.691 ms`** | **`48.78×`** | `14.55 TB` | **`880.8 MB`** (`7.34 MB/step`, `0` host) | `34.35 GB` | **`4.30 GB`** |

## 8× NVIDIA B300 Three-Way Comparison

Measured on `8× NVIDIA B300 SXM6 PC` (`NV18` NVLink 5, `SM 10.3`, driver `595.112.07`, `faber 1.32.0` `7397183ca3`) against hand-written multi-GPU CUDA C++ ([`reference/nvlink_stencil_nvcc.cu`](reference/nvlink_stencil_nvcc.cu), `nvcc -O3 -arch=sm_100a`, explicit `cudaMemcpyPeerAsync`) and PyTorch GPU ([`reference/nvlink_stencil_pytorch.py`](reference/nvlink_stencil_pytorch.py), `torch.distributed` NCCL P2P halo). Raw receipt: [`receipts/2026-12-07-b300_8x_3way.json`](receipts/2026-12-07-b300_8x_3way.json).

| GPUs (`P`) | **Faber `1.32.0`** (119-line `.fab`) | **Faber Scaling** | `nvcc -O3` (251-line CUDA P2P) | **Faber vs `nvcc`** | PyTorch Eager (NCCL) | PyTorch `compile` (Triton) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`P = 1`** | `21.452 ms` (`100.1 Gcells/s` · `1.60 TB/s`) | `1.00×` | `21.421 ms` (`1.60 TB/s`) | **`99.86%`** | `49.428 ms` (`0.70 TB/s`) | *Triton `sm_103a` err* |
| **`P = 2`** | **`10.760 ms`** (`199.5 Gcells/s` · `3.19 TB/s`) | **`1.99×`** | `10.765 ms` (`3.19 TB/s`) | **`100.05%`** | `24.771 ms` (`1.39 TB/s`) | *Triton `sm_103a` err* |
| **`P = 4`** | **`5.378 ms`** (`399.2 Gcells/s` · `6.39 TB/s`) | **`3.99×`** | `5.408 ms` (`6.35 TB/s`) | **`100.56%`** | `12.399 ms` (`2.77 TB/s`) | *Triton `sm_103a` err* |
| **`P = 8`** | **`2.691 ms`** (**`797.9 Gcells/s` · `12.77 TB/s`**) | **`7.97×`** *(99.6%)* | `2.722 ms` (`12.62 TB/s`) | **`101.15%`** | `6.234 ms` (`5.51 TB/s`, **Faber `2.32×`**) | *Triton `sm_103a` err* |

*Note:* PyTorch `2.8.0+cu128`'s bundled Triton `ptxas` fails on Blackwell Ultra (`Value 'sm_103a' is not defined for option 'gpu-name'`), whereas Faber compiles directly to PTX and beats hand-written `nvcc -O3` at `P = 2, 4, 8`.

## Cross-Hardware Scaling Ladder

Receipts in [`receipts/`](receipts/):

| Hardware | Config (`rows × 65,536`, `P`) | State | **Faber `1.32.0`** | `nvcc -O3` | PyTorch `compile` | PyTorch Eager |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Max** (14 CPU threads) | `4,096 × 65,536`, CPU | `4.29 GB` | `202.87 ms` (`21.2 GB/s`) | — | — | — |
| **RTX 5070** (`12 GB` GDDR7) | `1,024 × 65,536`, `P=1` | `1.07 GB` | **`1.863 ms`** (`576.4 GB/s`, `85.8%` peak) | `1.867 ms` (`575.1 GB/s`) | `1.864 ms` (`576.0 GB/s`) | `18.342 ms` (**Faber `9.8×`**) |
| **RTX 5070** (`12 GB` GDDR7) | `8,192 × 65,536`, `P=1` | `8.59 GB` | **`14.908 ms`** (`576.2 GB/s`, `100.2%` `nvcc`) | `14.933 ms` (`575.2 GB/s`) | **OOM** | **OOM** |
| **2× A100-SXM4-80GB** (`NV12`) | `32,760 × 65,536`, `P=1 → 2` | `34.35 GB` | `24.66 → 12.34 ms` (**`2.00×`**, `2.78 TB/s`) | `21.75 → 11.13 ms` (`3.09 TB/s`) | `19.52 → 9.78 ms` (`3.51 TB/s`) | `OOM → 96.55 ms` (**Faber `7.8×`**) |
| **8× B300 SXM6** (`NV18`) | `32,760 × 65,536`, `P=1 → 8` | `34.35 GB` | **`21.45 → 2.691 ms`** (**`7.97×`**, **`12.77 TB/s`**) | `21.42 → 2.722 ms` (`12.62 TB/s`) | *Triton `sm_103a` err* | `49.43 → 6.234 ms` (**Faber `2.32×`**) |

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

- `sim/` — self-contained 119-line pure-Faber stencil package (`faber.toml`, `src/main.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only multi-GPU scaling harness and pod template
- `reference/` — multi-GPU CUDA C++ (`nvlink_stencil_nvcc.cu`) and PyTorch NCCL (`nvlink_stencil_pytorch.py`) baselines
- `receipts/` — verified `2026-12-07` JSON runs (`apple_m5_max_cpu`, `rtx5070_3way`, `a100_2x_3way`, `b300_8x_3way`)
