<div align="center">

<h1>EXL3 4-Bit Trellis Quantization from Mac Mini M1 to 8× NVIDIA B300</h1>

<p><strong>A single-source pure-Faber EXL3 (<code>K=4</code>, <code>MUL1</code>, 4.000 bpw) trellis-quantized linear projection (<code>K = 16,384</code>) scaling unchanged across 423× isolated kernel bandwidth—from an 8 GB Apple M1 Mac Mini (<code>35.70 GB/s</code>) through M5 Max (<code>97.2% / 96.3%</code> of Metal STREAM) and RTX 5070 (<code>99.7%</code> of <code>nvcc exec</code>) to 8× NVIDIA B300 SXM6 at <code>15.13 TB/s</code> <code>loop_gpu</code> (<code>13.24 TB/s</code> <code>exec</code>) and <code>3.85 Trillion</code> live parameters (<code>1.926 TB</code> weights).</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.33.0-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-8x-3way.json"><img alt="8x B300" src="https://img.shields.io/badge/8%C3%97%20B300-15.13%20TB%2Fs%20loop%20%C2%B7%2013.24%20TB%2Fs%20exec-0f6e6e?style=flat-square" /></a>
  <a href="b300-8x-exl3-quantization-deck.pdf"><img alt="Technical Brief" src="https://img.shields.io/badge/technical%20brief-PDF%20(4%20pages)-1b46a8?style=flat-square" /></a>
  <a href="receipts/2026-12-07-v1.33.0-b300-8x-3way.json"><img alt="Oracle" src="https://img.shields.io/badge/oracle-0%20mismatches%20(3%20codebooks)-334155?style=flat-square" /></a>
</p>

<p>
  <a href="b300-8x-exl3-quantization-deck.pdf"><strong>Technical Brief (PDF)</strong></a> ·
  <a href="#cross-hardware-scaling-ladder-m1-to-8x-b300"><strong>M1 → 8× B300</strong></a> ·
  <a href="#8x-nvidia-b300-comparison"><strong>8× B300</strong></a> ·
  <a href="#rtx-5070-three-way-comparison"><strong>RTX 5070 3-Way</strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!IMPORTANT]
> **Aligned with [Paper 01 Rev. 2](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) (`faber 1.33.0`, commit `c04070f4`, `2026-12-07`):** Unchanged pure-Faber source ([`sim/src/main.fab`](sim/src/main.fab) + vendored `gradus:quant/exl3` at [`sim/vendor/gradus/src/quant/exl3.fab`](sim/vendor/gradus/src/quant/exl3.fab)) verified across Apple M1 Mac Mini, Apple M5 Max, NVIDIA RTX 5070, and `8× NVIDIA B300 SXM6` (`mismatches = 0` on every run). Both isolated kernel (`loop_gpu`) and end-to-end step (`exec`) metrics are reported co-equally.

## Cross-Hardware Scaling Ladder (M1 to 8× B300)

Zero source edits across Metal and 1–8 CUDA GPUs (`--partitions 1|2|4|8`). Receipts: [`2026-12-07-v1.33.0-apple-silicon.json`](receipts/2026-12-07-v1.33.0-apple-silicon.json), [`2026-12-07-v1.33.0-rtx5070-3way.json`](receipts/2026-12-07-v1.33.0-rtx5070-3way.json), [`2026-12-07-v1.33.0-b300-8x-3way.json`](receipts/2026-12-07-v1.33.0-b300-8x-3way.json).

| Hardware | Backend | `P` | Config (`rows × layers`) | Live Params | 4-Bit Weights | **`loop_gpu` BW (`ms`)** | **`exec` BW (`ms`)** | FP16-Eq (`loop`) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `1` | `262,144 × 1` | `4.29B` | `2.15 GB` | `35.70 GB/s` (`60.19 ms`) | `30.70 GB/s` (`69.98 ms`) | `142.7 GB/s` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `1` | `1,048,320 × 2` | `34.35B` | `17.18 GB` | **`403.92 GB/s`** (`42.54 ms`) | **`399.94 GB/s`** (`42.97 ms`) | `1.62 TB/s` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA | `1` | `1,048,320 × 1` | `17.18B` | `8.59 GB` | **`627.84 GB/s`** (`13.69 ms`) | **`626.60 GB/s`** (`13.71 ms`) | `2.51 TB/s` |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA | `1` | `1,048,320 × 16` | `274.8B` | `137.47 GB` | **`1.99 TB/s`** (`69.14 ms`) | **`1.98 TB/s`** (`69.41 ms`) | `7.95 TB/s` |
| **2× NVIDIA B300 SXM6** (`550 GiB`) | CUDA | `2` | `1,048,320 × 40` | `687.0B` | `343.68 GB` | **`3.96 TB/s`** (`86.79 ms`) | **`3.94 TB/s`** (`87.22 ms`) | `15.83 TB/s` |
| **4× NVIDIA B300 SXM6** (`1.10 TiB`) | CUDA | `4` | `1,048,320 × 80` | `1.37T` | `687.36 GB` | **`7.80 TB/s`** (`88.09 ms`) | **`7.46 TB/s`** (`92.15 ms`) | `31.20 TB/s` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA | `8` | `1,048,320 × 80` | `1.37T` | `687.36 GB` | **`15.13 TB/s`** (`45.44 ms`) | **`12.92 TB/s`** (`53.19 ms`) | **`60.49 TB/s`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA | `8` | `1,048,320 × 224` | **`3.85T`** | **`1.925 TB`** | **`15.10 TB/s`** (`127.46 ms`) | **`13.24 TB/s`** (`145.38 ms`) | **`60.38 TB/s`** |

*Apple M5 Max STREAM efficiency:* `403.92 GB/s` `loop_gpu` / `399.94 GB/s` `exec` = **`97.2%` / `96.3%`** of measured Metal STREAM Copy (`415.5 GB/s`).

## 8× NVIDIA B300 Comparison

Compared against hand-written multi-GPU CUDA C++ ([`reference/exl3_nvcc_ref.cu`](reference/exl3_nvcc_ref.cu), `nvcc -O3`, explicit `__dp4a` / `__funnelshift_r` / `cudaMemcpyPeerAsync`) in [`receipts/2026-12-07-v1.33.0-b300-8x-3way.json`](receipts/2026-12-07-v1.33.0-b300-8x-3way.json) and archived **ExLlamaV3 v1.7.0** (CUDA-only tensor-core `ext.exl3_gemm`, NCCL TP) in [`receipts/2026-12-07-b300_8x_baselines.json`](receipts/2026-12-07-b300_8x_baselines.json).

| Scale (`P`, `rows × layers`, Params) | **Faber `loop_gpu`** | **Faber `exec`** | `nvcc -O3` (NVLink P2P) | **Faber vs `nvcc` (`loop` / `exec`)** | Archived ExLlamaV3 v1.7.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P=1` `1M × 4` (`68.7B`, `34.4 GB`) | `1.99 TB/s` | `2.00 TB/s` | `1.93 TB/s` | **`102.9%`** / **`103.3%`** | `2.14 TB/s` |
| `P=2` `1M × 40` (`687B`, `343.7 GB`) | `3.96 TB/s` | `3.94 TB/s` | `3.84 TB/s` | **`103.0%`** / **`102.5%`** | — |
| `P=4` `1M × 80` (`1.37T`, `687.4 GB`) | `7.80 TB/s` | `7.46 TB/s` | `7.60 TB/s` | **`102.6%`** / `98.1%` | — |
| **`P=8` `1M × 80` (`1.37T`, `687.4 GB`)** | **`15.13 TB/s`** | `12.92 TB/s` | `14.89 TB/s` | **`101.6%`** / `86.8%` | `17.63 TB/s` |
| **`P=8` `1M × 224` (`3.85T`, `1.925 TB`)** | **`15.10 TB/s`** | `13.24 TB/s` | `14.88 TB/s` | **`101.5%`** / `89.0%` | `17.62 TB/s` |
| `P=8` `16K × 128` (`34.4B`, narrow) | `2.47 TB/s` | `0.70 TB/s` | `3.21 TB/s` | `76.9%` / `21.9%` | — |

*Honest boundary (Paper 01 Rev. 2):* Isolated kernel compute (`loop_gpu`) beats `nvcc -O3` (`101.5%–103.0%`) on every wide slab from `P = 1` to `P = 8`. End-to-end `exec` beats `nvcc` on `P = 1–2` (`100.6%–103.3%`), then trails by `11%–13.2%` on large `P = 8` slabs (`2.20T–3.85T`) and `4.6×–5.1×` on narrow `16K` shapes due to host launch-submission overhead across many tiny per-layer kernels.

## RTX 5070 Three-Way Comparison

Receipt: [`receipts/2026-12-07-v1.33.0-rtx5070-3way.json`](receipts/2026-12-07-v1.33.0-rtx5070-3way.json) (`672 GB/s` GDDR7, `K = 16,384`, `m = 1`, `MUL1`):

| Shape (`rows × layers`, size) | **Faber `loop_gpu` / `exec`** | `nvcc -O3` (`sm_120`) | ExLlamaV3 v1.7.0 (`shape=0` auto) | Faber `exec` vs `nvcc` |
| --- | ---: | ---: | ---: | ---: |
| `16K × 32` (`4.30 GB`) | `581.4 GB/s` / `639.8 GB/s`* | `601.5 GB/s` (`7.14 ms`) | `596.4 GB/s` (`7.21 ms`) | `96.7%` (`loop`) |
| `65K × 1` (`537 MB`) | `612.3 GB/s` / `614.4 GB/s` | `619.0 GB/s` (`0.87 ms`) | `416.1 GB/s` (`551.6` `shape=3`) | `99.3%` |
| **`1M × 1` (`8.59 GB`, `17.18B`)** | **`627.8 GB/s`** / **`626.6 GB/s`** | `628.5 GB/s` (`13.67 ms`) | `427.3 GB/s` (`20.11 ms`) | **`99.7%`** |

## Reproduce

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-exl3-quantization

# Full 8x B300 ladder up to 3.85T live parameters (zero external dependencies)
./run.sh --preset full --hourly-rate 74.32

# Local Apple Silicon Metal or single-GPU CUDA run
./run.sh --preset workstation
./run.sh --preset smoke --device cpu --threads 4
```

## Directory Contents

- `b300-8x-exl3-quantization-deck.pdf` — 4-page Faber Silicon technical brief PDF
- `sim/` — self-contained pure-Faber package (`faber.toml`, `src/main.fab`, vendored `vendor/gradus/src/quant/exl3.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only multi-GPU scaling harness and pod template
- `reference/` — independent Python oracle (`reference.py`), multi-GPU `nvcc -O3` port (`exl3_nvcc_ref.cu`), and ExLlamaV3 benchmark (`bench_exllamav3.py`)
- `receipts/` — verified `2026-12-07` `faber-v1.33.0` JSON receipts (`apple-silicon`, `rtx5070-3way`, `b300-8x-3way`) plus archived `1.32.0` receipts
