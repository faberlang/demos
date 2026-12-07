<div align="center">

<h1>EXL3 4-Bit Trellis Quantization from Mac Mini M1 to 8× NVIDIA B300</h1>

<p><strong>A single-source pure-Faber EXL3 (<code>K=4</code>, <code>MUL1</code>, 4.000 bpw) trellis-quantized linear projection (<code>K = 16,384</code>) scaling unchanged across 420× real bandwidth—from an 8 GB Apple M1 Mac Mini (<code>36.0 GB/s</code>) through M5 Max (<code>98.8%</code> peak) and RTX 5070 (<code>99.9%</code> of <code>nvcc</code>) to 8× NVIDIA B300 SXM6 at <code>15.11 TB/s</code> real / <code>60.43 TB/s</code> FP16-equivalent and <code>3.85 Trillion</code> live parameters (<code>1.926 TB</code> weights), beating 8-wide <code>nvcc -O3</code> (<code>101.4%</code>).</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber%201.32.0-c48a3a?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_8x_faber.json"><img alt="8x B300" src="https://img.shields.io/badge/8%C3%97%20B300-15.11%20TB%2Fs%20real%20%C2%B7%203.85T%20params-10b981?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_8x_baselines.json"><img alt="vs nvcc" src="https://img.shields.io/badge/vs%20nvcc%20-O3-101.4%25%20%E2%80%93%20102.9%25-0284c7?style=flat-square" /></a>
  <a href="receipts/2026-12-07-b300_8x_faber.json"><img alt="Oracle" src="https://img.shields.io/badge/oracle-0%20mismatches%20(3%20codebooks)-334155?style=flat-square" /></a>
</p>

<p>
  <a href="#cross-hardware-scaling-ladder-m1-to-8x-b300"><strong>M1 → 8× B300</strong></a> ·
  <a href="#8x-nvidia-b300-three-way-comparison"><strong>8× B300 3-Way</strong></a> ·
  <a href="#rtx-5070-three-way-comparison"><strong>RTX 5070 3-Way</strong></a> ·
  <a href="#reproduce"><strong>Reproduce</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!IMPORTANT]
> **Point-in-time verified run (`2026-12-07`):** Unchanged pure-Faber source ([`sim/src/main.fab`](sim/src/main.fab) + vendored `gradus:quant/exl3` at [`sim/vendor/gradus/src/quant/exl3.fab`](sim/vendor/gradus/src/quant/exl3.fab)) verified across Apple M1 Mac Mini, Apple M5 Max, NVIDIA RTX 5070, and `8× NVIDIA B300 SXM6` (`faber 1.32.0`, `mismatches = 0` on every run). All 4 structured JSON receipts live in [`receipts/`](receipts/).

## Cross-Hardware Scaling Ladder (M1 to 8× B300)

Zero source edits across Metal and 1–8 CUDA GPUs (`--partitions 1|2|4|8`). Projection-only batch=1 decode throughput (`tok/s = 1000 / ms_per_pass`):

| Hardware | Backend | `P` | Config (`rows × layers`) | Live Params | 4-Bit Weights | `loop_gpu` (`tok/s`) | Real BW | FP16-Equiv BW | vs M1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `1` | `65,536 × 1` | `1.07B` | `537 MB` | `14.920 ms` (`67.0`) | `36.0 GB/s` | `144.0 GB/s` | `1.0×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `1` | `524,288 × 1` | `8.59B` | `4.30 GB` | `10.608 ms` (`94.3`) | **`405.1 GB/s`** *(98.8% peak)* | **`1.62 TB/s`** | `11.3×` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA | `1` | `1,048,320 × 1` | `17.18B` | `8.59 GB` | `13.686 ms` (`73.1`) | **`627.8 GB/s`** *(93.4% peak)* | **`2.51 TB/s`** | `17.4×` |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA | `1` | `1,048,320 × 16` | `274.8B` | `137.47 GB` | `69.112 ms` (`14.5`) | **`1.99 TB/s`** | **`7.95 TB/s`** | `55.3×` |
| **2× NVIDIA B300 SXM6** (`550 GiB`) | CUDA | `2` | `1,048,320 × 40` | `687.0B` | `343.68 GB` | `86.805 ms` (`11.5`) | **`3.96 TB/s`** | **`15.83 TB/s`** | `110.0×` |
| **4× NVIDIA B300 SXM6** (`1.10 TiB`) | CUDA | `4` | `1,048,320 × 80` | `1.37T` | `687.36 GB` | `88.160 ms` (`11.3`) | **`7.80 TB/s`** | **`31.18 TB/s`** | `216.7×` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA | `8` | `1,048,320 × 80` | `1.37T` | `687.36 GB` | `45.485 ms` (`22.0`) | **`15.11 TB/s`** | **`60.43 TB/s`** | **`419.7×`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA | `8` | `1,048,320 × 224` | **`3.85T`** | **`1.926 TB`** | **`127.592 ms` (`7.84`)** | **`15.08 TB/s`** | **`60.31 TB/s`** | **`418.9×`** |

## 8× NVIDIA B300 Three-Way Comparison

Compared against hand-written multi-GPU CUDA C++ ([`reference/exl3_nvcc_ref.cu`](reference/exl3_nvcc_ref.cu), `nvcc -O3 -arch=sm_100a`, explicit `__dp4a` / `__funnelshift_r` / `cudaMemcpyPeerAsync`) and official **ExLlamaV3 v1.7.0** ([`reference/bench_exllamav3.py`](reference/bench_exllamav3.py), CUDA-only tensor-core `ext.exl3_gemm`, NCCL TP). Receipts: [`receipts/2026-12-07-b300_8x_faber.json`](receipts/2026-12-07-b300_8x_faber.json) and [`receipts/2026-12-07-b300_8x_baselines.json`](receipts/2026-12-07-b300_8x_baselines.json).

| Scale (`P`, `rows × layers`, Params) | **Faber `1.32.0`** (portable `.fab`) | `nvcc -O3` (NVLink P2P) | Official ExLlamaV3 v1.7.0 (NCCL TP) | **Faber vs `nvcc`** | **Faber vs ExLlamaV3** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P=1` `1M × 4` (`68.7B`, `34.4 GB`) | **`1.99 TB/s`** | `1.94 TB/s` | `2.14 TB/s` | **`102.6%`** | `93.0%` |
| `P=2` `1M × 8` (`137.4B`, `68.7 GB`) | **`3.96 TB/s`** | `3.85 TB/s` | `4.29 TB/s` | **`102.9%`** | `92.3%` |
| `P=4` `1M × 16` (`274.8B`, `137.5 GB`) | **`7.80 TB/s`** | `7.64 TB/s` | `8.55 TB/s` | **`102.1%`** | `91.2%` |
| **`P=8` `1M × 80` (`1.37T`, `687 GB`)** | **`15.11 TB/s`** (`60.43 TB/s` FP16-eq) | `14.90 TB/s` | `17.63 TB/s` | **`101.4%`** | `85.7%` |
| **`P=8` `1M × 224` (`3.85T`, `1.926 TB`)** | **`15.08 TB/s`** (`60.31 TB/s` FP16-eq) | `14.87 TB/s` | `17.62 TB/s` | **`101.4%`** | `85.6%` |

*NVLink traffic:* Streaming `1.926 TB/pass` of 4-bit weights across 8 B300s moves only `461–560 KB/pass` over NVLink (`3.4M : 1` weight-to-interconnect ratio) because `w_slab`, `partials`, and `y` are proven zero-halo `owned-slab` (`align_rows = 32`).

## RTX 5070 Three-Way Comparison

Receipt: [`receipts/2026-12-07-rtx5070_3way.json`](receipts/2026-12-07-rtx5070_3way.json) (`672 GB/s` GDDR7, `K = 16,384`, `m = 1`, `MUL1`):

| Shape (`rows × layers`, size) | **Faber `1.32.0`** | `nvcc -O3` (`sm_120`) | ExLlamaV3 v1.7.0 (`shape=0` auto) | Faber vs `nvcc` | Faber vs ExLlamaV3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `16K × 32` (`4.30 GB`) | `7.381 ms` (`582.1 GB/s`) | `7.131 ms` (`602.6 GB/s`) | `7.217 ms` (`595.4 GB/s`) | `96.6%` | `97.8%` |
| `65K × 1` (`537 MB`) | **`0.877 ms`** (`612.3 GB/s`) | `0.868 ms` (`619.0 GB/s`) | `1.285 ms` (`417.9 GB/s`) | `99.0%` | **`1.47×` faster** (`1.11×` vs forced `shape=3`) |
| `1M × 1` (`8.59 GB`, `17.18B`) | **`13.686 ms`** (`627.8 GB/s`) | `13.673 ms` (`628.4 GB/s`) | `20.160 ms` (`426.2 GB/s`) | **`99.9%`** | **`1.47×` faster** |

## Reproduce

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-exl3-quantization

# Full 8x B300 ladder up to 3.85T live parameters (zero external dependencies)
./run.sh --preset full --hourly-rate 74.32

# Local Apple Silicon Metal or single-GPU CUDA run
./run.sh --preset workstation

# Fast smoke or dry-run preview
./run.sh --preset smoke --device cpu --threads 4
./run.sh --preset full --dry-run

# Optional nvcc -O3 and ExLlamaV3 reference baselines
nvcc -O3 -arch=sm_100a -Xcompiler -pthread reference/exl3_nvcc_ref.cu -o /tmp/exl3_nvcc_ref
/tmp/exl3_nvcc_ref --b300
```

## Directory Contents

- `sim/` — self-contained pure-Faber package (`faber.toml`, `src/main.fab`, vendored `vendor/gradus/src/quant/exl3.fab`)
- `bench.py`, `run.sh`, `runpod-template.json` — stdlib-only multi-GPU scaling harness and pod template
- `reference/` — independent Python oracle (`reference.py`), multi-GPU `nvcc -O3` port (`exl3_nvcc_ref.cu`), and ExLlamaV3 benchmark (`bench_exllamav3.py`)
- `receipts/` — verified `2026-12-07` JSON runs (`metal_apple_silicon`, `rtx5070_3way`, `b300_8x_faber`, `b300_8x_baselines`)
