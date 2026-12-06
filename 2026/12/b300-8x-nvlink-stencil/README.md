# Multi-GPU NVLink Execution on 8× NVIDIA B300 (One Flag, Zero MPI)

> **Point-in-time demo:** `2026-12` · **Language:** [Faber](https://faberlang.dev) (`faber run --device cuda --partitions N`, direct `.fab` → PTX) · **Hardware target:** 1× → 2× → 4× → 8× NVIDIA B300 SXM6 288 GB (`sm_103`, all-to-all `NV18` NVLink 5)

Runs a **2.15-billion-cell native-FP64 2D diffusion PDE** (`32,760 × 65,536`, **34.35 GB** ping-pong state) across **1, 2, 4, and 8 NVIDIA B300 GPUs** inside a single process by changing **one CLI flag (`--partitions 1|2|4|8`)**—with **zero MPI, zero NCCL boilerplate, zero `nvcc`, and zero `.fab` source changes**.

Every run verifies exact **`0.0`** binary64 analytical error across all **21 inter-GPU partition seam rows**, proving bit-exact GPU-to-GPU NVLink coherence across all 8 Blackwell GPUs.

---

## Measured Results (RunPod `8× NVIDIA B300 SXM6 PC`, 2.31 TB Aggregate HBM3e)

Measured on **2026-12-06** (raw receipt: [`receipts/2026-12-06-8x-b300-sxm6.json`](receipts/2026-12-06-8x-b300-sxm6.json)):

- **Hardware:** `8× NVIDIA B300 SXM6 PC` (`288.4 GB` each / `2,307.2 GB` aggregate HBM3e, `SM 10.3`, driver `595.112.07`, all-to-all **`NV18`** 18-bonded NVLink 5 interconnect)
- **Compiler:** `faber 1.31.0` (`faber-edge` commit `11d0bc0c580b`, direct `.fab` → PTX, **0 fallback launches** — all `121` launches split cleanly across `N` GPUs)
- **Grid:** `32,760 × 65,536` = **2,146,959,360 FP64 cells** (**34.35 GB** ping-pong state)
- **Total sweep wall time:** `123.35 s` (`2m 03s`) across `1×`, `2×`, `4×`, and `8×` (`steps=20` and `steps=120` each)
- **Actual RunPod cost:** `$74.32/hr` Secure Cloud → **`$2.55`** benchmark compute (`~$2.78` pod wall from create through confirmed teardown; `$1.90` compute at `$55.52/hr` Community Cloud)

| Partitions | Steady ms/step | Eff. Bandwidth | Throughput | Direct NVLink Peer Traffic | Host-Staged | Seam Oracle (120 steps) | 120-Step Wall | Run Cost (`$74.32/hr`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **`--partitions 1`** | **21.42 ms** | **1.60 TB/s** | **100.2 Gcells/s** | `0 B` (`0` xfers) | `0 B` | EXACT (`err=0`, 21 seams) | 8.41 s | 17.37¢ |
| **`--partitions 2`** | **32.88 ms** | 1.04 TB/s | 65.3 Gcells/s | **2.08 TB** (`242` peer copies, 2 links) | `1.9 KB` | EXACT (`err=0`, 21 seams) | 14.04 s | 28.98¢ |
| **`--partitions 4`** | **66.15 ms** | 0.52 TB/s | 32.5 Gcells/s | **6.23 TB** (`1,452` peer copies, 12 links) | `5.8 KB` | EXACT (`err=0`, 21 seams) | 19.51 s | 40.28¢ |
| **`--partitions 8`** | **131.27 ms** | 0.26 TB/s | 16.4 Gcells/s | **14.55 TB** (`6,776` peer copies, 56 links) | `13.6 KB` | EXACT (`err=0`, 21 seams) | 30.81 s | 63.60¢ |

### Honest Systems-Engineering Finding (Why `8×` Moved 14.55 TB Instead of Scaling Down ms/step)

This is why running on real `8× B300` hardware matters:

1. **What worked end-to-end on the first run:**
   - Single-GPU FP64 throughput hit **100.2 billion cell-updates/sec (1.60 TB/s)** from pure Faber → PTX.
   - Changing only `--partitions 1 → 8` automatically discovered all **56 directed NVLink peer channels** (`class: "peer"`), executed **121/121 split launches** with zero single-GPU fallbacks, moved **14.55 TB directly GPU-to-GPU** (only **13.6 KB** host-staged for fault-record combine — 99.9999999% direct NVLink!), sustained **>1.1 TB/s** peer copy bandwidth, and produced **`0.0` exact binary64 error** on every inter-GPU seam.
2. **Exact compiler bottleneck exposed by `--stats-file`:**
   - Because `34.35 GB` fits inside a single B300's `258.7 GB` safe budget (`capacity.min_budget`), the placement policy kept both buffers in `Replica` layout instead of `Slab`.
   - On `Replica` buffers, the current runtime performs a conservative **`own-write-gather`** all-to-all broadcast after every split launch (`N × (N − 1)` copies of each GPU's full owned slice = **120.2 GB/step** on 8× B300, totaling **14.55 TB** over 120 steps) rather than exchanging only the **512 KB** border halo rows (`~7.2 MB/step` across 8 GPUs).
   - **Actionable compiler roadmap surfaced directly by this run:**
     1. Use the bounded halo-exchange transport on `Replica` buffers when read sets are statically bounded (cutting 8× inter-GPU traffic by **~16,700×** and unlocking strong scaling across 8× B300).
     2. Widen fault-record lane indices (`i32::MAX` ≈ 2.15B lanes) and `SlabOriginOf` offsets from 32-bit to 64-bit so a single tensor can exceed 288 GB and spill automatically across the full **2.3 TB** of an 8× B300 node.
     3. Extend multi-node `--cluster` / `faber worker` (currently `DeviceClass::Cpu`) to CUDA workers for multi-node clusters.

---

## Reproducing on RunPod (`8× B300`, `4× B300`, or `2× B300`)

- **Pod image:** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`40 GB` disk; PyTorch and `nvcc` are unused)

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-nvlink-stencil

# Multi-GPU sweep across 1, 2, 4, and 8 GPUs (2.15B FP64 cells, steps 20 -> 120)
./run.sh --preset full --steps-lo 20 --steps-hi 120 --hourly-rate 74.32
```

Local CPU smoke check (`64 × 65,536` across `--partitions 1,2,4`):

```bash
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 4 --steps-hi 8
```
