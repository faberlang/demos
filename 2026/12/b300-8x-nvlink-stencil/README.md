<div align="center">

<h1>Multi-GPU NVLink Execution on 8× NVIDIA B300</h1>

<p><strong>A 2.15-billion-cell native-FP64 2D diffusion PDE running across 1, 2, 4, and 8 NVIDIA B300 GPUs inside one process by changing one CLI flag (<code>--partitions 1|2|4|8</code>)—with zero MPI, zero NCCL boilerplate, zero <code>nvcc</code>, and exact <code>0.0</code> seam verification across all 56 <code>NV18</code> NVLink channels.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber-c48a3a?style=flat-square" /></a>
  <a href="receipts/2026-12-06-8x-b300-sxm6.json"><img alt="Hardware" src="https://img.shields.io/badge/hardware-8%C3%97%20B300%20NV18%20(2.31%20TB)-0284c7?style=flat-square" /></a>
  <a href="receipts/2026-12-06-8x-b300-sxm6.json"><img alt="1x Throughput" src="https://img.shields.io/badge/1%C3%97%20B300-100.2%20Gcells%2Fs%20%C2%B7%201.60%20TB%2Fs-10b981?style=flat-square" /></a>
  <a href="receipts/2026-12-06-8x-b300-sxm6.json"><img alt="Oracle" src="https://img.shields.io/badge/seam%20oracle-0.0%20EXACT%20(21%20seams)-334155?style=flat-square" /></a>
</p>

<p>
  <a href="b300-8x-nvlink-stencil-deck.pdf"><strong>Demo Deck (PDF)</strong></a> ·
  <a href="#measured-results"><strong>Measured Results</strong></a> ·
  <a href="#honest-compiler-finding"><strong>Compiler Finding</strong></a> ·
  <a href="#reproduce-on-runpod"><strong>Reproduce</strong></a> ·
  <a href="#how-it-works"><strong>How It Works</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!IMPORTANT]
> **Point-in-time verified run (`2026-12-06`):** `8× NVIDIA B300 SXM6 PC` (`288.4 GB` each / `2.31 TB` aggregate, all-to-all `NV18` NVLink 5, `SM 10.3`, driver `595.112.07`), `faber 1.31.0` (`faber-edge` `11d0bc0c580b`). Raw receipt committed at [`receipts/2026-12-06-8x-b300-sxm6.json`](receipts/2026-12-06-8x-b300-sxm6.json). **5-page overview deck:** [`b300-8x-nvlink-stencil-deck.pdf`](b300-8x-nvlink-stencil-deck.pdf).

## Measured Results

- **Grid:** `32,760 × 65,536` = **2,146,959,360 FP64 cells** (**34.35 GB** ping-pong state, zero external datasets).
- **Split dispatch:** **121 / 121** launches split cleanly across `N` GPUs (**0 single-GPU fallbacks**), verifying `0.0` exact binary64 analytical error across all **21 inter-GPU partition seam rows**.
- **Sweep time & cost:** `123.35 s` (`2m 03s`) across `1×`, `2×`, `4×`, `8×` (`steps=20` and `steps=120` each) at `$74.32/hr` Secure Cloud → **`$2.55`** compute (`~$2.78` pod wall; `$1.90` compute at `$55.52/hr` Community Cloud).

| Partitions | Steady ms/step | Eff. Bandwidth | Throughput | Direct NVLink Peer Traffic | Host-Staged | Seam Oracle (120 steps) | 120-Step Wall | Run Cost (`$74.32/hr`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **`--partitions 1`** | **21.42 ms** | **1.60 TB/s** | **100.2 Gcells/s** | `0 B` (`0` xfers) | `0 B` | EXACT (`err=0`, 21 seams) | 8.41 s | 17.37¢ |
| **`--partitions 2`** | **32.88 ms** | 1.04 TB/s | 65.3 Gcells/s | **2.08 TB** (`242` copies, 2 links) | `1.9 KB` | EXACT (`err=0`, 21 seams) | 14.04 s | 28.98¢ |
| **`--partitions 4`** | **66.15 ms** | 0.52 TB/s | 32.5 Gcells/s | **6.23 TB** (`1,452` copies, 12 links) | `5.8 KB` | EXACT (`err=0`, 21 seams) | 19.51 s | 40.28¢ |
| **`--partitions 8`** | **131.27 ms** | 0.26 TB/s | 16.4 Gcells/s | **14.55 TB** (`6,776` copies, 56 links) | `13.6 KB` | EXACT (`err=0`, 21 seams) | 30.81 s | 63.60¢ |

## Honest Compiler Finding

> [!NOTE]
> **Why `8×` moved 14.55 TB instead of scaling down `ms/step`:** Every number below comes straight from `device.runtime.span` in the committed `--stats-file` receipt—this is exactly what running on real `8× B300` hardware is for.

- **What worked first try:** `1× B300` sustained **100.2 billion FP64 cell-updates/sec (1.60 TB/s)** from pure `.fab` → PTX. Flipping `--partitions 1 → 8` automatically discovered all **56 directed `NV18` peer links** (`class: "peer"`), moved **14.55 TB directly GPU-to-GPU** (only **13.6 KB** host-staged for fault-record combine—**99.9999999% direct NVLink**), sustained **>1.1 TB/s** peer copy bandwidth, and matched the analytical solution to **`0.0` error** on every seam.
- **Bottleneck exposed by `--stats-file`:** Because `34.35 GB` fits inside one B300's `258.7 GB` safe budget (`capacity.min_budget`), the placement policy kept both buffers in `Replica` layout instead of `Slab`. The current `Replica` path runs a conservative `own-write-gather` all-to-all broadcast (`N × (N − 1)` full slices = **120.2 GB/step** on 8× B300) rather than exchanging only the **512 KB** border halo rows (`~7.2 MB/step` across 8 GPUs).
- **Direct compiler roadmap from this receipt:**
  1. Route bounded-stencil `Replica` buffers through the halo-exchange transport (cutting 8× inter-GPU bytes by **~16,700×** for true strong scaling).
  2. Widen fault-record lane indices (`i32::MAX` ≈ 2.15B lanes) and `SlabOriginOf` offsets to 64-bit so a single tensor spans the full **2.3 TB** of an 8× B300 node.
  3. Extend multi-node `--cluster` / `faber worker` (currently `DeviceClass::Cpu`) to CUDA workers.

## Reproduce on RunPod

Start an `8×`, `4×`, or `2×` B300 pod using `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`40 GB` disk; PyTorch and `nvcc` are unused) and run:

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-nvlink-stencil
./run.sh --preset full --steps-lo 20 --steps-hi 120 --hourly-rate 74.32
```

<details>
<summary>Local CPU smoke test, offline CUDA planner check, and CLI flags</summary>

**Local CPU smoke (`64 × 65,536` across `--partitions 1,2,4`):**

```bash
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 4 --steps-hi 8
```

**Offline 8-partition CUDA planner audit (runs on any laptop, zero GPU required):**

```bash
faber check --device cuda --partitions 8 sim
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `--preset <smoke\|full>` | `full` | `smoke` (`64` rows) or `full` (`32,760` rows = 2.15B FP64 cells) |
| `--partitions <csv>` | auto (`1,2,4,8`) | Partition counts to sweep (filtered to detected GPU count) |
| `--steps-lo` / `--steps-hi` | `10` / `30` | Two-point step counts for steady-state slope timing |
| `--hourly-rate <usd>` | — | Cloud hourly rate for exact cost accounting |
| `--dry-run` | `false` | Print planned grid dimensions and partition counts without running |

</details>

## How It Works

```mermaid
flowchart LR
    S["sim/src/main.fab (90 lines)"] --> F["faber run --device cuda --partitions 8"]
    F --> D["SpanningRuntime (8x B300 · 56 NV18 peer links)"]
    D --> K["121 Split Launches (0 fallbacks)"]
    K --> P["Direct GPU-to-GPU Peer Sync (14.55 TB · 13.6 KB host)"]
    P --> O["21 Seam Checks (0.0 exact f64 error)"]
```
