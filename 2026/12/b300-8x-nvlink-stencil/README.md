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
  <a href="b300-8x-nvlink-stencil-deck.pdf"><strong>Technical Brief (PDF)</strong></a> ·
  <a href="#measured-results"><strong>Measured Results</strong></a> ·
  <a href="#reproduce-on-runpod"><strong>Reproduce</strong></a> ·
  <a href="#how-it-works"><strong>How It Works</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

> [!IMPORTANT]
> **Point-in-time verified run (`2026-12-06`):** `8× NVIDIA B300 SXM6 PC` (`288.4 GB` each / `2.31 TB` aggregate, all-to-all `NV18` NVLink 5, `SM 10.3`, driver `595.112.07`), `faber 1.31.0` (`faber-edge` `11d0bc0c580b`). Raw receipt committed at [`receipts/2026-12-06-8x-b300-sxm6.json`](receipts/2026-12-06-8x-b300-sxm6.json). **4-page technical brief:** [`b300-8x-nvlink-stencil-deck.pdf`](b300-8x-nvlink-stencil-deck.pdf).

## Measured Results

- **Grid:** `32,760 × 65,536` = **2,146,959,360 FP64 cells** (**34.35 GB** ping-pong state, zero external datasets).
- **Split dispatch:** **121 / 121** kernel launches split cleanly across `N` GPUs, verifying `0.0` exact binary64 analytical error across all **21 inter-GPU partition seam rows**.
- **Sweep time & cost:** `123.35 s` (`2m 03s`) across `1×`, `2×`, `4×`, `8×` (`steps=20` and `steps=120` each) at `$74.32/hr` Secure Cloud → **`$2.55`** compute (`~$2.78` pod wall; `$1.90` compute at `$55.52/hr` Community Cloud).

| Partitions | Steady ms/step | Eff. Bandwidth | Throughput | Direct NVLink Peer Traffic | Host-Staged | Seam Oracle (120 steps) | 120-Step Wall | Run Cost (`$74.32/hr`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **`--partitions 1`** | **21.42 ms** | **1.60 TB/s** | **100.2 Gcells/s** | `0 B` (`0` xfers) | `0 B` | EXACT (`err=0`, 21 seams) | 8.41 s | 17.37¢ |
| **`--partitions 2`** | **32.88 ms** | 1.04 TB/s | 65.3 Gcells/s | **2.08 TB** (`242` copies, 2 links) | `1.9 KB` | EXACT (`err=0`, 21 seams) | 14.04 s | 28.98¢ |
| **`--partitions 4`** | **66.15 ms** | 0.52 TB/s | 32.5 Gcells/s | **6.23 TB** (`1,452` copies, 12 links) | `5.8 KB` | EXACT (`err=0`, 21 seams) | 19.51 s | 40.28¢ |
| **`--partitions 8`** | **131.27 ms** | 0.26 TB/s | 16.4 Gcells/s | **14.55 TB** (`6,776` copies, 56 links) | `13.6 KB` | EXACT (`err=0`, 21 seams) | 30.81 s | 63.60¢ |

## Reproduce on Runpod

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
    S["sim/src/main.fab (119 lines)"] --> F["faber run --device cuda --partitions 8"]
    F --> D["Multi-GPU Runtime (8x B300 · 56 NV18 peer links)"]
    D --> K["121 Split Launches across N GPUs"]
    K --> P["Direct GPU-to-GPU Peer Sync (14.55 TB · 13.6 KB host)"]
    P --> O["21 Seam Checks (0.0 exact f64 error)"]
```

- **Analytical checkerboard PDE ([`sim/src/main.fab`](sim/src/main.fab)):** Initializes a `32,760 × 65,536` (`2.15B` cell) grid with `u₀(r, c) = (-1)^(r + c)` and iterates a 5-point 2D diffusion stencil (`α = 0.25`) over ping-pong `f64` buffers. Every interior cell decays by an exact power of two, `u_T(r, c) = (-1)^(r + c) · (0.5)^T`, letting the host check all 21 cells straddling the 7 inter-GPU partition boundaries to `0.0` binary64 error.
- **Single-flag NVLink dispatch:** Changing `--partitions 1|2|4|8` keeps the `.fab` source unchanged while automatically splitting every kernel launch across `N` GPUs and discovering direct `NV18` peer links (`2`, `12`, and `56` directed links at `2×`, `4×`, and `8×`).
- **Metered GPU-to-GPU transfers:** Because the 34.35 GB state fits inside a single B300's 288 GB memory, the runtime maintains synchronized copies across participating cards by transferring written slices directly GPU-to-GPU over NVLink—moving `2.08 TB`, `6.23 TB`, and `14.55 TB` peer-to-peer at `2×`, `4×`, and `8×` (**99.9999999% direct NVLink**, with `1.9–13.6 KB` host-staged) at **>1.1 TB/s** sustained peer bandwidth.
- **2-point slope timing:** Each partition count runs `steps=20` and `steps=120` and derives steady-state `ms/step = (exec_ms(120) - exec_ms(20)) / 100` from `faber run --stats-file`.
