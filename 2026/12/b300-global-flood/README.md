<div align="center">

<h1>Planetary-Scale FP64 Global Flood on 1× NVIDIA B300</h1>

<p><strong>A whole-Earth cubed-sphere shallow-water PDE solver in native IEEE binary64 scaling from 0.84 GB (<code>C512</code>) to 211.20 GB (<code>C8192</code>, ~1.13 km global grid) on a single GPU—compiled directly from pure Faber to PTX with zero <code>nvcc</code>, zero PyTorch, and zero dataset downloads.</strong></p>

<p>
  <a href="https://faberlang.dev"><img alt="Faber" src="https://img.shields.io/badge/language-Faber-c48a3a?style=flat-square" /></a>
  <a href="receipts/2026-12-06-b300-sxm6.json"><img alt="Peak VRAM" src="https://img.shields.io/badge/peak%20VRAM-211.20%20GB%20FP64-0284c7?style=flat-square" /></a>
  <a href="receipts/2026-12-06-b300-sxm6.json"><img alt="Throughput" src="https://img.shields.io/badge/C8192-173.3M%20cells%2Fs%20%C2%B7%2023.3%C2%A2-10b981?style=flat-square" /></a>
  <a href="receipts/2026-12-06-b300-sxm6.json"><img alt="Oracle" src="https://img.shields.io/badge/mass%20error-0%20ppb%20EXACT-334155?style=flat-square" /></a>
</p>

<p>
  <a href="b300-global-flood-deck.pdf"><strong>Demo Deck (PDF)</strong></a> ·
  <a href="#measured-results"><strong>Measured Results</strong></a> ·
  <a href="#reproduce-in-under-60-seconds"><strong>Reproduce</strong></a> ·
  <a href="#why-b300"><strong>Why B300</strong></a> ·
  <a href="#solver-architecture"><strong>Solver Architecture</strong></a> ·
  <a href="../../../README.md"><strong>All Demos</strong></a>
</p>

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram-scaling-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/vram-scaling-light.svg" />
  <img alt="Measured single-GPU FP64 VRAM scaling of global-flood up to 211.20 GB on NVIDIA B300" src="assets/vram-scaling-light.svg" width="100%" />
</picture>

> [!IMPORTANT]
> **Point-in-time verified run (`2026-12-06`):** `NVIDIA B300 SXM6 AC` (`288.4 GB`, `SM 10.3`, driver `595.112.07`), `faber 1.31.0` (`faber-edge` `11d0bc0c580b`). Raw telemetry committed at [`receipts/2026-12-06-b300-sxm6.json`](receipts/2026-12-06-b300-sxm6.json). **5-page overview deck:** [`b300-global-flood-deck.pdf`](b300-global-flood-deck.pdf).

## Measured Results

- **Pod boot & setup:** `~12 s` RunPod pod ready + **`3.74 s`** download & SHA-256 verification of the ~30 MB Linux `faber` binary; driver JIT of all 25 PTX kernels to `SM 10.3` SASS took `~3.6 s` (**0 CPU kernel fallbacks**).
- **Total sweep wall time:** `423.96 s` (`7m 04s`) across all 6 rungs (12 metered runs: `steps=10` and `steps=30` per rung).
- **Actual RunPod cost:** `$9.29/hr` Secure Cloud → **`$1.09`** benchmark compute (**`$1.37`** total pod bill from create through confirmed teardown; `$0.82` compute at `$6.94/hr` Community Cloud).

| Rung | Mean Earth Δx | Cells (`6×(N+4)²`) | Peak FP64 VRAM | Host H2D / D2H | GPU ms/step | Throughput | Physics Oracle | 30-Step Wall | Run Cost (`$9.29/hr`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `C512` | 18.01 km | 1.60M | **0.84 GB** | 448 B / 1,024 B | **10.27 ms** | 155.5 Mcells/s | EXACT (0 ppb) | 17.52 s | 4.52¢ |
| `C1024` | 9.00 km | 6.34M | **3.32 GB** | 448 B / 1,024 B | **38.27 ms** | 165.7 Mcells/s | EXACT (0 ppb) | 20.59 s | 5.31¢ |
| `C2048` | 4.50 km | 25.26M | **13.24 GB** | 448 B / 1,024 B | **148.53 ms** | 170.1 Mcells/s | EXACT (0 ppb) | 23.91 s | 6.17¢ |
| `C4096` | 2.25 km | 100.86M | **52.85 GB** | 448 B / 1,024 B | **585.70 ms** | 172.2 Mcells/s | EXACT (0 ppb) | 38.49 s | 9.93¢ |
| `C6144` | 1.50 km | 226.79M | **118.84 GB** | 448 B / 1,024 B | **1,311.08 ms** | 173.0 Mcells/s | EXACT (0 ppb) | 54.57 s | 14.08¢ |
| **`C8192`** | **1.13 km** | **403.05M** | **211.20 GB** | **448 B / 1,024 B** | **2,325.23 ms** | **173.3 Mcells/s** | **EXACT (0 ppb)** | **90.22 s** | **23.28¢** |

## Reproduce in Under 60 Seconds

Start a RunPod `1× B300` pod using `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`30 GB` disk; PyTorch and `nvcc` are unused) and run:

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-global-flood
./run.sh --preset full --hourly-rate 9.29
```

<details>
<summary>Pod template spec, smaller-GPU mode, dry-run, and CLI options</summary>

**RunPod template spec:** committed at [`runpod-template.json`](runpod-template.json) (`1× NVIDIA B300 SXM6 AC`, `30 GB` container disk, cached Ubuntu 24.04 + CUDA 12.8 + SSH image).

**Compare on a smaller GPU (RTX 4090 / A100 / H100):**

```bash
./run.sh --preset full --continue-on-oom
```

**Preview the VRAM ladder without executing:**

```bash
./run.sh --preset full --dry-run
```

**Local CPU smoke check (`C8`, `C16`):**

```bash
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 5 --steps-hi 10
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `--preset <smoke\|quick\|full>` | `full` | `smoke` (`C8,C16`), `quick` (`C1024,C2048,C4096,C8192`), or `full` (`C512..C8192`) |
| `--rungs <csv>` | — | Custom resolution list (e.g. `1024,4096,8192`) |
| `--steps-lo` / `--steps-hi` | `10` / `30` | Two-point step counts for steady-state slope timing |
| `--hourly-rate <usd>` | — | Cloud hourly rate for exact per-rung and sweep dollar accounting |
| `--continue-on-oom` | `false` | Skip rungs exceeding detected GPU VRAM instead of exiting |

</details>

## Why B300

- **Single-card 211 GB frontier:** `global-flood` maintains 75 resident grid planes (`56 × f64` + `19 × i32` = **524 B/cell**) across all 6 cubed-sphere faces. At `C8192` (~1.13 km global resolution), peak VRAM reaches **211.20 GB**—exceeding A100/H100 (80 GB), H200 (141 GB), and B200 (180 GB) on a single card.
- **Flat throughput across a 252× grid ramp:** Steady-state throughput holds steady at **170–173.3M FP64 cell-steps/s** from `13.24 GB` (`C2048`) to `211.20 GB` (`C8192`).
- **Native datacenter FP64:** Consumer GPUs throttle binary64 to 1/64× and Apple Metal has no hardware `f64`; B300 sustains full datacenter `f64` with `0 ppb` mass conservation.
- **Zero host-transfer bottleneck:** Every rung uploads **448 bytes** (the parameter block) and downloads **1,024 bytes** (clock + conservation stats); all 75 grid planes allocate and initialize directly in HBM3e via `alloc_zeroed(u64)`.

## Solver Architecture

```mermaid
flowchart LR
    P["Host params (448 B)"] --> G["On-Device Cubed-Sphere Init (75 planes)"]
    G --> S1["Strang Coriolis + SSP-RK2 Stage 1"]
    S1 --> S2["SSP-RK2 Stage 2 + Strang Coriolis"]
    S2 --> CFL["Device reduce via max (CFL clock)"]
    CFL --> POT["Centrifugal Potential Update"]
    POT -- "next step (zero host sync)" --> S1
    POT --> R["Conservation Readback (1,024 B · 0 ppb)"]
```

<details>
<summary>Physics modules and measurement methodology</summary>

- **Grid & topology ([`sim/src/sphere.fab`](sim/src/sphere.fab)):** Cubed-sphere gnomonic projection built on-device, bilinearly interpolated panel-edge ghost tables, and seam-face mirror tables.
- **PDE step ([`sim/src/kernels.fab`](sim/src/kernels.fab)):** Second-order finite-volume shallow-water solver with Audusse hydrostatic reconstruction, HLL Riemann fluxes, monotonized-central (van Leer) MUSCL limiting, two-stage SSP-RK2 integration, Strang-split Coriolis rotation, and dynamic centrifugal potential updates.
- **2-point slope timing:** Each rung runs `steps=10` and `steps=30` and computes steady-state `GPU ms/step = (gpu_busy_ms(hi) - gpu_busy_ms(lo)) / (hi - lo)`, cancelling cold PTX JIT and on-device mesh initialization.
- **Hardware metering:** All VRAM, transfer, launch, and timing values come directly from `faber run --stats-file`.

</details>
