# Planetary-Scale FP64 Global Flood on a Single NVIDIA B300 (288 GB)

> **Point-in-time demo:** `2026-12` · **Language:** [Faber](https://faberlang.dev) (direct `.fab` → PTX, `--device cuda`) · **Hardware target:** 1× NVIDIA B300 SXM6 288 GB (`sm_103`)

A self-contained, single-command benchmark that scales a **whole-Earth cubed-sphere shallow-water PDE solver** (`global-flood`) in **native IEEE binary64 (`f64`)** from **0.84 GB (`C512`) to 211+ GB (`C8192`, ~1.13 km global resolution)** on a **single GPU**—using pure Faber compiled directly to NVIDIA PTX with **zero `nvcc`, zero PyTorch, zero cuBLAS, and zero external data downloads**.

<!-- Replace with tracked RunPod B300 affiliate deploy link once issued -->
> **Deploy on RunPod B300:** *(Tracked B300 deploy link placeholder — pod config in [`runpod-template.json`](runpod-template.json))*

---

## Why This Workload Needs a B300

Most GPU demos fit comfortably on a 24 GB consumer card. Scaling the cell resolution `N` of a global finite-volume solver exposes two hardware walls at once:

1. **Quadratic VRAM scaling across every single-GPU tier:** `global-flood` maintains 75 resident grid planes (`56 × f64` + `19 × i32` = **524 bytes/cell**) across all 6 faces of the cubed sphere ($6(N+4)^2$ cells), allocated and initialized **100% on-device** (only **448 bytes** uploaded from host and **1,024 bytes** downloaded for verification).

   | Rung (`N`) | Mean Earth Δx | Padded Cells | Peak FP64 VRAM | Single-GPU Tier |
   | --- | ---: | ---: | ---: | --- |
   | `C512` | 18.01 km | 1.60M | **0.84 GB** | Any GPU |
   | `C1024` | 9.00 km | 6.34M | **3.32 GB** | Consumer 8–16 GB |
   | `C2048` | 4.50 km | 25.26M | **13.24 GB** | L4 / RTX 4090 (24 GB) |
   | `C4096` | 2.25 km | 100.86M | **52.85 GB** | Exceeds consumer GPUs (A100 / H100 80 GB) |
   | `C6144` | 1.50 km | 226.79M | **118.84 GB** | Exceeds A100 / H100 80 GB (H200 / B200) |
   | `C8192` | **1.13 km** | **403.05M** | **211.20 GB** | **Exceeds H200 (141 GB) & B200 (180 GB) → Single-card B300 (288 GB)** |

2. **Native datacenter FP64 (`f64`):** Consumer/workstation GPUs throttle FP64 to 1/64×, and Apple Silicon Metal has no hardware `f64`. Reaching kilometer-scale global accuracy with **0 ppb mass conservation** requires true datacenter `f64` throughput and HBM3e bandwidth.

---

## Reproducing on RunPod (Under 60 Seconds Setup)

### 1. Start a RunPod B300 Pod

- **GPU:** `1× B300` (`NVIDIA B300 SXM6 AC`, 288 GB HBM3e, Secure or Community Cloud)
- **Container Image:** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (RunPod's pre-cached Ubuntu 24.04 + CUDA 12.8 + SSH image for ~12 s boot; PyTorch and `nvcc` are unused)
- **Container Disk:** `30 GB` (zero dataset downloads; binary is ~30 MB)

### 2. Clone & Run

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-global-flood

# Full single-card scaling ladder (C512 -> C8192, 0.84 GB -> 211.20 GB FP64 VRAM)
./run.sh --preset full --hourly-rate 9.29
```

Running on a smaller GPU (e.g., 24 GB RTX 4090 or 80 GB H100) to compare tiers? Pass `--continue-on-oom` and the harness will automatically run every rung that fits and mark larger tiers as exceeding GPU VRAM:

```bash
./run.sh --preset full --continue-on-oom
```

Preview the exact memory plan with zero GPU execution:

```bash
./run.sh --preset full --dry-run
```

Run a fast local CPU sanity check (`C8`, `C16`):

```bash
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 5 --steps-hi 10
```

---

## Measured Results (RunPod NVIDIA B300 SXM6 288 GB)

Measured on **2026-12-06** (raw receipt: [`receipts/2026-12-06-b300-sxm6.json`](receipts/2026-12-06-b300-sxm6.json)):

- **GPU:** `NVIDIA B300 SXM6 AC` (`268.6 GiB` / `288.4 GB` HBM3e, `SM 10.3`, driver `595.112.07`)
- **Compiler:** `faber 1.31.0` (`faber-edge` commit `11d0bc0c580b`, direct `.fab` → PTX → driver JIT to `sm_103` SASS in ~3.6 s, **0 CPU kernel fallbacks**)
- **Pod boot + binary setup:** `~12 s` RunPod pod ready + **`3.74 s`** download & SHA-256 verification of the prebuilt Linux binary
- **Total sweep wall time:** `423.96 s` (`7m 04s`) across all 6 rungs (12 runs total: `steps=10` and `steps=30` per rung)
- **Actual RunPod cost:** `$9.29/hr` Secure Cloud → **`$1.09`** benchmark compute (`$1.37` actual total pod bill from create through confirmed teardown; `$0.82` compute at `$6.94/hr` Community Cloud)

| Rung | Mean Earth Δx | Cells | Peak FP64 VRAM | Host H2D / D2H | GPU ms/step | Throughput | Physics Oracle | 30-Step Wall | Run Cost (`$9.29/hr`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `C512` | 18.01 km | 1.60M | **0.84 GB** | 448 B / 1,024 B | **10.27 ms** | 155.5 Mcells/s | EXACT (0 ppb) | 17.52 s | 4.52¢ |
| `C1024` | 9.00 km | 6.34M | **3.32 GB** | 448 B / 1,024 B | **38.27 ms** | 165.7 Mcells/s | EXACT (0 ppb) | 20.59 s | 5.31¢ |
| `C2048` | 4.50 km | 25.26M | **13.24 GB** | 448 B / 1,024 B | **148.53 ms** | 170.1 Mcells/s | EXACT (0 ppb) | 23.91 s | 6.17¢ |
| `C4096` | 2.25 km | 100.86M | **52.85 GB** | 448 B / 1,024 B | **585.70 ms** | 172.2 Mcells/s | EXACT (0 ppb) | 38.49 s | 9.93¢ |
| `C6144` | 1.50 km | 226.79M | **118.84 GB** | 448 B / 1,024 B | **1,311.08 ms** | 173.0 Mcells/s | EXACT (0 ppb) | 54.57 s | 14.08¢ |
| **`C8192`** | **1.13 km** | **403.05M** | **211.20 GB** | **448 B / 1,024 B** | **2,325.23 ms** | **173.3 Mcells/s** | **EXACT (0 ppb)** | **90.22 s** | **23.28¢** |

**Key takeaways:**
- **Flat throughput to 211 GB:** Steady-state throughput holds steady at **170–173.3M FP64 cell-steps/sec** all the way from `13.24 GB` (`C2048`) to `211.20 GB` (`C8192`)—a **252×** grid-size increase with zero memory-hierarchy cliff.
- **Single-card frontier:** `C8192` (~1.13 km whole-Earth grid, 403M cells, **211.20 GB** FP64) exceeds A100/H100 (80 GB), H200 (141 GB), and B200 (180 GB), running cleanly on one B300 for **~23¢ per 30-step run**.
- **Zero host-transfer bottleneck:** Every rung uploads **448 bytes** (the parameter block) and downloads **1,024 bytes** (clock + conservation stats); all 75 FP64/I32 grid planes allocate and initialize directly in B300 HBM3e.

---

## What the Solver Computes

Every line of GPU compute in [`sim/src/`](sim/src/) is pure Faber source lowered directly to PTX:

- **Grid & topology ([`sphere.fab`](sim/src/sphere.fab)):** Cubed-sphere gnomonic projection built on-device, bilinearly interpolated panel-edge ghost tables, and seam-face mirror tables.
- **PDE step ([`kernels.fab`](sim/src/kernels.fab)):** Second-order finite-volume shallow-water solver with Audusse hydrostatic reconstruction, HLL Riemann fluxes, monotonized-central (van Leer) MUSCL slope limiting, two-stage SSP-RK2 time integration, Strang-split Coriolis rotation, and dynamic centrifugal potential updates.
- **Device-resident clock & checks ([`main.fab`](sim/src/main.fab)):** Adaptive CFL time-step computed via on-device `reduce via max` with zero host synchronization between steps. Every run verifies sphere area error (`0 ppb`), initial/final water mass conservation (`0 ppb`), and every ghost cell and seam face (`48·N` and `24·N`).

## Methodology

- **2-point slope timing:** Each rung runs twice (`--steps-lo 10` and `--steps-hi 30`) so steady-state `GPU ms/step` cancels cold PTX compilation and on-device mesh initialization.
- **Hardware-metered telemetry:** Every number is read directly from `faber run --stats-file` (`gpu_busy_ns`, `peak_allocated_bytes`, `uploaded_bytes`, `downloaded_bytes`, `cold_start.ptx_compile_ns`).
- **Real cost accounting:** Cost per rung and total sweep cost are computed from measured wall-clock seconds (including binary download and verification) multiplied by the actual RunPod hourly rate.
