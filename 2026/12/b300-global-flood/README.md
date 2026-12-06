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

- **GPU:** `1× B300` (288 GB HBM3e, Secure Cloud)
- **Container Image:** `nvidia/cuda:12.8.1-runtime-ubuntu24.04` (or any Ubuntu 24.04 + NVIDIA driver `>= 570` image; `nvcc` is not needed)
- **Container Disk:** `20 GB` (zero dataset downloads; binary is ~30 MB)

### 2. Clone & Run

```bash
apt-get update && apt-get install -y --no-install-recommends git python3 ca-certificates
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-global-flood

# Full single-card scaling ladder (C512 -> C8192, ~211 GB VRAM)
./run.sh --preset full --hourly-rate <YOUR_B300_HOURLY_RATE>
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

> **Status:** Local harness and CPU smoke verified; live RunPod B300 metered sweep results and real dollar cost will be populated here immediately after the live B300 verification run.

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
