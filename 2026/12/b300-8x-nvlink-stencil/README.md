# Multi-GPU NVLink Scaling on 8× NVIDIA B300 (One Flag, Zero MPI)

> **Point-in-time demo:** `2026-12` · **Language:** [Faber](https://faberlang.dev) (`faber run --device cuda --partitions N`, direct `.fab` → PTX) · **Hardware target:** 1× → 2× → 4× → 8× NVIDIA B300 SXM6 288 GB (`sm_103`, NVLink)

Scales a **4.29-billion-cell native-FP64 2D diffusion PDE** (`65,520 × 65,536`, **68.7 GB** ping-pong state) across **1, 2, 4, and 8 NVIDIA B300 GPUs** inside a single process by changing **one CLI flag (`--partitions 1|2|4|8`)**—with **zero MPI, zero NCCL boilerplate, zero `nvcc`, and zero `.fab` source changes**.

Every run verifies exact `0.0` binary64 analytical error directly across all **inter-GPU partition seam rows**, proving bit-exact NVLink halo coherence.

---

## Why This Matters

- **Zero distributed-systems boilerplate:** The exact same 90-line [`sim/src/main.fab`](sim/src/main.fab) runs on CPU, 1× B300, 2× B300, 4× B300, and 8× B300.
- **Compiler-verified zero avoidable syncs:** `faber check --device cuda --partitions 8 sim` confirms every stencil read is a bounded 1-row halo (`512 KB` per inter-GPU seam per step) exchanged directly GPU-to-GPU over NVLink peer copies with zero host wait.
- **Scope note on multi-GPU VRAM & multi-node clusters:** Single-node multi-GPU spanning (`--device cuda --partitions 1..8`) ships today; single-buffer slab indexing currently uses 32-bit element offsets (`u32::MAX` ≈ 34.3 GB per `f64` tensor), and multi-node `--cluster` / `faber worker` is currently CPU-only (multi-node CUDA workers and 64-bit multi-TB slab offsets are roadmap work).

## Reproducing on RunPod (`8× B300`, `4× B300`, or `2× B300`)

```bash
git clone https://github.com/faberlang/demos.git
cd demos/2026/12/b300-8x-nvlink-stencil

# Strong-scaling sweep across 1, 2, 4, and 8 B300 GPUs (4.29B FP64 cells)
./run.sh --preset full --hourly-rate <YOUR_HOURLY_RATE>
```

Local CPU smoke test (`64 × 65,536` across `--partitions 1,2,4`):

```bash
./run.sh --preset smoke --device cpu --threads 4 --steps-lo 4 --steps-hi 8
```

## Measured Results (RunPod `8× NVIDIA B300 SXM6 AC`)

> **Status:** Local harness, CUDA `--partitions 8` planner audit (0 avoidable syncs), and CPU `--partitions 1,2,4` smoke verified; live 8× B300 metered results pending operator approval of the 8× run.
