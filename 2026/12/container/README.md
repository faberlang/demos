# One-Click RunPod Container (`2026/12`, `faber-v1.33.0`)

Pre-baked slim OCI container (`106.2 MiB` compressed, ~4 s pull on RunPod) wrapping the four frozen `2026/12` Faber `v1.33.0` demos verbatim—built for one-click RunPod deployment, live results inspection on HTTP port `8080`, and automatic pod termination so visitors never leave an expensive GPU pod idling.

- **One-click RunPod deploy (NVIDIA B300):** [Launch Template `3an2r6kj6m` on RunPod](https://console.runpod.io/deploy?gpu=B300&template=3an2r6kj6m&ref=ky9do3ue&utm_source=ian-zepp&utm_medium=creator&utm_campaign=b300-supply-dec2026&utm_content=faber-demos)
- **RunPod Hub template page:** https://console.runpod.io/hub/template/3an2r6kj6m?ref=ky9do3ue&utm_source=ian-zepp&utm_medium=creator&utm_campaign=b300-supply-dec2026&utm_content=faber-demos
- **Public OCI image:** `ghcr.io/faberlang/demos-b300:2026-12-v1.33.0` (`linux/amd64`)

## What's Inside

- **Zero CUDA Toolkit / zero `nvcc` / zero PyTorch:** `ubuntu:24.04` base (`106.2 MiB` compressed, pulls in ~4 seconds on RunPod). Faber dynamically loads `libcuda.so.1` from the NVIDIA Container Toolkit host mount and emits PTX directly for the NVIDIA driver JIT.
- **Pinned `faber-v1.33.0`** (`/usr/local/bin/faber`, SHA-256 verified at build time).
- **Pinned `runpodctl v3.1.1`** (`/usr/local/bin/runpodctl`, SHA-256 verified) plus RunPod GraphQL API fallback for reliable auto-termination inside a bare Ubuntu container.
- **All four frozen `2026/12` demos verbatim** (reusing each demo's own `sim/` and `bench.py`):
  - `stencil` → [`2026/12/b300-8x-nvlink-stencil-v2`](../b300-8x-nvlink-stencil-v2/)
  - `flood` → [`2026/12/b300-global-flood-v2`](../b300-global-flood-v2/)
  - `exl3` → [`2026/12/b300-8x-exl3-quantization`](../b300-8x-exl3-quantization/)
  - `fusion` → [`2026/12/b300-8x-fusion-containment`](../b300-8x-fusion-containment/)

## One-Click RunPod Template Settings

Copy [`runpod-template.json`](runpod-template.json) into RunPod's **Templates → New Template** UI:

| Field | Value |
| :--- | :--- |
| **Container Image** | `ghcr.io/faberlang/demos-b300:2026-12-v1.33.0` |
| **Container Disk** | `20 GB` (Volume Disk: `0 GB` unless persisting `/workspace/out`) |
| **Expose HTTP Ports** | `8080` *(live progress, rendered `REPORT.md`, downloadable `receipt.json`, and Terminate/Cancel buttons)* |
| **Environment Variables** | `DEMO=all`, `PRESET=auto`, `AUTO_TERMINATE=1`, `AUTO_TERMINATE_ACTION=remove`, `AUTO_TERMINATE_DELAY_SEC=180` |

### Environment Variable Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEMO` | `all` | `all` or comma-separated subset of `stencil,flood,exl3,fusion` |
| `PRESET` | `auto` | `auto` selects `full` on 8× B300 (`>=200 GiB/GPU`), `workstation` on 12–141 GiB GPUs, `smoke` on CPU; override with `smoke`, `workstation`, or `full` |
| `AUTO_TERMINATE` | `1` *(on RunPod)* | Automatically terminate or stop the pod after demos complete (uses RunPod's auto-injected pod-scoped `RUNPOD_POD_ID` + `RUNPOD_API_KEY`, or an explicit `RUNPOD_API_KEY` / `AUTO_TERMINATE_CMD`) |
| `AUTO_TERMINATE_ACTION` | `remove` | `remove` terminates the pod completely (`$0/hr`); `stop` halts GPU billing while keeping volume disk |
| `AUTO_TERMINATE_DELAY_SEC` | `180` | Grace window (seconds) to view logs / HTTP port `8080` and download receipts before auto-terminate (`0` = immediate) |
| `HTTP_PORT` | `8080` | Port for the built-in live results dashboard (`0` disables) |
| `CONTROL_TOKEN` | *(auto-generated)* | Shared secret required by `POST /api/cancel-terminate` and `POST /api/terminate`; if unset, a per-run random token is printed once to pod stdout logs |
| `HOURLY_RATE` | *(unset)* | Optional USD/hr rate forwarded to `bench.py` for dollar-cost lines in `REPORT.md` |

> **Auto-terminate credentials & safety:** Standard RunPod pods automatically inject `RUNPOD_POD_ID` and a pod-scoped `RUNPOD_API_KEY` (used by `runpodctl` and the REST/GraphQL fallback). If your deployment environment does not inject `RUNPOD_API_KEY` (for example, a restricted template or custom host), attach a RunPod Secret (`RUNPOD_API_KEY`) or pass `AUTO_TERMINATE_CMD`. If termination ever fails or is cancelled, the port-`8080` dashboard stays live with a prominent warning banner so you can download receipts and retry or stop the pod manually.

## Building & Publishing

### Via GitHub Actions (Recommended — Native `linux/amd64` to GHCR)
Run the **`Publish 2026/12 B300 Demo Container`** workflow (`.github/workflows/container-2026-12.yml`) from the **Actions** tab (`workflow_dispatch`). After the first push, set the `demos-b300` GHCR package visibility to **Public** so RunPod can pull without credentials.

### Local Build & Test (from `demos` repo root)

```bash
docker build -f 2026/12/container/Dockerfile \
  -t ghcr.io/faberlang/demos-b300:2026-12-v1.33.0 .

# Dry-run without a GPU
docker run --rm ghcr.io/faberlang/demos-b300:2026-12-v1.33.0 --demo all --preset full --dry-run

# Local GPU run with live dashboard on http://localhost:8080
docker run --rm --gpus all -p 8080:8080 -v "$PWD/out:/workspace/out" \
  -e DEMO=stencil -e PRESET=auto -e AUTO_TERMINATE=0 \
  ghcr.io/faberlang/demos-b300:2026-12-v1.33.0
```
