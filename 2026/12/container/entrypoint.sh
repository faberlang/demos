#!/usr/bin/env bash
# One-click RunPod pod & multi-node Instant Cluster entrypoint for Faber 2026/12 demos.
#
# Default one-click behavior (`--auto` or DEMO set):
#   Runs `faber-demo-runner` with live stdout logs, live HTTP viewer on port 8080,
#   and optional auto-terminate after a configurable viewing grace window.
#
# Key environment variables (configure in your RunPod Template):
#   DEMO=all|stencil|flood|exl3|fusion       (comma-separated list allowed; default: all)
#   PRESET=auto|smoke|workstation|full       (default: auto based on detected GPUs/VRAM)
#   AUTO_TERMINATE=1|0                       (default: 1 when RUNPOD_POD_ID is set, else 0)
#   AUTO_TERMINATE_ACTION=remove|stop        (default: remove -> $0/hr; stop preserves /workspace)
#   AUTO_TERMINATE_DELAY_SEC=180             (grace period to inspect logs/HTTP UI; 0 = immediate)
#   AUTO_TERMINATE_CMD="..."                 (optional custom teardown command override)
#   HTTP_PORT=8080                           (0 disables the built-in status web server)
#   OUT_DIR=/workspace/out                   (where REPORT.md & receipt.json are written)
#   HOURLY_RATE=...                          (optional USD/hr rate for cost line in reports)
#
# Multi-node Instant Cluster hook (Faber >= 1.34):
#   When NUM_NODES > 1 with MASTER_ADDR, MASTER_PORT, NODE_RANK:
#   - NODE_RANK > 0 starts `faber worker --join "$MASTER_ADDR:$MASTER_PORT" --device cuda`
#   - NODE_RANK == 0 runs coordinator mode (`--cluster env`)

set -euo pipefail

print_banner() {
    local faber_ver gpu_count gpu_summary
    faber_ver="$(faber --version 2>/dev/null || echo 'unknown')"
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu_count="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
        gpu_summary="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo 'none')"
    else
        gpu_count="0"
        gpu_summary="no NVIDIA driver detected"
    fi
    cat <<EOF
========================================================================
 Faber 2026/12 Reproducible Multi-GPU Demo Container
   Faber:   ${faber_ver}
   GPUs:    ${gpu_count}x (${gpu_summary})
   Demos:   ${DEMOS_ROOT:-/opt/faber-demos}/2026/12
   Output:  ${OUT_DIR:-/workspace/out}
   Viewer:  http://0.0.0.0:${HTTP_PORT:-8080}
========================================================================
EOF
}

# Multi-node RunPod Instant Cluster dispatch (ready for Faber >= 1.34).
if [[ "${NUM_NODES:-1}" =~ ^[0-9]+$ ]] && (( "${NUM_NODES:-1}" > 1 )); then
    : "${MASTER_ADDR:?NUM_NODES>1 requires MASTER_ADDR}"
    : "${MASTER_PORT:?NUM_NODES>1 requires MASTER_PORT}"
    : "${NODE_RANK:?NUM_NODES>1 requires NODE_RANK}"

    if ! faber worker --help 2>&1 | grep -q -- "--join"; then
        echo "[entrypoint] error: multi-node --cluster env / worker --join requires Faber >= 1.34 (installed: $(faber --version 2>/dev/null || echo unknown))" >&2
        exit 2
    fi

    if (( NODE_RANK > 0 )); then
        echo "[entrypoint] starting CUDA cluster worker rank=${NODE_RANK}/${NUM_NODES} joining ${MASTER_ADDR}:${MASTER_PORT}" >&2
        exec faber worker --join "${MASTER_ADDR}:${MASTER_PORT}" --device cuda
    fi

    print_banner
    exec faber-demo-runner --cluster env
fi

# Interactive shell mode.
if [[ "${1:-}" == "--interactive" || "${1:-}" == "bash" || "${1:-}" == "sh" ]]; then
    print_banner
    cat <<'EOF'
Manual commands:
  faber-demo-runner --demo all --preset auto --no-auto-terminate
  faber-demo-runner --demo stencil --preset full --no-auto-terminate
  faber-demo-runner --demo all --preset auto --dry-run
EOF
    exec bash
fi

# Default one-click auto mode.
if [[ $# -eq 0 || "${1:-}" == "--auto" ]]; then
    print_banner
    shift || true
    exec faber-demo-runner "$@"
fi

# Forward explicit runner flags.
if [[ "${1}" == -* || "${1}" == "faber-demo-runner" ]]; then
    if [[ "${1}" == "faber-demo-runner" ]]; then
        shift
    fi
    exec faber-demo-runner "$@"
fi

# Otherwise execute caller-supplied command verbatim (e.g. `docker run ... faber --version`).
exec "$@"
