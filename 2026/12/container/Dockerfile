# Slim, point-in-time Faber 2026/12 B300 Demo Container (~200 MB compressed).
#
# Zero CUDA Toolkit, zero nvcc, zero PyTorch: Faber's CUDA runtime dynamically
# loads `libcuda.so.1` from the NVIDIA Container Toolkit host mount and emits
# PTX directly for the NVIDIA driver JIT.
#
# Build from the `faberlang/demos` repository root:
#   docker build -f 2026/12/container/Dockerfile \
#     -t ghcr.io/faberlang/demos-b300:2026-12-v1.33.0 .

FROM ubuntu:24.04

ARG FABER_VERSION=1.33.0
ARG FABER_SHA256=0cf85f787f305f29cae47db99f79059da0690cbf27f0dd7f95775f16b66fcb7f
ARG FABER_BASE_URL=https://github.com/faberlang/releases/releases/download
ARG RUNPODCTL_VERSION=3.1.1
ARG RUNPODCTL_SHA256=ae0a2e5ff723c8fceb609e7120dfcaa4d681bf3015adc74141812a21f2bb9486

LABEL org.opencontainers.image.title="Faber 2026/12 Multi-GPU B300 Demos (v1.33.0)" \
      org.opencontainers.image.description="One-click reproducible Faber v1.33.0 demos: NVLink Stencil, Global Flood, EXL3 Quantization, and Fusion Containment with live port-8080 viewer and optional RunPod auto-terminate." \
      org.opencontainers.image.source="https://github.com/faberlang/demos" \
      org.opencontainers.image.version="2026-12-v${FABER_VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0 OR MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    FABER_VERSION="${FABER_VERSION}" \
    FABER_BIN=/usr/local/bin/faber \
    DEMOS_ROOT=/opt/faber-demos \
    OUT_DIR=/workspace/out \
    HTTP_PORT=8080 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        python3 \
        tar \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Faber binary with strict SHA-256 verification.
RUN set -eu; \
    archive="faber-v${FABER_VERSION}-x86_64-unknown-linux-gnu.tar.gz"; \
    url="${FABER_BASE_URL}/faber-v${FABER_VERSION}/${archive}"; \
    tmp="$(mktemp -d)"; \
    curl -fsSL "${url}" -o "${tmp}/${archive}"; \
    echo "${FABER_SHA256}  ${tmp}/${archive}" | sha256sum -c -; \
    tar -xzf "${tmp}/${archive}" -C "${tmp}" bin/faber; \
    install -m 0755 "${tmp}/bin/faber" /usr/local/bin/faber; \
    ln -s /usr/local/bin/faber /usr/local/bin/fsh; \
    rm -rf "${tmp}"; \
    /usr/local/bin/faber --version

# Install pinned runpodctl binary for reliable auto-terminate inside bare Ubuntu pods.
RUN set -eu; \
    url="https://github.com/runpod/runpodctl/releases/download/v${RUNPODCTL_VERSION}/runpodctl-linux-amd64"; \
    tmp="$(mktemp -d)"; \
    curl -fsSL "${url}" -o "${tmp}/runpodctl"; \
    echo "${RUNPODCTL_SHA256}  ${tmp}/runpodctl" | sha256sum -c -; \
    install -m 0755 "${tmp}/runpodctl" /usr/local/bin/runpodctl; \
    rm -rf "${tmp}"

RUN mkdir -p /opt/faber-demos/2026/12 /workspace/out

# Copy the four frozen v1.33.0 demos verbatim (self-contained sim/ + bench.py).
COPY 2026/12/b300-8x-nvlink-stencil-v2 /opt/faber-demos/2026/12/b300-8x-nvlink-stencil-v2
COPY 2026/12/b300-global-flood-v2 /opt/faber-demos/2026/12/b300-global-flood-v2
COPY 2026/12/b300-8x-exl3-quantization /opt/faber-demos/2026/12/b300-8x-exl3-quantization
COPY 2026/12/b300-8x-fusion-containment /opt/faber-demos/2026/12/b300-8x-fusion-containment

# Install orchestrator + live HTTP results viewer and cluster-ready entrypoint.
COPY 2026/12/container/demo-runner.py /usr/local/bin/faber-demo-runner
COPY 2026/12/container/entrypoint.sh /usr/local/bin/faber-demo-entrypoint
RUN chmod 0755 /usr/local/bin/faber-demo-runner /usr/local/bin/faber-demo-entrypoint

WORKDIR /opt/faber-demos
EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/faber-demo-entrypoint"]
CMD ["--auto"]
