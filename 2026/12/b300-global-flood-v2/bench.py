#!/usr/bin/env python3
"""Reproducible B300 / CUDA scaling harness for the Faber `global-flood` simulation.

Zero external Python dependencies (Python 3.10+ stdlib only).
Downloads and SHA-256 verifies a prebuilt `faber` binary from
`github.com/faberlang/releases` (no `nvcc`, no PyTorch, no Rust toolchain),
runs the cubed-sphere native-FP64 shallow-water solver across a resolution
ladder, checks every physics conservation oracle (0 ppb area & mass error),
parses `faber --stats-file` telemetry, and writes `REPORT.md` + `receipt.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
SIM_DIR = DEMO_DIR / "sim"
DEFAULT_CACHE_DIR = DEMO_DIR / ".cache"
DEFAULT_OUT_DIR = DEMO_DIR / "out"

RELEASES_BASE = "https://github.com/faberlang/releases/releases/download"
DEFAULT_RELEASE_TAG = "faber-v1.33.0"

# Earth constants (matching sim/src/params.fab)
EARTH_RADIUS_KM = 6371.0
EARTH_AREA_KM2 = 4.0 * math.pi * EARTH_RADIUS_KM * EARTH_RADIUS_KM
GHOST_WIDTH = 2
BYTES_PER_CELL = 508  # 54 * f64 (432 B) + 19 * i32 (76 B)

PRESETS: dict[str, list[int]] = {
    "smoke": [8, 16],
    "quick": [1024, 2048, 4096, 8192],
    "full": [512, 1024, 2048, 4096, 6144, 8192],
}


def target_triple() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "linux" and machine in ("x86_64", "amd64"):
        return "x86_64-unknown-linux-gnu"
    if sys_name == "darwin" and machine in ("arm64", "aarch64"):
        return "aarch64-apple-darwin"
    raise SystemExit(
        f"Unsupported platform {sys_name}/{machine}. "
        "Prebuilt faber binaries ship for x86_64-unknown-linux-gnu and aarch64-apple-darwin."
    )


def estimate_rung(n: int) -> dict[str, Any]:
    p = n + 2 * GHOST_WIDTH
    rows = 6 * p
    cols = p
    padded_cells = rows * cols
    interior_cells = 6 * n * n
    dx_km = math.sqrt(EARTH_AREA_KM2 / interior_cells)
    est_bytes = padded_cells * BYTES_PER_CELL
    est_gb = est_bytes / 1e9
    est_gib = est_bytes / (1024**3)
    if est_gib <= 16:
        tier = "Consumer 16 GB+"
    elif est_gib <= 24:
        tier = "L4 / RTX 4090 (24 GB)"
    elif est_gib <= 80:
        tier = "A100 / H100 (80 GB)"
    elif est_gib <= 141:
        tier = "H200 (141 GB)"
    elif est_gib <= 180:
        tier = "B200 (180 GB)"
    else:
        tier = "B300 (288 GB) single-card"
    return {
        "n": n,
        "label": f"C{n}",
        "rows": rows,
        "cols": cols,
        "interior_cells": interior_cells,
        "padded_cells": padded_cells,
        "dx_km": round(dx_km, 2),
        "est_vram_gb": round(est_gb, 2),
        "est_vram_gib": round(est_gib, 2),
        "tier": tier,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-b300/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-b300/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def ensure_faber(release_tag: str, cache_dir: Path, faber_bin_override: str | None) -> tuple[Path, dict[str, Any]]:
    t0 = time.monotonic()
    if faber_bin_override:
        p = Path(faber_bin_override).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"--faber-bin not found: {p}")
        ver = subprocess.check_output([str(p), "--version"], text=True).strip()
        return p, {
            "source": "override",
            "binary": str(p),
            "version": ver,
            "setup_s": round(time.monotonic() - t0, 3),
        }

    triple = target_triple()
    base = f"{RELEASES_BASE}/{release_tag}"
    meta: dict[str, Any] = {"source": "github-releases", "release_tag": release_tag, "triple": triple}

    if release_tag == "faber-edge":
        edge_meta = json.loads(fetch_bytes(f"{base}/edge-{triple}.json").decode("utf-8"))
        archive_name = edge_meta["archive"]
        checksum_name = edge_meta["checksum"]
        meta["edge_sha"] = edge_meta.get("sha")
        meta["edge_built_at"] = edge_meta.get("built_at")
    else:
        archive_name = f"{release_tag}-{triple}.tar.gz"
        checksum_name = f"{archive_name}.sha256"

    checksum_text = fetch_bytes(f"{base}/{checksum_name}").decode("utf-8").strip()
    expected_sha256 = checksum_text.split()[0].lower()
    meta["archive"] = archive_name
    meta["archive_sha256"] = expected_sha256

    install_dir = cache_dir / f"{release_tag}-{expected_sha256[:12]}"
    cached_bin = install_dir / "faber"
    if not cached_bin.is_file():
        tar_path = cache_dir / archive_name
        if not tar_path.is_file() or sha256_file(tar_path) != expected_sha256:
            print(f"[setup] Downloading {archive_name} ({release_tag})...", flush=True)
            download_file(f"{base}/{archive_name}", tar_path)
            got = sha256_file(tar_path)
            if got != expected_sha256:
                raise SystemExit(f"SHA-256 mismatch for {archive_name}: expected {expected_sha256}, got {got}")
        extract_dir = cache_dir / f"extract-{expected_sha256[:12]}"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            if sys.version_info >= (3, 12):
                tf.extractall(extract_dir, filter="data")
            else:
                tf.extractall(extract_dir)
        found = next((p for p in extract_dir.rglob("faber") if p.is_file() and os.access(p, os.X_OK)), None)
        if found is None:
            raise SystemExit(f"Could not find executable `faber` inside {archive_name}")
        install_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found, cached_bin)
        shutil.rmtree(extract_dir)
        print(f"[setup] Verified SHA-256 {expected_sha256[:16]}... -> {cached_bin}", flush=True)
    else:
        print(f"[setup] Using cached verified binary {cached_bin}", flush=True)

    ver = subprocess.check_output([str(cached_bin), "--version"], text=True).strip()
    meta["version"] = ver
    meta["setup_s"] = round(time.monotonic() - t0, 3)
    return cached_bin, meta


def probe_gpu() -> dict[str, Any] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        mem_mib = float(parts[1]) if len(parts) > 1 else 0.0
        return {
            "name": parts[0],
            "memory_total_mib": int(mem_mib),
            "memory_total_gb": round(mem_mib * 1024 * 1024 / 1e9, 1),
            "memory_total_gib": round(mem_mib / 1024.0, 1),
            "driver_version": parts[2] if len(parts) > 2 else "unknown",
            "compute_cap": parts[3] if len(parts) > 3 else "unknown",
        }
    except Exception:
        return None


def probe_host() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
    }
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        info["ram_gib"] = round(kb / (1024 * 1024), 1)
                        break
    except Exception:
        pass
    return info


def parse_sim_stdout(stdout: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("global-flood,"):
            continue
        parts = line.split(",")
        key = parts[1]
        if key == "grid" and len(parts) >= 9:
            parsed["grid"] = parts[2]
            parsed["ghost"] = int(parts[4])
            parsed["rows"] = int(parts[6])
            parsed["cols"] = int(parts[8])
        elif len(parts) >= 3:
            try:
                parsed[key] = int(parts[2])
            except ValueError:
                parsed[key] = parts[2]
    return parsed


def verify_physics(n: int, steps: int, parsed: dict[str, Any]) -> tuple[bool, str]:
    expected_ghosts = 48 * n
    expected_seams = 24 * n
    checks = [
        ("grid", parsed.get("grid") == f"C{n}"),
        ("steps", parsed.get("steps") == steps),
        ("area-error-ppb==0", parsed.get("area-error-ppb") == 0),
        ("mass-error-ppb==0", parsed.get("mass-error-ppb") == 0),
        ("final-mass-error-ppb==0", parsed.get("final-mass-error-ppb") == 0),
        (f"edge-ghosts-ok=={expected_ghosts}", parsed.get("edge-ghosts-ok") == expected_ghosts),
        (f"seam-faces-ok=={expected_seams}", parsed.get("seam-faces-ok") == expected_seams),
    ]
    failed = [name for name, ok in checks if not ok]
    if failed:
        return False, "FAILED: " + ", ".join(failed)
    return True, "EXACT (0 ppb)"


@dataclass
class PointRun:
    steps: int
    rc: int
    wall_s: float
    execution_ms: float
    gpu_busy_ms: float
    ptx_compile_ms: float
    cuda_load_ms: float
    peak_allocated_bytes: int
    uploaded_bytes: int
    downloaded_bytes: int
    gpu_launches: int
    cpu_launches: int
    physics_ok: bool
    physics_verdict: str
    faber_commit: str
    error_note: str = ""


def run_point(
    faber_bin: Path,
    device: str,
    threads: int | None,
    n: int,
    steps: int,
    stats_path: Path,
) -> PointRun:
    cmd = [str(faber_bin), "run", "--device", device, "--stats-file", str(stats_path)]
    if device == "cpu" and threads is not None:
        cmd.extend(["--threads", str(threads)])
    cmd.extend([str(SIM_DIR), "--", str(steps), str(n)])

    if stats_path.exists():
        stats_path.unlink()

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.monotonic() - t0

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        err_msg = " | ".join(err_tail)
        return PointRun(
            steps=steps,
            rc=proc.returncode,
            wall_s=round(wall_s, 4),
            execution_ms=0.0,
            gpu_busy_ms=0.0,
            ptx_compile_ms=0.0,
            cuda_load_ms=0.0,
            peak_allocated_bytes=0,
            uploaded_bytes=0,
            downloaded_bytes=0,
            gpu_launches=0,
            cpu_launches=0,
            physics_ok=False,
            physics_verdict=f"EXIT {proc.returncode}",
            faber_commit="",
            error_note=err_msg[:300],
        )

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    dev = stats.get("device", {})
    rt = dev.get("runtime", {})
    cold = stats.get("cold_start", {})
    parsed = parse_sim_stdout(proc.stdout)
    ok, verdict = verify_physics(n, steps, parsed)

    return PointRun(
        steps=steps,
        rc=0,
        wall_s=round(wall_s, 4),
        execution_ms=round(dev.get("execution_ns", 0) / 1e6, 3),
        gpu_busy_ms=round(dev.get("gpu_busy_ns", 0) / 1e6, 3),
        ptx_compile_ms=round(cold.get("ptx_compile_ns", 0) / 1e6, 3),
        cuda_load_ms=round(cold.get("cuda_driver_module_load_ns", 0) / 1e6, 3),
        peak_allocated_bytes=int(rt.get("peak_allocated_bytes", 0)),
        uploaded_bytes=int(dev.get("uploaded_bytes", 0)),
        downloaded_bytes=int(dev.get("downloaded_bytes", 0)),
        gpu_launches=int(rt.get("gpu_launch_count", 0)),
        cpu_launches=int(rt.get("cpu_launch_count", 0)),
        physics_ok=ok,
        physics_verdict=verdict,
        faber_commit=str(stats.get("faber", {}).get("commit", "")),
    )


def fmt_cells(cells: int) -> str:
    if cells >= 1_000_000:
        return f"{cells / 1e6:.2f}M"
    return f"{cells:,}"


def fmt_bytes_gb(nbytes: int) -> str:
    if nbytes < 100_000_000:
        return f"{nbytes / 1e6:.2f} MB"
    return f"{nbytes / 1e9:.2f} GB"


def fmt_cost(seconds: float, hourly_rate: float | None) -> str:
    if hourly_rate is None:
        return "—"
    usd = (seconds / 3600.0) * hourly_rate
    if usd < 0.01:
        return f"{usd * 100.0:.3f}¢"
    if usd < 1.0:
        return f"{usd * 100.0:.2f}¢"
    return f"${usd:.2f}"


def render_markdown(receipt: dict[str, Any]) -> str:
    gpu = receipt.get("gpu")
    host = receipt.get("host", {})
    faber = receipt.get("faber", {})
    rate = receipt.get("hourly_rate_usd")
    device = receipt["device"]
    total_wall = receipt["total_wall_s"]

    lines: list[str] = []
    lines.append("# Faber `global-flood` Scaling Receipt")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`")
    lines.append(f"- **Device:** `{device}`")
    if gpu:
        lines.append(
            f"- **GPU:** `{gpu['name']}` ({gpu['memory_total_gib']} GiB / {gpu['memory_total_gb']} GB, "
            f"SM {gpu['compute_cap']}, driver `{gpu['driver_version']}`)"
        )
    lines.append(f"- **Host:** `{host.get('os', 'unknown')}` ({host.get('cpu_count', '?')} CPUs)")
    commit_str = receipt.get("faber_commit") or faber.get("edge_sha") or "unknown"
    lines.append(f"- **Faber:** `{faber.get('version', 'unknown')}` (commit `{commit_str[:12]}`)")
    lines.append(f"- **Setup time (download + verify):** `{faber.get('setup_s', 0):.2f} s`")
    lines.append(f"- **Total sweep wall time:** `{total_wall:.2f} s`")
    if rate is not None:
        lines.append(
            f"- **RunPod rate:** `${rate:.2f}/hr` → **Total sweep cost: `{fmt_cost(total_wall, rate)}`**"
        )
    lines.append("")

    metric_col = "GPU ms/step" if device == "cuda" else "Exec ms/step"
    lines.append(
        f"| Rung | Grid Δx | Cells | Peak VRAM | Host H2D / D2H | {metric_col} | Throughput | Physics Oracle | Wall (hi) | Run Cost |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")

    for r in receipt["rungs"]:
        if r["status"] == "skipped_vram":
            lines.append(
                f"| `{r['label']}` | {r['dx_km']:.2f} km | {fmt_cells(r['padded_cells'])} | "
                f"~{r['est_vram_gb']:.1f} GB | — | — | — | Skipped (> GPU VRAM) | — | — |"
            )
            continue
        if r["status"] != "ok":
            lines.append(
                f"| `{r['label']}` | {r['dx_km']:.2f} km | {fmt_cells(r['padded_cells'])} | "
                f"~{r['est_vram_gb']:.1f} GB | — | — | — | `{r['status']}` | {r.get('hi_wall_s', 0):.2f}s | — |"
            )
            continue
        vram_str = fmt_bytes_gb(r["peak_allocated_bytes"])
        h2d_d2h = f"{r['uploaded_bytes']} B / {r['downloaded_bytes']} B"
        ms_step = r["slope_gpu_ms_per_step"] if device == "cuda" and r["slope_gpu_ms_per_step"] > 0 else r["slope_exec_ms_per_step"]
        mcells = r["mcells_per_s"]
        cost_str = fmt_cost(r["hi_wall_s"], rate)
        lines.append(
            f"| `{r['label']}` | {r['dx_km']:.2f} km | {fmt_cells(r['padded_cells'])} | "
            f"**{vram_str}** | {h2d_d2h} | **{ms_step:.2f} ms** | {mcells:,.1f} Mcells/s | "
            f"{r['physics_verdict']} | {r['hi_wall_s']:.2f}s | {cost_str} |"
        )

    lines.append("")
    lines.append(
        "> Steady-state `ms/step` is computed from the 2-point step slope "
        f"(`steps={receipt['steps_lo']}` vs `steps={receipt['steps_hi']}`), removing cold PTX compile and on-device grid initialization."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Faber global-flood B300 / CUDA scaling harness")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="full", help="Resolution preset")
    p.add_argument("--rungs", type=str, default=None, help="Comma-separated N values (overrides --preset)")
    p.add_argument("--steps-lo", type=int, default=10, help="Low step count for 2-point slope")
    p.add_argument("--steps-hi", type=int, default=30, help="High step count for 2-point slope")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device")
    p.add_argument("--threads", type=int, default=None, help="CPU worker threads when --device cpu")
    p.add_argument("--release", type=str, default=DEFAULT_RELEASE_TAG, help="faberlang/releases tag (default: faber-v1.33.0)")
    p.add_argument("--faber-bin", type=str, default=None, help="Path to an existing faber binary")
    p.add_argument("--hourly-rate", type=float, default=None, help="GPU hourly rate in USD for cost reporting")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Binary cache directory")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for REPORT.md and receipt.json")
    p.add_argument("--continue-on-oom", action="store_true", help="Skip rungs larger than detected GPU VRAM instead of failing")
    p.add_argument("--dry-run", action="store_true", help="Print planned rungs and VRAM estimates without executing")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.steps_hi <= args.steps_lo:
        raise SystemExit("--steps-hi must be strictly greater than --steps-lo")

    rungs_n = [int(x.strip()) for x in args.rungs.split(",") if x.strip()] if args.rungs else list(PRESETS[args.preset])
    gpu = probe_gpu()
    host = probe_host()
    device = ("cuda" if gpu is not None else "cpu") if args.device == "auto" else args.device

    if args.dry_run:
        print(f"Planned sweep: device={device}, steps={args.steps_lo} -> {args.steps_hi}, release={args.release}")
        if gpu:
            print(f"Detected GPU: {gpu['name']} ({gpu['memory_total_gib']} GiB / {gpu['memory_total_gb']} GB, SM {gpu['compute_cap']})")
        print("")
        print(f"{'Rung':<8} {'Grid Δx':>10} {'Padded Cells':>14} {'Est VRAM':>11}  {'Tier'}")
        print("-" * 72)
        for n in rungs_n:
            est = estimate_rung(n)
            print(f"{est['label']:<8} {est['dx_km']:>7.2f} km {est['padded_cells']:>14,} {est['est_vram_gb']:>8.2f} GB  {est['tier']}")
        return 0

    sweep_t0 = time.monotonic()
    faber_bin, faber_meta = ensure_faber(args.release, args.cache_dir, args.faber_bin)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = args.out_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    gpu_vram_limit_gb = (gpu["memory_total_gb"] * 0.94) if (device == "cuda" and gpu and gpu["memory_total_gb"] > 0) else None

    results: list[dict[str, Any]] = []
    faber_commit = ""
    any_failure = False

    for n in rungs_n:
        est = estimate_rung(n)
        if args.continue_on_oom and gpu_vram_limit_gb is not None and est["est_vram_gb"] > gpu_vram_limit_gb:
            print(
                f"[skip] {est['label']} (~{est['est_vram_gb']:.1f} GB) exceeds detected GPU VRAM ({gpu['memory_total_gb']:.1f} GB)",
                flush=True,
            )
            results.append({**est, "status": "skipped_vram"})
            continue

        print(
            f"[run] {est['label']} (Δx={est['dx_km']:.2f} km, {est['padded_cells']:,} cells, ~{est['est_vram_gb']:.2f} GB) "
            f"on {device}...",
            flush=True,
        )
        lo = run_point(faber_bin, device, args.threads, n, args.steps_lo, stats_dir / f"c{n}-s{args.steps_lo}.json")
        if lo.rc != 0 or not lo.physics_ok:
            any_failure = True
            print(f"  [FAIL lo] rc={lo.rc} verdict={lo.physics_verdict} {lo.error_note}", flush=True)
            results.append({**est, "status": "failed", "lo": asdict(lo), "hi_wall_s": lo.wall_s})
            if not args.continue_on_oom:
                break
            continue

        hi = run_point(faber_bin, device, args.threads, n, args.steps_hi, stats_dir / f"c{n}-s{args.steps_hi}.json")
        if hi.rc != 0 or not hi.physics_ok:
            any_failure = True
            print(f"  [FAIL hi] rc={hi.rc} verdict={hi.physics_verdict} {hi.error_note}", flush=True)
            results.append({**est, "status": "failed", "lo": asdict(lo), "hi": asdict(hi), "hi_wall_s": hi.wall_s})
            if not args.continue_on_oom:
                break
            continue

        if hi.faber_commit:
            faber_commit = hi.faber_commit

        dsteps = args.steps_hi - args.steps_lo
        slope_gpu_ms = max(0.0, (hi.gpu_busy_ms - lo.gpu_busy_ms) / dsteps)
        slope_exec_ms = max(0.0, (hi.execution_ms - lo.execution_ms) / dsteps)
        slope_wall_ms = max(0.0, ((hi.wall_s - lo.wall_s) * 1000.0) / dsteps)
        primary_ms = slope_gpu_ms if (device == "cuda" and slope_gpu_ms > 0) else slope_exec_ms
        mcells_per_s = (est["padded_cells"] / (primary_ms / 1000.0) / 1e6) if primary_ms > 0 else 0.0

        row = {
            **est,
            "status": "ok",
            "peak_allocated_bytes": hi.peak_allocated_bytes,
            "uploaded_bytes": hi.uploaded_bytes,
            "downloaded_bytes": hi.downloaded_bytes,
            "ptx_compile_ms": hi.ptx_compile_ms,
            "cuda_load_ms": hi.cuda_load_ms,
            "slope_gpu_ms_per_step": round(slope_gpu_ms, 3),
            "slope_exec_ms_per_step": round(slope_exec_ms, 3),
            "slope_wall_ms_per_step": round(slope_wall_ms, 3),
            "mcells_per_s": round(mcells_per_s, 2),
            "hi_wall_s": hi.wall_s,
            "physics_verdict": hi.physics_verdict,
            "lo": asdict(lo),
            "hi": asdict(hi),
        }
        results.append(row)
        print(
            f"  [ok] peak={hi.peak_allocated_bytes/1e9:.2f} GB | "
            f"H2D={hi.uploaded_bytes}B D2H={hi.downloaded_bytes}B | "
            f"slope={primary_ms:.2f} ms/step ({mcells_per_s:,.1f} Mcells/s) | {hi.physics_verdict}",
            flush=True,
        )

    total_wall_s = round(time.monotonic() - sweep_t0, 3)
    receipt = {
        "schema_version": 1,
        "demo": "2026/12/b300-global-flood",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device,
        "gpu": gpu,
        "host": host,
        "faber": faber_meta,
        "faber_commit": faber_commit,
        "steps_lo": args.steps_lo,
        "steps_hi": args.steps_hi,
        "hourly_rate_usd": args.hourly_rate,
        "total_wall_s": total_wall_s,
        "rungs": results,
    }

    receipt_path = args.out_dir / "receipt.json"
    report_path = args.out_dir / "REPORT.md"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    report_md = render_markdown(receipt)
    report_path.write_text(report_md, encoding="utf-8")

    print("\n" + report_md)
    print(f"Wrote {report_path} and {receipt_path}")
    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
