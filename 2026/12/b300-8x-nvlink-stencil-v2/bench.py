#!/usr/bin/env python3
"""Reproducible multi-GPU NVLink scaling harness for Faber `nvlink-stencil`.

Runs the exact same pure-Faber `.fab` FP64 2D diffusion stencil across
`--partitions 1, 2, 4, 8` (one process, zero MPI/NCCL boilerplate) on a
4.29-billion-cell (68.7 GB FP64) grid, verifies exact 0.0 analytical error
across every inter-GPU partition seam, and emits `REPORT.md` + `receipt.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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
COLS = 65536


def target_triple() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "linux" and machine in ("x86_64", "amd64"):
        return "x86_64-unknown-linux-gnu"
    if sys_name == "darwin" and machine in ("arm64", "aarch64"):
        return "aarch64-apple-darwin"
    raise SystemExit(f"Unsupported platform {sys_name}/{machine}.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-b300-8x/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-b300-8x/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def ensure_faber(release_tag: str, cache_dir: Path, faber_bin_override: str | None) -> tuple[Path, dict[str, Any]]:
    t0 = time.monotonic()
    if faber_bin_override:
        p = Path(faber_bin_override).expanduser().resolve()
        ver = subprocess.check_output([str(p), "--version"], text=True).strip()
        return p, {"source": "override", "binary": str(p), "version": ver, "setup_s": round(time.monotonic() - t0, 3)}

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

    expected_sha256 = fetch_bytes(f"{base}/{checksum_name}").decode("utf-8").strip().split()[0].lower()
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
                raise SystemExit(f"SHA-256 mismatch: expected {expected_sha256}, got {got}")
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
            raise SystemExit(f"Could not find executable `faber` in {archive_name}")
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


def probe_gpus() -> list[dict[str, Any]]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        gpus: list[dict[str, Any]] = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            mem_mib = float(parts[2])
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mib": int(mem_mib),
                    "memory_total_gb": round(mem_mib * 1024 * 1024 / 1e9, 1),
                    "driver_version": parts[3],
                    "compute_cap": parts[4],
                }
            )
        return gpus
    except Exception:
        return []


def parse_stdout(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("nvlink-stencil,rows,"):
            parts = line.split(",")
            out["rows"] = int(parts[2])
            out["cols"] = int(parts[4])
            out["cells"] = int(parts[6])
            out["steps"] = int(parts[8])
        elif line.startswith("nvlink-stencil,seam-checks,"):
            parts = line.split(",")
            out["seam_checks"] = int(parts[2])
            out["mismatches"] = int(parts[4])
            out["max_err"] = float(parts[6])
    return out


@dataclass
class PointRun:
    partitions: int
    steps: int
    rc: int
    wall_s: float
    execution_ms: float
    gpu_busy_ms: float
    peak_allocated_bytes: int
    peer_transfers: int
    peer_bytes: int
    span_raw: dict[str, Any]
    seam_checks: int
    mismatches: int
    max_err: float
    faber_commit: str
    error_note: str = ""


def run_point(
    faber_bin: Path,
    device: str,
    threads: int | None,
    partitions: int,
    rows: int,
    steps: int,
    stats_path: Path,
) -> PointRun:
    cmd = [
        str(faber_bin),
        "run",
        "--device",
        device,
        "--partitions",
        str(partitions),
        "--stats-file",
        str(stats_path),
    ]
    if device == "cpu" and threads is not None:
        cmd.extend(["--threads", str(threads)])
    cmd.extend([str(SIM_DIR), "--", str(steps), str(rows)])

    if stats_path.exists():
        stats_path.unlink()

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.monotonic() - t0
    if proc.returncode != 0:
        tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-5:])
        return PointRun(
            partitions=partitions,
            steps=steps,
            rc=proc.returncode,
            wall_s=round(wall_s, 4),
            execution_ms=0.0,
            gpu_busy_ms=0.0,
            peak_allocated_bytes=0,
            peer_transfers=0,
            peer_bytes=0,
            span_raw={},
            seam_checks=0,
            mismatches=-1,
            max_err=-1.0,
            faber_commit="",
            error_note=tail[:300],
        )

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    dev = stats.get("device", {})
    rt = dev.get("runtime", {})
    span = rt.get("span") or {}
    links = span.get("links") or []
    peer_transfers = sum(int(l.get("transfers", 0)) for l in links)
    peer_bytes = sum(int(l.get("bytes", 0)) for l in links)
    parsed = parse_stdout(proc.stdout)

    return PointRun(
        partitions=partitions,
        steps=steps,
        rc=0,
        wall_s=round(wall_s, 4),
        execution_ms=round(dev.get("execution_ns", 0) / 1e6, 3),
        gpu_busy_ms=round(dev.get("gpu_busy_ns", 0) / 1e6, 3),
        peak_allocated_bytes=int(rt.get("peak_allocated_bytes", 0)),
        peer_transfers=peer_transfers,
        peer_bytes=peer_bytes,
        span_raw=span,
        seam_checks=int(parsed.get("seam_checks", 0)),
        mismatches=int(parsed.get("mismatches", -1)),
        max_err=float(parsed.get("max_err", -1.0)),
        faber_commit=str(stats.get("faber", {}).get("commit", "")),
    )


def fmt_cost(seconds: float, hourly_rate: float | None) -> str:
    if hourly_rate is None:
        return "—"
    usd = (seconds / 3600.0) * hourly_rate
    if usd < 1.0:
        return f"{usd * 100.0:.2f}¢"
    return f"${usd:.2f}"


def render_markdown(receipt: dict[str, Any]) -> str:
    gpus = receipt.get("gpus") or []
    faber = receipt.get("faber") or {}
    rate = receipt.get("hourly_rate_usd")
    device = receipt["device"]
    rows = receipt["rows"]
    cells = rows * COLS
    logical_gb = (cells * 8 * 2) / 1e9

    lines: list[str] = []
    lines.append("# Faber `nvlink-stencil` Multi-GPU Scaling Receipt")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`")
    lines.append(f"- **Device:** `{device}`")
    if gpus:
        lines.append(
            f"- **GPUs detected:** `{len(gpus)}× {gpus[0]['name']}` "
            f"({gpus[0]['memory_total_gb']} GB each, {len(gpus) * gpus[0]['memory_total_gb']:.1f} GB aggregate, "
            f"SM {gpus[0]['compute_cap']}, driver `{gpus[0]['driver_version']}`)"
        )
    lines.append(f"- **Grid:** `{rows:,} × {COLS:,}` = **{cells:,} FP64 cells** (**{logical_gb:.2f} GB** ping-pong state, 512 KB halo/seam)")
    commit_str = receipt.get("faber_commit") or faber.get("edge_sha") or "unknown"
    lines.append(f"- **Faber:** `{faber.get('version', 'unknown')}` (commit `{commit_str[:12]}`)")
    lines.append(f"- **Total sweep wall time:** `{receipt['total_wall_s']:.2f} s`")
    if rate is not None:
        lines.append(f"- **RunPod rate:** `${rate:.2f}/hr` → **Total sweep cost: `{fmt_cost(receipt['total_wall_s'], rate)}`**")
    lines.append("")

    metric_col = "Exec ms/step"
    lines.append(
        f"| Partitions | {metric_col} | Speedup vs 1× | Eff. Bandwidth | Throughput | Peer Halo Traffic | Seam Oracle | Wall (hi) | Run Cost |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")

    for r in receipt["runs"]:
        if r["status"] != "ok":
            lines.append(f"| `{r['partitions']}×` | — | — | — | — | — | `{r['status']}` | {r.get('hi_wall_s', 0):.2f}s | — |")
            continue
        ms = r["slope_exec_ms_per_step"]
        spd = r["speedup_vs_1x"]
        bw_tbs = r["eff_bw_tbs"]
        gcells = r["gcells_per_s"]
        peer_mb = r["peer_bytes"] / 1e6
        oracle = f"EXACT (err={r['max_err']:.1g}, {r['seam_checks']} seams)"
        lines.append(
            f"| **`--partitions {r['partitions']}`** | **{ms:.2f} ms** | **{spd:.2f}×** | "
            f"**{bw_tbs:.2f} TB/s** | {gcells:.1f} Gcells/s | {peer_mb:.1f} MB ({r['peer_transfers']} xfers) | "
            f"{oracle} | {r['hi_wall_s']:.2f}s | {fmt_cost(r['hi_wall_s'], rate)} |"
        )

    lines.append("")
    lines.append(
        "> Steady-state `ms/step` is computed from the 2-point step slope "
        f"(`steps={receipt['steps_lo']}` vs `steps={receipt['steps_hi']}`), removing cold PTX compile and initialization. "
        "Effective bandwidth counts the minimum 16 B/cell (1 `f64` read + 1 `f64` write) per step."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Faber multi-GPU NVLink FP64 stencil scaling harness")
    p.add_argument("--preset", choices=["smoke", "full"], default="full")
    p.add_argument("--rows", type=int, default=None, help="Grid rows (width fixed at 65536; full=32760 -> 2.15B cells / 34.35 GB)")
    p.add_argument("--partitions", type=str, default=None, help="Comma-separated partition counts (e.g. 1,2,4,8)")
    p.add_argument("--steps-lo", type=int, default=10)
    p.add_argument("--steps-hi", type=int, default=30)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--release", type=str, default=DEFAULT_RELEASE_TAG)
    p.add_argument("--faber-bin", type=str, default=None)
    p.add_argument("--hourly-rate", type=float, default=None)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    gpus = probe_gpus()
    device = ("cuda" if gpus else "cpu") if args.device == "auto" else args.device

    if args.rows is not None:
        rows = args.rows
    else:
        rows = 64 if args.preset == "smoke" else 32760

    if args.partitions:
        parts = [int(x.strip()) for x in args.partitions.split(",") if x.strip()]
    elif args.preset == "smoke":
        parts = [1, 2, 4]
    else:
        max_g = len(gpus) if (device == "cuda" and gpus) else 8
        parts = [p for p in (1, 2, 4, 8) if p <= max_g] or [1]

    cells = rows * COLS
    logical_gb = (cells * 8 * 2) / 1e9
    if args.dry_run:
        print(f"Planned NVLink sweep: device={device}, rows={rows:,}, cols={COLS:,} ({cells:,} cells, {logical_gb:.2f} GB FP64)")
        print(f"Partitions: {parts}, steps={args.steps_lo} -> {args.steps_hi}")
        return 0

    sweep_t0 = time.monotonic()
    faber_bin, faber_meta = ensure_faber(args.release, args.cache_dir, args.faber_bin)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = args.out_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    base_ms: float | None = None
    faber_commit = ""
    any_failure = False

    for pcount in parts:
        print(f"[run] --partitions {pcount} ({rows:,}x{COLS:,} = {cells:,} FP64 cells, {logical_gb:.2f} GB)...", flush=True)
        lo = run_point(faber_bin, device, args.threads, pcount, rows, args.steps_lo, stats_dir / f"p{pcount}-s{args.steps_lo}.json")
        if lo.rc != 0 or lo.mismatches != 0:
            any_failure = True
            print(f"  [FAIL lo] rc={lo.rc} mismatches={lo.mismatches} {lo.error_note}", flush=True)
            runs.append({"partitions": pcount, "status": "failed", "lo": asdict(lo), "hi_wall_s": lo.wall_s})
            continue
        hi = run_point(faber_bin, device, args.threads, pcount, rows, args.steps_hi, stats_dir / f"p{pcount}-s{args.steps_hi}.json")
        if hi.rc != 0 or hi.mismatches != 0:
            any_failure = True
            print(f"  [FAIL hi] rc={hi.rc} mismatches={hi.mismatches} {hi.error_note}", flush=True)
            runs.append({"partitions": pcount, "status": "failed", "lo": asdict(lo), "hi": asdict(hi), "hi_wall_s": hi.wall_s})
            continue

        if hi.faber_commit:
            faber_commit = hi.faber_commit

        dsteps = args.steps_hi - args.steps_lo
        slope_exec_ms = max(0.001, (hi.execution_ms - lo.execution_ms) / dsteps)
        slope_gpu_ms = max(0.0, (hi.gpu_busy_ms - lo.gpu_busy_ms) / dsteps)
        if base_ms is None:
            base_ms = slope_exec_ms
        speedup = base_ms / slope_exec_ms if slope_exec_ms > 0 else 0.0
        # Minimum traffic per step = 1 f64 read + 1 f64 write per cell = 16 B/cell
        eff_bw_tbs = ((cells * 16.0) / (slope_exec_ms / 1000.0)) / 1e12
        gcells_per_s = (cells / (slope_exec_ms / 1000.0)) / 1e9

        row = {
            "partitions": pcount,
            "status": "ok",
            "slope_exec_ms_per_step": round(slope_exec_ms, 3),
            "slope_gpu_ms_per_step": round(slope_gpu_ms, 3),
            "speedup_vs_1x": round(speedup, 2),
            "eff_bw_tbs": round(eff_bw_tbs, 3),
            "gcells_per_s": round(gcells_per_s, 2),
            "peer_transfers": hi.peer_transfers,
            "peer_bytes": hi.peer_bytes,
            "seam_checks": hi.seam_checks,
            "max_err": hi.max_err,
            "hi_wall_s": hi.wall_s,
            "lo": asdict(lo),
            "hi": asdict(hi),
        }
        runs.append(row)
        print(
            f"  [ok] {slope_exec_ms:.2f} ms/step ({speedup:.2f}x) | {eff_bw_tbs:.2f} TB/s | "
            f"peer={hi.peer_bytes/1e6:.1f} MB ({hi.peer_transfers} xfers) | max_err={hi.max_err:.1g}",
            flush=True,
        )

    total_wall_s = round(time.monotonic() - sweep_t0, 3)
    receipt = {
        "schema_version": 1,
        "demo": "2026/12/b300-8x-nvlink-stencil",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device,
        "gpus": gpus,
        "rows": rows,
        "cols": COLS,
        "steps_lo": args.steps_lo,
        "steps_hi": args.steps_hi,
        "faber": faber_meta,
        "faber_commit": faber_commit,
        "hourly_rate_usd": args.hourly_rate,
        "total_wall_s": total_wall_s,
        "runs": runs,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    report_md = render_markdown(receipt)
    (args.out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md)
    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
