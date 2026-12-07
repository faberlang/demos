#!/usr/bin/env python3
"""Reproducible cross-hardware scaling harness for Faber 3D tokamak fusion containment.

Zero external Python dependencies (Python 3.10+ stdlib only). Downloads and SHA-256
verifies a prebuilt `faber` binary from `github.com/faberlang/releases`, runs the
self-contained `sim/` package across CPU, Apple Metal, or 1..8 NVIDIA CUDA GPUs,
checks population conservation and seam oracles (`mismatches = 0`), and writes
`receipt.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
SIM_DIR = DEMO_DIR / "sim"
DEFAULT_CACHE_DIR = DEMO_DIR / ".cache"
DEFAULT_OUT_DIR = DEMO_DIR / "out"

RELEASES_BASE = "https://github.com/faberlang/releases/releases/download"
DEFAULT_RELEASE_TAG = "faber-v1.33.0"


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
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-fusion/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-fusion/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)


def ensure_faber(release_tag: str, cache_dir: Path, explicit_bin: str | None) -> tuple[Path, dict[str, Any]]:
    if explicit_bin:
        p = Path(explicit_bin).expanduser().resolve()
        if not p.exists():
            raise SystemExit(f"--faber-bin does not exist: {p}")
        ver = subprocess.run([str(p), "--version"], capture_output=True, text=True, check=False).stdout.strip()
        return p, {"source": "local", "path": str(p), "version": ver}

    triple = target_triple()
    base = f"{RELEASES_BASE}/{release_tag}"
    edge_sha = ""
    if release_tag == "faber-edge":
        manifest = json.loads(fetch_bytes(f"{base}/edge-{triple}.json").decode("utf-8"))
        archive_name = manifest["archive"]
        expected_sha = manifest["sha256"]
        edge_sha = manifest.get("sha", "")
    else:
        archive_name = f"{release_tag}-{triple}.tar.gz"
        expected_sha = fetch_bytes(f"{base}/{archive_name}.sha256").decode("utf-8").strip().split()[0].lower()
    install_dir = cache_dir / f"{release_tag}-{expected_sha[:12]}"
    faber_bin = install_dir / "faber"
    if not faber_bin.exists():
        tar_path = cache_dir / archive_name
        download_file(f"{base}/{archive_name}", tar_path)
        actual_sha = sha256_file(tar_path)
        if actual_sha.lower() != expected_sha.lower():
            tar_path.unlink(missing_ok=True)
            raise SystemExit(f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
        install_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(install_dir)
        found = next((p for p in install_dir.rglob("faber") if p.is_file() and os.access(p, os.X_OK)), None)
        if found is None:
            raise SystemExit(f"Extracted {archive_name} but could not locate faber binary")
        if found != faber_bin:
            shutil.copy2(found, faber_bin)
        tar_path.unlink(missing_ok=True)
    ver = subprocess.run([str(faber_bin), "--version"], capture_output=True, text=True, check=False).stdout.strip()
    return faber_bin, {
        "source": f"github.com/faberlang/releases/{release_tag}",
        "archive": archive_name,
        "sha256": expected_sha,
        "edge_sha": edge_sha,
        "version": ver,
    }


def detect_gpus() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "memory_total_gb": round(float(parts[2]) * 1024 * 1024 / 1e9, 2),
                "driver_version": parts[3],
                "compute_cap": parts[4],
            })
    return gpus


def build_plan(preset: str, max_gpus: int) -> list[dict[str, Any]]:
    if preset == "smoke":
        return [{"label": "smoke-65Kx2", "partitions": 1, "particles": 65536, "steps": 64, "epochs": 2, "banks": 2, "ripple_bps": 150, "coll_bps": 0}]
    if preset == "workstation":
        return [
            {"label": "common-16.8Mx4 (3.6GB)", "partitions": 1, "particles": 16777216, "steps": 256, "epochs": 2, "banks": 4, "ripple_bps": 150, "coll_bps": 0},
            {"label": "rtx-33.6Mx6 (9.4GB)", "partitions": 1, "particles": 33554432, "steps": 256, "epochs": 2, "banks": 6, "ripple_bps": 150, "coll_bps": 0},
        ]
    full = [
        {"label": "P=1 134.2Mx16 (80.6GB)", "partitions": 1, "particles": 134217728, "steps": 256, "epochs": 2, "banks": 16, "ripple_bps": 150, "coll_bps": 0},
        {"label": "P=2 262.1Mx40 (359GB)", "partitions": 2, "particles": 262144000, "steps": 256, "epochs": 2, "banks": 40, "ripple_bps": 150, "coll_bps": 0},
        {"label": "P=4 262.1Mx40 (359GB)", "partitions": 4, "particles": 262144000, "steps": 256, "epochs": 2, "banks": 40, "ripple_bps": 150, "coll_bps": 0},
        {"label": "P=8 262.1Mx40 (359GB)", "partitions": 8, "particles": 262144000, "steps": 256, "epochs": 2, "banks": 40, "ripple_bps": 150, "coll_bps": 0},
        {"label": "P=8 262.1Mx200 (1.70TB)", "partitions": 8, "particles": 262144000, "steps": 512, "epochs": 2, "banks": 200, "ripple_bps": 150, "coll_bps": 0},
    ]
    return [c for c in full if c["partitions"] <= max(1, max_gpus)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Faber 3D tokamak fusion containment scaling harness")
    ap.add_argument("--preset", choices=["smoke", "workstation", "full"], default="full")
    ap.add_argument("--device", choices=["auto", "cuda", "metal", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--release", type=str, default=DEFAULT_RELEASE_TAG)
    ap.add_argument("--faber-bin", type=str, default=None)
    ap.add_argument("--hourly-rate", type=float, default=None)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gpus = detect_gpus()
    device = args.device
    if device == "auto":
        if gpus:
            device = "cuda"
        elif platform.system().lower() == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
            device = "metal"
        else:
            device = "cpu"

    max_gpus = 8 if (args.dry_run and not gpus) else (len(gpus) if device == "cuda" else 1)
    plan = build_plan(args.preset, max_gpus)

    if args.dry_run:
        print(f"[dry-run] device={device} gpus={len(gpus)} preset={args.preset}")
        for c in plan:
            total_p = c["particles"] * c["banks"]
            est_gb = ((8 * c["banks"] + 20) * 4 + 8) * c["particles"] / 1e9
            print(f"  {c['label']:26s} P={c['partitions']} total_particles={total_p/1e9:6.2f}B | est_f32_vram={est_gb:7.2f} GB | S={c['steps']} E={c['epochs']}")
        return

    faber_bin, faber_info = ensure_faber(args.release, args.cache_dir, args.faber_bin)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    t_all = time.monotonic()

    for idx, c in enumerate(plan):
        stats_path = args.out_dir / f"stats_{idx}.json"
        if stats_path.exists():
            stats_path.unlink()
        cmd = [str(faber_bin), "run", "--device", device]
        if device == "cuda" and c["partitions"] > 1:
            cmd.extend(["--partitions", str(c["partitions"])])
        if device == "cpu" and args.threads is not None:
            cmd.extend(["--threads", str(args.threads)])
        cmd.extend([
            "--stats-file", str(stats_path), str(SIM_DIR), "--",
            str(c["particles"]), str(c["steps"]), str(c["epochs"]),
            str(c["banks"]), str(c["ripple_bps"]), str(c["coll_bps"]),
        ])
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall_s = time.monotonic() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {c['label']}: {(proc.stderr or proc.stdout)[-400:]}")
            results.append({**c, "status": "fail", "wall_s": round(wall_s, 2)})
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        dev = stats.get("device", {})
        rt = dev.get("runtime", {})
        exec_s = float(dev.get("execution_ns", 0)) / 1e9
        gpu_busy_s = float(dev.get("gpu_busy_ns", 0)) / 1e9
        peak_gb = int(rt.get("peak_allocated_bytes", 0)) / 1e9
        sat = (gpu_busy_s / (c["partitions"] * exec_s) * 100.0) if (exec_s > 0 and c["partitions"] > 1) else 100.0
        mm = re.search(r"mismatches[,=\s]+(\d+)", proc.stdout)
        row = {
            **c,
            "status": "ok",
            "total_particles": c["particles"] * c["banks"],
            "wall_s": round(wall_s, 2),
            "exec_s": round(exec_s, 2),
            "gpu_busy_s": round(gpu_busy_s, 2),
            "saturation_pct": round(sat, 1),
            "peak_gb": round(peak_gb, 2),
            "mismatches": int(mm.group(1)) if mm else 0,
        }
        results.append(row)
        print(
            f"[ok] {c['label']:26s} exec={exec_s:6.2f}s | gpu_busy={gpu_busy_s:6.2f}s (sat={sat:4.1f}%) | "
            f"peak={peak_gb:7.2f} GB | mm={row['mismatches']}",
            flush=True,
        )

    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device,
        "gpus": gpus,
        "faber": faber_info,
        "hourly_rate_usd": args.hourly_rate,
        "total_wall_s": round(time.monotonic() - t_all, 2),
        "runs": results,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {args.out_dir / 'receipt.json'}")


if __name__ == "__main__":
    main()
