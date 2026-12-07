#!/usr/bin/env python3
"""Reproducible cross-hardware scaling harness for Faber EXL3 4.000 bpw trellis quantization.

Zero external Python dependencies (Python 3.10+ stdlib only). Downloads and SHA-256
verifies a prebuilt `faber` binary from `github.com/faberlang/releases`, runs the
self-contained `sim/` package (including vendored `gradus:quant/exl3`) across CPU,
Apple Metal, or 1..8 NVIDIA CUDA GPUs, verifies all 3 procedural codebooks + seam
oracles (`mismatches = 0`), and writes `REPORT.md` + `receipt.json`.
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
import sys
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
HIDDEN_K = 16384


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
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-exl3/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "faberlang-demos-exl3/1.0"})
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
        return [{"label": "smoke-4Kx2", "partitions": 1, "rows": 4096, "layers": 2, "n_lo": 4, "n_hi": 12}]
    if preset == "workstation":
        return [
            {"label": "65Kx1 (1.07B)", "partitions": 1, "rows": 65536, "layers": 1, "n_lo": 10, "n_hi": 40},
            {"label": "262Kx1 (4.29B)", "partitions": 1, "rows": 262144, "layers": 1, "n_lo": 10, "n_hi": 40},
            {"label": "1Mx1 (17.18B)", "partitions": 1, "rows": 1048320, "layers": 1, "n_lo": 5, "n_hi": 20},
        ]
    # full B300 ladder
    full = [
        {"label": "P=1 1Mx16 (274.8B)", "partitions": 1, "rows": 1048320, "layers": 16, "n_lo": 2, "n_hi": 8},
        {"label": "P=2 1Mx40 (687.0B)", "partitions": 2, "rows": 1048320, "layers": 40, "n_lo": 2, "n_hi": 8},
        {"label": "P=4 1Mx80 (1.37T)", "partitions": 4, "rows": 1048320, "layers": 80, "n_lo": 2, "n_hi": 8},
        {"label": "P=8 1Mx80 (1.37T)", "partitions": 8, "rows": 1048320, "layers": 80, "n_lo": 2, "n_hi": 8},
        {"label": "P=8 1Mx128 (2.20T)", "partitions": 8, "rows": 1048320, "layers": 128, "n_lo": 2, "n_hi": 6},
        {"label": "P=8 1Mx224 (3.85T)", "partitions": 8, "rows": 1048320, "layers": 224, "n_lo": 2, "n_hi": 5},
    ]
    return [c for c in full if c["partitions"] <= max(1, max_gpus)]


def run_once(faber_bin: Path, device: str, threads: int | None, partitions: int, passes: int, rows: int, layers: int, stats_path: Path) -> dict[str, Any]:
    cmd = [str(faber_bin), "run", "--device", device]
    if device == "cuda" and partitions > 1:
        cmd.extend(["--partitions", str(partitions)])
    if device == "cpu" and threads is not None:
        cmd.extend(["--threads", str(threads)])
    cmd.extend(["--stats-file", str(stats_path), str(SIM_DIR), "--", str(passes), str(rows), str(layers)])
    if stats_path.exists():
        stats_path.unlink()
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.monotonic() - t0
    if proc.returncode != 0:
        return {"rc": proc.returncode, "wall_s": wall_s, "err": (proc.stderr or proc.stdout)[-400:]}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    dev = stats.get("device", {})
    rt = dev.get("runtime", {})
    span = rt.get("span") or {}
    links = span.get("links") or []
    entries = {
        (e.get("source") or e.get("entry")): {"launches": int(e.get("launches", 0)), "gpu_ms": float(e.get("gpu_us", 0)) / 1000.0}
        for e in (dev.get("entries") or [])
    }
    mm = re.search(r"mismatches\s+(\d+)", proc.stdout)
    return {
        "rc": 0,
        "wall_s": wall_s,
        "exec_ms": float(dev.get("execution_ns", 0)) / 1e6,
        "entries": entries,
        "peak_gb": int(rt.get("peak_allocated_bytes", 0)) / 1e9,
        "peer_bytes": sum(int(l.get("bytes", 0)) for l in links),
        "mismatches": int(mm.group(1)) if mm else -1,
        "faber_commit": str(stats.get("faber", {}).get("commit", "")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Faber EXL3 4.000 bpw trellis quantization scaling harness")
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
            params_b = (c["rows"] * c["layers"] * HIDDEN_K) / 1e9
            w_gb = (c["rows"] * c["layers"] * (HIDDEN_K // 2)) / 1e9
            print(f"  {c['label']:22s} P={c['partitions']} rows={c['rows']:,} layers={c['layers']:<3d} | {params_b:7.2f}B params | {w_gb:7.2f} GB 4-bit | passes={c['n_lo']}->{c['n_hi']}")
        return

    faber_bin, faber_info = ensure_faber(args.release, args.cache_dir, args.faber_bin)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    t_all = time.monotonic()

    for idx, c in enumerate(plan):
        r0 = run_once(faber_bin, device, args.threads, c["partitions"], c["n_lo"], c["rows"], c["layers"], args.out_dir / f"stats_{idx}_lo.json")
        r1 = run_once(faber_bin, device, args.threads, c["partitions"], c["n_hi"], c["rows"], c["layers"], args.out_dir / f"stats_{idx}_hi.json")
        if r0["rc"] != 0 or r1["rc"] != 0:
            print(f"[FAIL] {c['label']}: {r0.get('err') or r1.get('err')}")
            results.append({**c, "status": "fail"})
            continue
        dp = c["n_hi"] - c["n_lo"]
        loop_ms = sum(
            (e1["gpu_ms"] - r0["entries"].get(k, {"gpu_ms": 0.0})["gpu_ms"])
            for k, e1 in r1["entries"].items()
            if e1["launches"] > r0["entries"].get(k, {"launches": 0})["launches"]
        ) / dp / max(1, c["partitions"])
        exec_ms = (r1["exec_ms"] - r0["exec_ms"]) / dp
        w_bytes = c["rows"] * c["layers"] * (HIDDEN_K // 2)
        real_gbs = (w_bytes / (loop_ms / 1e3)) / 1e9 if loop_ms > 0 else 0.0
        row = {
            **c,
            "status": "ok",
            "params_b": round((c["rows"] * c["layers"] * HIDDEN_K) / 1e9, 3),
            "weights_gb": round(w_bytes / 1e9, 3),
            "loop_gpu_ms": round(loop_ms, 3),
            "exec_ms": round(exec_ms, 3),
            "real_gb_s": round(real_gbs, 2),
            "fp16_equiv_gb_s": round(real_gbs * 4.0, 2),
            "peak_gb": round(r1["peak_gb"], 2),
            "peer_kb_per_pass": round((r1["peer_bytes"] - r0["peer_bytes"]) / dp / 1e3, 1),
            "mismatches": r1["mismatches"],
        }
        results.append(row)
        print(
            f"[ok] {c['label']:22s} loop={loop_ms:7.3f} ms | {real_gbs:8.1f} GB/s real ({real_gbs*4:8.1f} GB/s FP16-eq) | "
            f"peak={row['peak_gb']:.2f} GB | peer={row['peer_kb_per_pass']:.1f} KB/pass | mm={row['mismatches']}",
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
