#!/usr/bin/env python3
"""One-click RunPod demo orchestrator + live HTTP viewer + auto-terminate guard.

Wraps the four frozen 2026/12 `faber-v1.33.0` demos in `faberlang/demos` without
duplicating their benchmark harnesses:
  - stencil -> 2026/12/b300-8x-nvlink-stencil-v2/bench.py
  - flood   -> 2026/12/b300-global-flood-v2/bench.py
  - exl3    -> 2026/12/b300-8x-exl3-quantization/bench.py
  - fusion  -> 2026/12/b300-8x-fusion-containment/bench.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

DEMO_REGISTRY: dict[str, dict[str, str]] = {
    "stencil": {
        "dir": "2026/12/b300-8x-nvlink-stencil-v2",
        "title": "NVLink FP64 Stencil (2.15B cells, 1-8x GPUs)",
    },
    "flood": {
        "dir": "2026/12/b300-global-flood-v2",
        "title": "Global Flood Cubed-Sphere FP64 (up to C8192 / 205 GB)",
    },
    "exl3": {
        "dir": "2026/12/b300-8x-exl3-quantization",
        "title": "EXL3 4-bit Trellis Quantization (up to 3.85T params / 1.92 TB)",
    },
    "fusion": {
        "dir": "2026/12/b300-8x-fusion-containment",
        "title": "3D Tokamak Fusion Containment (up to 52.4B particles / 1.70 TB)",
    },
}

DEFAULT_ORDER = ("stencil", "flood", "exl3", "fusion")


@dataclass(frozen=True)
class HardwareInfo:
    gpu_count: int
    gpu_name: str
    per_gpu_vram_gib: float
    driver_version: str
    nvlink_topo: str = ""


@dataclass
class DemoRunState:
    key: str
    title: str
    command: list[str]
    out_dir: str
    status: str = "pending"  # pending | running | passed | failed
    exit_code: int | None = None
    elapsed_sec: float | None = None
    report_md: str = ""
    receipt_rel: str = ""
    log_tail: list[str] = field(default_factory=list)


class RunnerState:
    """Thread-safe shared state between the benchmark thread and HTTP dashboard."""

    def __init__(self, hardware: HardwareInfo, faber_version: str, out_root: Path, auto_terminate: bool, delay_sec: int, action: str) -> None:
        self.lock = threading.Lock()
        self.started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        self.hardware = hardware
        self.faber_version = faber_version
        self.out_root = out_root
        self.phase = "initializing"  # initializing | running | countdown | done | terminating
        self.demos: list[DemoRunState] = []
        self.live_log: list[str] = []
        self.auto_terminate = auto_terminate
        self.auto_terminate_action = action
        self.delay_sec = delay_sec
        self.countdown_remaining: int | None = None
        self.cancel_terminate = threading.Event()
        self.terminate_now = threading.Event()
        self.pod_id = os.environ.get("RUNPOD_POD_ID", "")

    def append_log(self, line: str, demo_idx: int | None = None) -> None:
        clean = line.rstrip("\r\n")
        with self.lock:
            self.live_log.append(clean)
            if len(self.live_log) > 400:
                self.live_log = self.live_log[-400:]
            if demo_idx is not None and 0 <= demo_idx < len(self.demos):
                tail = self.demos[demo_idx].log_tail
                tail.append(clean)
                if len(tail) > 80:
                    self.demos[demo_idx].log_tail = tail[-80:]

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "started_utc": self.started_utc,
                "faber_version": self.faber_version,
                "phase": self.phase,
                "pod_id": self.pod_id,
                "out_root": str(self.out_root),
                "auto_terminate": self.auto_terminate,
                "auto_terminate_action": self.auto_terminate_action,
                "auto_terminate_cancelled": self.cancel_terminate.is_set(),
                "countdown_remaining": self.countdown_remaining,
                "hardware": asdict(self.hardware),
                "demos": [asdict(d) for d in self.demos],
                "live_log": list(self.live_log[-120:]),
            }


def detect_hardware() -> HardwareInfo:
    """Query NVIDIA GPUs and NVLink topology via nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return HardwareInfo(0, "none", 0.0, "none", "")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return HardwareInfo(0, "none", 0.0, "none", "")
    if not out:
        return HardwareInfo(0, "none", 0.0, "none", "")
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    first = [part.strip() for part in lines[0].split(",")]
    gpu_name = first[0] if len(first) > 0 else "unknown"
    vram_mib = float(first[1]) if len(first) > 1 else 0.0
    driver = first[2] if len(first) > 2 else "unknown"
    topo = ""
    try:
        topo = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        topo = ""
    return HardwareInfo(
        gpu_count=len(lines),
        gpu_name=gpu_name,
        per_gpu_vram_gib=round(vram_mib / 1024.0, 2),
        driver_version=driver,
        nvlink_topo=topo,
    )


def power_of_two_ladder(gpu_count: int) -> str:
    """Build a partition ladder (e.g. '1,2,4,8') capped at detected GPU count."""
    cap = max(1, gpu_count)
    values = [1]
    p = 2
    while p <= cap and p <= 8:
        values.append(p)
        p *= 2
    return ",".join(str(v) for v in values)


def resolve_auto_preset(hw: HardwareInfo) -> str:
    """Select the safest showcase preset for the detected hardware."""
    if hw.gpu_count == 0 or hw.per_gpu_vram_gib < 8.0:
        return "smoke"
    if hw.gpu_count >= 8 and hw.per_gpu_vram_gib >= 200.0:
        return "full"
    return "workstation"


def parse_demo_list(raw: str) -> list[str]:
    """Parse DEMO=all or comma-separated keys (stencil,flood,exl3,fusion)."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "all":
        return list(DEFAULT_ORDER)
    items = [item.strip() for item in cleaned.split(",") if item.strip()]
    unknown = [item for item in items if item not in DEMO_REGISTRY]
    if unknown:
        raise ValueError(f"unknown demo(s): {', '.join(unknown)} (expected: all or {', '.join(DEFAULT_ORDER)})")
    # Preserve order, deduplicate.
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def build_demo_command(
    key: str,
    demos_root: Path,
    out_dir: Path,
    preset: str,
    hw: HardwareInfo,
    device: str,
    faber_bin: str,
    hourly_rate: str | None,
    dry_run: bool,
) -> list[str]:
    """Build the exact `python3 <demo>/bench.py ...` command for one demo."""
    bench_py = demos_root / DEMO_REGISTRY[key]["dir"] / "bench.py"
    effective_preset = resolve_auto_preset(hw) if preset == "auto" else preset
    effective_device = ("cuda" if hw.gpu_count > 0 else "cpu") if device == "auto" else device

    cmd = [
        sys.executable,
        str(bench_py),
        "--device",
        effective_device,
        "--faber-bin",
        faber_bin,
        "--out-dir",
        str(out_dir),
    ]

    if key == "stencil":
        if effective_preset == "smoke":
            cmd.extend(["--preset", "smoke", "--partitions", "1" if effective_device == "cuda" and hw.gpu_count <= 1 else power_of_two_ladder(max(1, hw.gpu_count))])
        elif effective_preset == "workstation":
            rows = "32760" if hw.per_gpu_vram_gib >= 70.0 else "8192"
            cmd.extend(["--preset", "full", "--rows", rows, "--partitions", power_of_two_ladder(hw.gpu_count)])
        else:
            cmd.extend(["--preset", "full", "--partitions", power_of_two_ladder(hw.gpu_count)])
    elif key == "flood":
        if effective_preset == "smoke":
            cmd.extend(["--preset", "smoke"])
        elif effective_preset == "workstation":
            cmd.extend(["--preset", "quick", "--continue-on-oom"])
        else:
            cmd.extend(["--preset", "full", "--continue-on-oom"])
    elif key in ("exl3", "fusion"):
        # Both accept {smoke, workstation, full}.
        if effective_preset == "full" and hw.gpu_count > 0 and (hw.gpu_count < 8 or hw.per_gpu_vram_gib < 200.0):
            # Guard against OOM/partition refusal if user forced auto/full on < 8x B300?
            # Only auto-downgrade when preset == "auto"; explicit --preset full is honored verbatim.
            if preset == "auto":
                effective_preset = "workstation"
        cmd.extend(["--preset", effective_preset])
    else:
        raise ValueError(f"unsupported demo key: {key}")

    if hourly_rate:
        cmd.extend(["--hourly-rate", str(hourly_rate)])
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def terminate_pod(action: str, custom_cmd: str | None = None) -> tuple[bool, str]:
    """Terminate or stop a RunPod pod cleanly via custom hook, runpodctl, or GraphQL fallback."""
    if custom_cmd:
        proc = subprocess.run(["bash", "-lc", custom_cmd], text=True, capture_output=True)
        ok = proc.returncode == 0
        detail = (proc.stdout + proc.stderr).strip() or f"exit={proc.returncode}"
        return ok, f"custom AUTO_TERMINATE_CMD ({detail})"

    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if not pod_id:
        return False, "RUNPOD_POD_ID is not set; skipping pod termination"

    # Try runpodctl v3 syntax first, then v1 syntax.
    candidates = (
        [["runpodctl", "pod", "delete", pod_id], ["runpodctl", "remove", "pod", pod_id]]
        if action == "remove"
        else [["runpodctl", "pod", "stop", pod_id], ["runpodctl", "stop", "pod", pod_id]]
    )
    if shutil.which("runpodctl"):
        for cmd in candidates:
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.returncode == 0:
                return True, f"succeeded via `{' '.join(cmd)}`"

    # Final fallback: RunPod GraphQL API with pod-scoped RUNPOD_API_KEY.
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if api_key:
        mutation = (
            f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}'
            if action == "remove"
            else f'mutation {{ podStop(input: {{ podId: "{pod_id}" }}) {{ id desiredStatus }} }}'
        )
        req = urllib.request.Request(
            f"https://api.runpod.io/graphql?api_key={api_key}",
            data=json.dumps({"query": mutation}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200 and '"errors"' not in body:
                    return True, f"succeeded via RunPod GraphQL API ({action})"
                return False, f"GraphQL response {resp.status}: {body[:200]}"
        except (urllib.error.URLError, OSError) as exc:
            return False, f"GraphQL fallback failed: {exc}"

    return False, "neither runpodctl nor RUNPOD_API_KEY succeeded"


def render_html(snap: dict[str, Any]) -> str:
    """Render a zero-dependency live HTML dashboard for RunPod's port-8080 HTTP proxy."""
    hw = snap["hardware"]
    phase = html.escape(str(snap["phase"]))
    faber_ver = html.escape(str(snap["faber_version"]))
    refresh = '<meta http-equiv="refresh" content="3">' if snap["phase"] in ("initializing", "running", "countdown") else ""

    countdown_banner = ""
    if snap["phase"] == "countdown" and snap["countdown_remaining"] is not None:
        action = html.escape(str(snap["auto_terminate_action"]))
        secs = int(snap["countdown_remaining"])
        countdown_banner = (
            f'<div class="banner warn">'
            f'<strong>Auto-{action} in {secs}s</strong> — review or download receipts below. '
            f'<form method="post" action="/api/cancel-terminate" style="display:inline">'
            f'<button class="btn secondary" type="submit">Cancel Auto-{action}</button></form> '
            f'<form method="post" action="/api/terminate" style="display:inline">'
            f'<button class="btn danger" type="submit">Terminate Pod Now</button></form>'
            f"</div>"
        )
    elif snap["phase"] == "done" and snap["pod_id"]:
        countdown_banner = (
            '<div class="banner ok"><strong>All runs finished.</strong> '
            '<form method="post" action="/api/terminate" style="display:inline">'
            '<button class="btn danger" type="submit">Terminate Pod Now</button></form></div>'
        )

    cards: list[str] = []
    for d in snap["demos"]:
        badge_cls = {
            "passed": "pass",
            "failed": "fail",
            "running": "run",
            "pending": "pend",
        }.get(d["status"], "pend")
        elapsed = f"{d['elapsed_sec']:.1f}s" if d["elapsed_sec"] is not None else "—"
        receipt_link = (
            f' · <a href="/files/{html.escape(d["receipt_rel"])}">Download receipt.json</a>'
            if d["receipt_rel"]
            else ""
        )
        body = (
            f'<pre class="report">{html.escape(d["report_md"])}</pre>'
            if d["report_md"]
            else f'<pre class="log">{html.escape(chr(10).join(d["log_tail"][-20:]))}</pre>'
        )
        cards.append(
            f'<section class="card">'
            f'<div class="card-head"><h2>{html.escape(d["title"])}</h2>'
            f'<span class="badge {badge_cls}">{html.escape(d["status"].upper())} · {elapsed}</span></div>'
            f'<div class="meta"><code>{html.escape(" ".join(d["command"]))}</code>{receipt_link}</div>'
            f"{body}</section>"
        )

    live_log = html.escape("\n".join(snap["live_log"]))
    topo_block = (
        f'<details><summary>NVLink / PCIe Topology (<code>nvidia-smi topo -m</code>)</summary>'
        f'<pre class="log">{html.escape(hw["nvlink_topo"])}</pre></details>'
        if hw.get("nvlink_topo")
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
{refresh}
<title>Faber Multi-GPU Demo · {phase}</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:#0b1020; color:#e5e7eb; margin:0; padding:24px; line-height:1.45; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:1.5rem; color:#f8fafc; }}
  .sub {{ color:#94a3b8; margin-bottom:18px; font-size:0.95rem; }}
  .banner {{ padding:12px 16px; border-radius:8px; margin-bottom:18px; }}
  .banner.warn {{ background:#3b270c; border:1px solid #d97706; color:#fde68a; }}
  .banner.ok {{ background:#0d2e22; border:1px solid #10b981; color:#a7f3d0; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:16px; margin-bottom:16px; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:center; gap:12px; }}
  .card-head h2 {{ margin:0; font-size:1.1rem; }}
  .meta {{ font-size:0.8rem; color:#94a3b8; margin:8px 0; overflow-x:auto; }}
  .badge {{ font-size:0.75rem; font-weight:700; padding:4px 10px; border-radius:999px; }}
  .badge.pass {{ background:#064e3b; color:#6ee7b7; }}
  .badge.fail {{ background:#7f1d1d; color:#fca5a5; }}
  .badge.run {{ background:#1e3a8a; color:#93c5fd; }}
  .badge.pend {{ background:#1f2937; color:#9ca3af; }}
  pre {{ background:#030712; border:1px solid #1f2937; border-radius:6px; padding:12px; overflow-x:auto; font-size:0.82rem; color:#e2e8f0; }}
  a {{ color:#38bdf8; }}
  .btn {{ cursor:pointer; border:none; border-radius:6px; padding:6px 12px; font-weight:600; margin-left:8px; }}
  .btn.danger {{ background:#dc2626; color:#fff; }}
  .btn.secondary {{ background:#374151; color:#f9fafb; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Faber Single-Source Multi-GPU Demo</h1>
  <div class="sub">
    <strong>Toolchain:</strong> {faber_ver} ·
    <strong>Hardware:</strong> {hw["gpu_count"]}× {html.escape(str(hw["gpu_name"]))} ({hw["per_gpu_vram_gib"]} GiB/GPU, driver {html.escape(str(hw["driver_version"]))}) ·
    <strong>Status:</strong> <code>{phase}</code> ·
    <a href="/api/status">JSON API</a>
  </div>
  {countdown_banner}
  {topo_block}
  {"".join(cards)}
  <section class="card">
    <div class="card-head"><h2>Live Container Output</h2></div>
    <pre class="log">{live_log}</pre>
  </section>
</div>
</body>
</html>
"""


def start_http_server(state: RunnerState, port: int) -> ThreadingHTTPServer:
    """Start a background ThreadingHTTPServer serving the live dashboard and receipt files."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, content_type: str, payload: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = render_html(state.snapshot()).encode("utf-8")
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", body)
                return
            if path == "/api/status":
                body = (json.dumps(state.snapshot(), indent=2) + "\n").encode("utf-8")
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", body)
                return
            if path.startswith("/files/"):
                rel = unquote(path[len("/files/") :]).lstrip("/")
                target = (state.out_root / rel).resolve()
                root = state.out_root.resolve()
                if root in target.parents and target.is_file():
                    ctype = "application/json" if target.suffix == ".json" else "text/plain; charset=utf-8"
                    self._send(HTTPStatus.OK, ctype, target.read_bytes())
                    return
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found\n")
                return
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found\n")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/api/cancel-terminate":
                state.cancel_terminate.set()
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Location", "/")
                self.end_headers()
                return
            if path == "/api/terminate":
                state.cancel_terminate.clear()
                state.terminate_now.set()
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Location", "/")
                self.end_headers()
                return
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found\n")

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def parse_args(argv: list[str]) -> argparse.Namespace:
    default_auto_term = env_bool("AUTO_TERMINATE", bool(os.environ.get("RUNPOD_POD_ID")))
    parser = argparse.ArgumentParser(description="Run frozen Faber 2026/12 GPU demos with live HTTP dashboard and optional RunPod auto-terminate.")
    parser.add_argument("--demo", default=os.environ.get("DEMO", "all"), help="Demo key(s): all or comma-separated stencil,flood,exl3,fusion")
    parser.add_argument("--preset", choices=("auto", "smoke", "workstation", "full"), default=os.environ.get("PRESET", "auto"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=os.environ.get("DEVICE", "auto"))
    parser.add_argument("--cluster", default=os.environ.get("CLUSTER", None), help="Reserved for Faber >= 1.34 multi-node --cluster env")
    parser.add_argument("--demos-root", default=os.environ.get("DEMOS_ROOT", str(Path(__file__).resolve().parents[3])))
    parser.add_argument("--faber-bin", default=os.environ.get("FABER_BIN", "faber"))
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/workspace/out"))
    parser.add_argument("--hourly-rate", default=os.environ.get("HOURLY_RATE", None))
    parser.add_argument("--http-port", type=int, default=int(os.environ.get("HTTP_PORT", "8080")), help="Live dashboard port (0 disables)")
    parser.add_argument("--auto-terminate", dest="auto_terminate", action="store_true", default=default_auto_term)
    parser.add_argument("--no-auto-terminate", dest="auto_terminate", action="store_false")
    parser.add_argument("--auto-terminate-action", choices=("remove", "stop"), default=os.environ.get("AUTO_TERMINATE_ACTION", "remove"))
    parser.add_argument("--auto-terminate-delay-sec", type=int, default=int(os.environ.get("AUTO_TERMINATE_DELAY_SEC", "180")))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    demos_root = Path(args.demos_root).resolve()
    try:
        demo_keys = parse_demo_list(args.demo)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    hw = detect_hardware()
    faber_bin = shutil.which(args.faber_bin) or str(Path(args.faber_bin).expanduser().resolve())
    faber_ver = "unknown"
    try:
        faber_ver = subprocess.check_output([faber_bin, "--version"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        pass

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path(args.out_dir).resolve() / f"run-{stamp}"
    resolved_preset = resolve_auto_preset(hw) if args.preset == "auto" else args.preset

    print(
        f"[faber-demo] faber={faber_ver} gpus={hw.gpu_count}x {hw.gpu_name} "
        f"({hw.per_gpu_vram_gib} GiB/GPU, driver {hw.driver_version}) "
        f"demos={','.join(demo_keys)} preset={resolved_preset}"
    )

    if args.dry_run:
        for idx, key in enumerate(demo_keys, start=1):
            cmd = build_demo_command(
                key,
                demos_root,
                out_root / key,
                args.preset,
                hw,
                args.device,
                faber_bin,
                args.hourly_rate,
                dry_run=True,
            )
            print(f"  [{idx}/{len(demo_keys)}] ({key}) {' '.join(cmd)}")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    state = RunnerState(
        hardware=hw,
        faber_version=faber_ver,
        out_root=out_root,
        auto_terminate=args.auto_terminate,
        delay_sec=max(0, args.auto_terminate_delay_sec),
        action=args.auto_terminate_action,
    )

    for key in demo_keys:
        demo_out = out_root / key
        cmd = build_demo_command(
            key,
            demos_root,
            demo_out,
            args.preset,
            hw,
            args.device,
            faber_bin,
            args.hourly_rate,
            dry_run=False,
        )
        state.demos.append(
            DemoRunState(
                key=key,
                title=DEMO_REGISTRY[key]["title"],
                command=cmd,
                out_dir=str(demo_out),
            )
        )

    server: ThreadingHTTPServer | None = None
    if args.http_port > 0:
        try:
            server = start_http_server(state, args.http_port)
            print(f"[faber-demo] live dashboard listening on http://0.0.0.0:{args.http_port}")
        except OSError as exc:
            print(f"[faber-demo] warning: could not bind HTTP dashboard on port {args.http_port}: {exc}", file=sys.stderr)

    with state.lock:
        state.phase = "running"

    any_failed = False
    for idx, demo in enumerate(state.demos):
        Path(demo.out_dir).mkdir(parents=True, exist_ok=True)
        with state.lock:
            demo.status = "running"
        header = f"\n=== [{idx + 1}/{len(state.demos)}] {demo.title} ==="
        print(header, flush=True)
        print(f"$ {' '.join(demo.command)}", flush=True)
        state.append_log(header, idx)
        state.append_log(f"$ {' '.join(demo.command)}", idx)

        t0 = time.monotonic()
        proc = subprocess.Popen(
            demo.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            state.append_log(line, idx)
        rc = proc.wait()
        elapsed = round(time.monotonic() - t0, 2)

        report_path = Path(demo.out_dir) / "REPORT.md"
        receipt_path = Path(demo.out_dir) / "receipt.json"
        report_md = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
        receipt_rel = f"{demo.key}/receipt.json" if receipt_path.is_file() else ""

        with state.lock:
            demo.exit_code = rc
            demo.elapsed_sec = elapsed
            demo.status = "passed" if rc == 0 else "failed"
            demo.report_md = report_md
            demo.receipt_rel = receipt_rel

        if report_md:
            print(f"\n--- {demo.key} REPORT.md ---\n{report_md}\n", flush=True)
        if rc != 0:
            any_failed = True

    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(state.snapshot(), indent=2) + "\n", encoding="utf-8")
    print(f"[faber-demo] complete (status={'FAILED' if any_failed else 'PASS'}); summary written to {summary_path}", flush=True)

    # Auto-terminate countdown (gives tweet/template users time to read or download results).
    should_terminate = state.auto_terminate and (bool(state.pod_id) or bool(os.environ.get("AUTO_TERMINATE_CMD")))
    if should_terminate:
        with state.lock:
            state.phase = "countdown"
            state.countdown_remaining = state.delay_sec
        if state.delay_sec > 0:
            print(
                f"[faber-demo] auto-{state.auto_terminate_action} in {state.delay_sec}s "
                f"(open HTTP port {args.http_port} to view/download or cancel).",
                flush=True,
            )
            deadline = time.monotonic() + state.delay_sec
            while True:
                if state.cancel_terminate.is_set() or state.terminate_now.is_set():
                    break
                rem = max(0, int(round(deadline - time.monotonic())))
                with state.lock:
                    state.countdown_remaining = rem
                if rem <= 0:
                    break
                time.sleep(1)

        if not state.cancel_terminate.is_set():
            with state.lock:
                state.phase = "terminating"
            ok, detail = terminate_pod(state.auto_terminate_action, os.environ.get("AUTO_TERMINATE_CMD"))
            print(f"[faber-demo] auto-{state.auto_terminate_action}: {detail}", flush=True)
            if ok:
                return 1 if any_failed else 0
        else:
            print("[faber-demo] auto-terminate cancelled by user.", flush=True)

    with state.lock:
        state.phase = "done"
        state.countdown_remaining = None

    if server is not None:
        server.shutdown()
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
