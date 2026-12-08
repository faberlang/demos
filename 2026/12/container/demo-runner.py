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
import hmac
import html
import json
import os
import secrets
import shutil
import signal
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
from urllib.parse import parse_qs, unquote, urlparse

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

    def __init__(
        self,
        hardware: HardwareInfo,
        faber_version: str,
        out_root: Path,
        auto_terminate: bool,
        delay_sec: int,
        action: str,
        control_token: str | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        self.hardware = hardware
        self.faber_version = faber_version
        self.out_root = out_root
        self.phase = "initializing"  # initializing | running | countdown | done | terminating | terminate_failed
        self.demos: list[DemoRunState] = []
        self.live_log: list[str] = []
        self.auto_terminate = auto_terminate
        self.auto_terminate_action = action
        self.delay_sec = delay_sec
        self.countdown_remaining: int | None = None
        self.cancel_terminate = threading.Event()
        self.terminate_now = threading.Event()
        self.shutdown_requested = threading.Event()
        self.pod_id = os.environ.get("RUNPOD_POD_ID", "")
        self.control_token = (control_token or os.environ.get("CONTROL_TOKEN", "").strip() or secrets.token_urlsafe(12))
        self.terminate_error = ""
        self._active_proc: subprocess.Popen[str] | None = None

    @staticmethod
    def _stop_proc_tree(proc: subprocess.Popen[str], grace_sec: float = 5.0) -> None:
        """Terminate a subprocess and its entire process group, escalating to SIGKILL for any surviving members."""
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid if proc.pid != os.getpgrp() else None

        use_pg = pgid is not None and pgid != os.getpgrp()
        if use_pg:
            assert pgid is not None
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except OSError:
                use_pg = False

        if not use_pg:
            if proc.poll() is not None:
                return
            try:
                proc.terminate()
            except OSError:
                return

        def _force_kill_later(p: subprocess.Popen[str], group_id: int | None, kill_group: bool, grace: float) -> None:
            deadline = time.monotonic() + grace
            if kill_group and group_id is not None:
                while time.monotonic() < deadline:
                    try:
                        os.killpg(group_id, 0)
                    except ProcessLookupError:
                        return
                    except OSError:
                        break
                    time.sleep(0.1)
                try:
                    os.killpg(group_id, signal.SIGKILL)
                except OSError:
                    pass
                return
            try:
                p.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    p.kill()
                except OSError:
                    pass

        threading.Thread(target=_force_kill_later, args=(proc, pgid, use_pg, grace_sec), daemon=True).start()

    def set_active_proc(self, proc: subprocess.Popen[str] | None) -> None:
        should_stop = False
        with self.lock:
            self._active_proc = proc
            if proc is not None and (self.terminate_now.is_set() or self.shutdown_requested.is_set()):
                should_stop = True
        if should_stop and proc is not None:
            self._stop_proc_tree(proc)

    def request_terminate(self) -> None:
        """Signal immediate termination and stop any in-flight benchmark process tree."""
        with self.lock:
            self.cancel_terminate.clear()
            self.terminate_now.set()
            proc = self._active_proc
        if proc is not None:
            self._stop_proc_tree(proc)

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
                "terminate_error": self.terminate_error,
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


def has_termination_credentials(custom_cmd: str | None = None) -> bool:
    """Check whether any pod termination credential or custom command is configured."""
    if custom_cmd and custom_cmd.strip():
        return True
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if api_key and not (api_key.startswith("{{") and api_key.endswith("}}")):
        return True
    return (Path.home() / ".runpod" / "config.toml").is_file()


def terminate_pod(action: str, custom_cmd: str | None = None) -> tuple[bool, str]:
    """Terminate or stop a RunPod pod cleanly via custom hook, runpodctl, REST, or GraphQL fallback."""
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

    # Fallback 1: RunPod REST v1 API using Authorization: Bearer header.
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if api_key and not (api_key.startswith("{{") and api_key.endswith("}}")):
        rest_url = (
            f"https://rest.runpod.io/v1/pods/{pod_id}"
            if action == "remove"
            else f"https://rest.runpod.io/v1/pods/{pod_id}/stop"
        )
        rest_req = urllib.request.Request(
            rest_url,
            headers={"Authorization": f"Bearer {api_key}"},
            method="DELETE" if action == "remove" else "POST",
        )
        try:
            with urllib.request.urlopen(rest_req, timeout=15) as resp:
                if 200 <= resp.status < 300:
                    return True, f"succeeded via RunPod REST API ({action})"
        except (urllib.error.URLError, OSError):
            pass

        # Fallback 2: RunPod GraphQL API using Authorization: Bearer header.
        mutation = (
            f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}'
            if action == "remove"
            else f'mutation {{ podStop(input: {{ podId: "{pod_id}" }}) {{ id desiredStatus }} }}'
        )
        gql_req = urllib.request.Request(
            "https://api.runpod.io/graphql",
            data=json.dumps({"query": mutation}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(gql_req, timeout=15) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200 and '"errors"' not in body:
                    return True, f"succeeded via RunPod GraphQL API ({action})"
                return False, f"GraphQL response {resp.status}: {body[:200]}"
        except (urllib.error.URLError, OSError) as exc:
            return False, f"RunPod API fallback failed: {exc}"

    return False, "no RunPod termination credentials found (RUNPOD_API_KEY / ~/.runpod/config.toml missing)"


def render_html(snap: dict[str, Any]) -> str:
    """Render a zero-dependency live HTML dashboard for RunPod's port-8080 HTTP proxy."""
    hw = snap["hardware"]
    phase = html.escape(str(snap["phase"]))
    faber_ver = html.escape(str(snap["faber_version"]))
    refresh = '<meta http-equiv="refresh" content="3">' if snap["phase"] in ("initializing", "running", "countdown") else ""
    action = html.escape(str(snap["auto_terminate_action"]))
    can_control = bool(snap["pod_id"] or snap["auto_terminate"] or snap["phase"] in ("running", "countdown", "done", "terminate_failed"))

    control_bar = ""
    if can_control:
        cancel_btn = (
            f'<button class="btn secondary" type="button" onclick="sendControl(\'/api/cancel-terminate\')">Cancel Auto-{action}</button>'
            if snap["phase"] in ("initializing", "running", "countdown") and snap["auto_terminate"] and not snap["auto_terminate_cancelled"]
            else ""
        )
        term_btn = (
            '<button class="btn danger" type="button" onclick="sendControl(\'/api/terminate\')">Terminate Pod Now</button>'
            if snap["phase"] != "terminating"
            else ""
        )
        if cancel_btn or term_btn:
            control_bar = (
                '<div class="controls">'
                '<input id="ctrl-token" type="password" placeholder="Control token (see RunPod Pod Logs)" autocomplete="off">'
                f'{cancel_btn}{term_btn}'
                '<span id="ctrl-msg" class="ctrl-msg"></span>'
                "</div>"
            )

    banners: list[str] = []
    if snap.get("terminate_error"):
        banners.append(
            f'<div class="banner fail"><strong>Pod termination warning:</strong> '
            f'{html.escape(str(snap["terminate_error"]))} — stop or terminate this pod manually in the RunPod console if billing should stop.</div>'
        )
    if snap["phase"] == "countdown" and snap["countdown_remaining"] is not None:
        secs = int(snap["countdown_remaining"])
        banners.append(
            f'<div class="banner warn"><strong>Auto-{action} in {secs}s</strong> — review or download receipts below, or enter your control token from RunPod Pod Logs to cancel or terminate immediately.</div>'
        )
    elif snap["phase"] == "running":
        banners.append(
            '<div class="banner info"><strong>Benchmarks running.</strong> Live output streams below; you can abort and terminate immediately at any time with your control token.</div>'
        )
    elif snap["phase"] == "done":
        banners.append(
            '<div class="banner ok"><strong>All runs finished.</strong> Dashboard remains live for reviewing or downloading receipts.</div>'
        )
    elif snap["phase"] == "terminate_failed":
        banners.append(
            '<div class="banner fail"><strong>Auto-termination did not complete.</strong> Dashboard remains live so you can retry termination or stop the pod in the RunPod console.</div>'
        )
    countdown_banner = "".join(banners) + control_bar

    cards: list[str] = []
    for d in snap["demos"]:
        badge_cls = {
            "passed": "pass",
            "failed": "fail",
            "aborted": "fail",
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
  .banner {{ padding:12px 16px; border-radius:8px; margin-bottom:12px; }}
  .banner.warn {{ background:#3b270c; border:1px solid #d97706; color:#fde68a; }}
  .banner.info {{ background:#0f2544; border:1px solid #3b82f6; color:#bfdbfe; }}
  .banner.ok {{ background:#0d2e22; border:1px solid #10b981; color:#a7f3d0; }}
  .banner.fail {{ background:#450a0a; border:1px solid #ef4444; color:#fecaca; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:18px; }}
  .controls input {{ background:#111827; color:#f8fafc; border:1px solid #374151; border-radius:6px; padding:6px 10px; min-width:260px; }}
  .ctrl-msg {{ font-size:0.85rem; color:#fde68a; }}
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
  .btn {{ cursor:pointer; border:none; border-radius:6px; padding:6px 12px; font-weight:600; }}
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
<script>
(function() {{
  const input = document.getElementById('ctrl-token');
  if (input) {{
    input.value = sessionStorage.getItem('faber_ctrl_token') || '';
    input.addEventListener('input', () => sessionStorage.setItem('faber_ctrl_token', input.value));
  }}
  window.sendControl = async function(endpoint) {{
    const msg = document.getElementById('ctrl-msg');
    const token = (input ? input.value : '').trim();
    if (!token) {{
      if (msg) msg.textContent = 'Enter the control token from RunPod Pod Logs first.';
      return;
    }}
    try {{
      const resp = await fetch(endpoint, {{
        method: 'POST',
        headers: {{ 'X-Faber-Control-Token': token }}
      }});
      const text = await resp.text();
      if (resp.ok) {{
        if (msg) msg.textContent = text || 'OK';
        setTimeout(() => location.reload(), 500);
      }} else {{
        if (msg) msg.textContent = 'Denied (' + resp.status + '): ' + text;
      }}
    }} catch (err) {{
      if (msg) msg.textContent = 'Request error: ' + err;
    }}
  }};
}})();
</script>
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

        def _authorize_post(self) -> bool:
            """Enforce same-origin check (CSRF) and constant-time control token auth."""
            origin = self.headers.get("Origin", "").strip()
            host = self.headers.get("Host", "").strip()
            if origin and host:
                parsed = urlparse(origin)
                if parsed.netloc.lower() != host.lower():
                    self._send(HTTPStatus.FORBIDDEN, "text/plain; charset=utf-8", b"cross-origin request denied\n")
                    return False
            fetch_site = self.headers.get("Sec-Fetch-Site", "").strip().lower()
            if fetch_site and fetch_site not in ("same-origin", "none"):
                self._send(HTTPStatus.FORBIDDEN, "text/plain; charset=utf-8", b"cross-site request denied\n")
                return False

            supplied = self.headers.get("X-Faber-Control-Token", "").strip()
            if not supplied:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if 0 < length <= 4096:
                    raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
                    supplied = parse_qs(raw_body).get("control_token", [""])[0].strip()

            if not supplied or not hmac.compare_digest(supplied, state.control_token):
                self._send(HTTPStatus.FORBIDDEN, "text/plain; charset=utf-8", b"invalid or missing control token\n")
                return False
            return True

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
            if path not in ("/api/cancel-terminate", "/api/terminate"):
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found\n")
                return
            if not self._authorize_post():
                return
            if path == "/api/cancel-terminate":
                state.cancel_terminate.set()
                self._send(HTTPStatus.OK, "text/plain; charset=utf-8", b"auto-terminate cancelled\n")
                return
            if path == "/api/terminate":
                state.request_terminate()
                self._send(HTTPStatus.OK, "text/plain; charset=utf-8", b"termination requested\n")
                return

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
    parser.add_argument("--exit-when-done", action="store_true", help="Exit immediately when runs finish instead of keeping the HTTP dashboard alive")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _attempt_termination(state: RunnerState) -> bool:
    """Attempt pod termination and update RunnerState with outcome."""
    with state.lock:
        state.phase = "terminating"
    ok, detail = terminate_pod(state.auto_terminate_action, os.environ.get("AUTO_TERMINATE_CMD"))
    print(f"[faber-demo] auto-{state.auto_terminate_action}: {detail}", flush=True)
    state.append_log(f"[faber-demo] auto-{state.auto_terminate_action}: {detail}")
    if ok:
        with state.lock:
            state.terminate_error = ""
        return True
    with state.lock:
        state.terminate_error = detail
        state.phase = "terminate_failed"
        state.countdown_remaining = None
    return False


def serve_until_shutdown(state: RunnerState) -> bool:
    """Keep the live dashboard serving after completion/cancellation/failure until shutdown or successful Terminate Now."""
    while not state.shutdown_requested.is_set():
        if state.terminate_now.is_set():
            state.terminate_now.clear()
            if _attempt_termination(state):
                return True
        time.sleep(0.5)
    return False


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
            print(f"[faber-demo] live dashboard listening on http://0.0.0.0:{args.http_port}", flush=True)
            print(f"[faber-demo] dashboard control token (for Cancel / Terminate Now): {state.control_token}", flush=True)
        except OSError as exc:
            print(f"[faber-demo] warning: could not bind HTTP dashboard on port {args.http_port}: {exc}", file=sys.stderr)

    if state.auto_terminate and state.pod_id and not has_termination_credentials(os.environ.get("AUTO_TERMINATE_CMD")):
        warn = "AUTO_TERMINATE=1 on RunPod but no RUNPOD_API_KEY or ~/.runpod/config.toml was detected"
        print(f"[faber-demo] warning: {warn}", file=sys.stderr, flush=True)
        with state.lock:
            state.terminate_error = warn

    def _handle_signal(_signum: int, _frame: Any) -> None:
        with state.lock:
            state.shutdown_requested.set()
            proc = state._active_proc
        if proc is not None:
            state._stop_proc_tree(proc)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    with state.lock:
        state.phase = "running"

    any_failed = False
    for idx, demo in enumerate(state.demos):
        if state.terminate_now.is_set() or state.shutdown_requested.is_set():
            break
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
            start_new_session=True,
        )
        state.set_active_proc(proc)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                state.append_log(line, idx)
            rc = proc.wait()
        finally:
            state.set_active_proc(None)
        elapsed = round(time.monotonic() - t0, 2)

        report_path = Path(demo.out_dir) / "REPORT.md"
        receipt_path = Path(demo.out_dir) / "receipt.json"
        report_md = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
        receipt_rel = f"{demo.key}/receipt.json" if receipt_path.is_file() else ""

        aborted = state.terminate_now.is_set() or state.shutdown_requested.is_set()
        with state.lock:
            demo.exit_code = rc
            demo.elapsed_sec = elapsed
            demo.status = "aborted" if aborted and rc != 0 else ("passed" if rc == 0 else "failed")
            demo.report_md = report_md
            demo.receipt_rel = receipt_rel

        if report_md:
            print(f"\n--- {demo.key} REPORT.md ---\n{report_md}\n", flush=True)
        if rc != 0:
            any_failed = True
        if aborted:
            break

    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(state.snapshot(), indent=2) + "\n", encoding="utf-8")
    print(f"[faber-demo] complete (status={'FAILED' if any_failed else 'PASS'}); summary written to {summary_path}", flush=True)

    # Immediate user-requested termination (including mid-benchmark aborts).
    if state.terminate_now.is_set():
        state.terminate_now.clear()
        if _attempt_termination(state):
            if server is not None:
                server.shutdown()
            return 1 if any_failed else 0
    else:
        # Auto-terminate countdown (gives tweet/template users time to read or download results).
        should_terminate = (
            not state.shutdown_requested.is_set()
            and state.auto_terminate
            and (bool(state.pod_id) or bool(os.environ.get("AUTO_TERMINATE_CMD")))
        )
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
                while not state.shutdown_requested.is_set():
                    if state.cancel_terminate.is_set() or state.terminate_now.is_set():
                        break
                    rem = max(0, int(round(deadline - time.monotonic())))
                    with state.lock:
                        state.countdown_remaining = rem
                    if rem <= 0:
                        break
                    time.sleep(0.5)

            if state.terminate_now.is_set() or (not state.cancel_terminate.is_set() and not state.shutdown_requested.is_set()):
                state.terminate_now.clear()
                if _attempt_termination(state):
                    if server is not None:
                        server.shutdown()
                    return 1 if any_failed else 0
            elif state.cancel_terminate.is_set():
                print("[faber-demo] auto-terminate cancelled by user.", flush=True)

    with state.lock:
        if state.phase != "terminate_failed":
            state.phase = "done"
        state.countdown_remaining = None

    if server is not None and not args.exit_when_done and not state.shutdown_requested.is_set():
        print(
            f"[faber-demo] dashboard remains live on http://0.0.0.0:{args.http_port} "
            "(send SIGTERM/Ctrl+C or use Terminate Pod Now to exit).",
            flush=True,
        )
        serve_until_shutdown(state)

    if server is not None:
        server.shutdown()
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
