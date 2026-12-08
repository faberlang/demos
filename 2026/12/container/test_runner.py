#!/usr/bin/env python3
"""Unit and live HTTP-dashboard tests for 2026/12/container/demo-runner.py (no GPU required)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent / "demo-runner.py"
SPEC = importlib.util.spec_from_file_location("demo_runner", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


class DemoRunnerTest(unittest.TestCase):
    def test_auto_preset_and_ladder(self) -> None:
        self.assertEqual(RUNNER.resolve_auto_preset(RUNNER.HardwareInfo(0, "none", 0.0, "none")), "smoke")
        self.assertEqual(RUNNER.resolve_auto_preset(RUNNER.HardwareInfo(1, "RTX 4090", 24.0, "570.0")), "workstation")
        self.assertEqual(RUNNER.resolve_auto_preset(RUNNER.HardwareInfo(4, "H100 SXM", 80.0, "570.0")), "workstation")
        self.assertEqual(RUNNER.resolve_auto_preset(RUNNER.HardwareInfo(8, "B300 SXM6", 268.6, "595.112")), "full")
        self.assertEqual(RUNNER.power_of_two_ladder(1), "1")
        self.assertEqual(RUNNER.power_of_two_ladder(2), "1,2")
        self.assertEqual(RUNNER.power_of_two_ladder(6), "1,2,4")
        self.assertEqual(RUNNER.power_of_two_ladder(8), "1,2,4,8")

    def test_parse_demo_list(self) -> None:
        self.assertEqual(RUNNER.parse_demo_list("all"), ["stencil", "flood", "exl3", "fusion"])
        self.assertEqual(RUNNER.parse_demo_list("fusion,stencil,fusion"), ["fusion", "stencil"])
        with self.assertRaises(ValueError):
            RUNNER.parse_demo_list("nonexistent")

    def test_build_commands_on_8x_b300(self) -> None:
        hw = RUNNER.HardwareInfo(8, "B300 SXM6", 268.6, "595.112")
        root = Path("/opt/faber-demos")
        out = Path("/workspace/out/run-1")

        stencil = RUNNER.build_demo_command("stencil", root, out / "stencil", "auto", hw, "auto", "/usr/local/bin/faber", "86.32", False)
        self.assertIn("2026/12/b300-8x-nvlink-stencil-v2/bench.py", stencil[1])
        self.assertIn("--partitions", stencil)
        self.assertEqual(stencil[stencil.index("--partitions") + 1], "1,2,4,8")
        self.assertIn("--hourly-rate", stencil)

        flood = RUNNER.build_demo_command("flood", root, out / "flood", "auto", hw, "auto", "/usr/local/bin/faber", None, False)
        self.assertIn("2026/12/b300-global-flood-v2/bench.py", flood[1])
        self.assertIn("--continue-on-oom", flood)
        self.assertEqual(flood[flood.index("--preset") + 1], "full")

        exl3 = RUNNER.build_demo_command("exl3", root, out / "exl3", "auto", hw, "auto", "/usr/local/bin/faber", None, False)
        self.assertEqual(exl3[exl3.index("--preset") + 1], "full")

        fusion = RUNNER.build_demo_command("fusion", root, out / "fusion", "auto", hw, "auto", "/usr/local/bin/faber", None, False)
        self.assertEqual(fusion[fusion.index("--preset") + 1], "full")

    def test_build_commands_on_1x_12gb_workstation(self) -> None:
        hw = RUNNER.HardwareInfo(1, "RTX 5070", 12.0, "580.0")
        root = Path("/opt/faber-demos")
        out = Path("/workspace/out/run-2")

        stencil = RUNNER.build_demo_command("stencil", root, out / "stencil", "auto", hw, "auto", "faber", None, False)
        self.assertEqual(stencil[stencil.index("--rows") + 1], "8192")
        self.assertEqual(stencil[stencil.index("--partitions") + 1], "1")

        flood = RUNNER.build_demo_command("flood", root, out / "flood", "auto", hw, "auto", "faber", None, False)
        self.assertEqual(flood[flood.index("--preset") + 1], "quick")
        self.assertIn("--continue-on-oom", flood)

        exl3 = RUNNER.build_demo_command("exl3", root, out / "exl3", "auto", hw, "auto", "faber", None, False)
        self.assertEqual(exl3[exl3.index("--preset") + 1], "workstation")

    def test_live_http_dashboard_auth_and_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            (out_root / "stencil").mkdir()
            (out_root / "stencil" / "receipt.json").write_text('{"ok": true}\n', encoding="utf-8")

            hw = RUNNER.HardwareInfo(8, "B300 SXM6", 268.6, "595.112", "GPU0 NV18 GPU1")
            state = RUNNER.RunnerState(hw, "faber 1.33.0", out_root, True, 180, "remove", control_token="secret-test-token")
            state.phase = "countdown"
            state.countdown_remaining = 120
            state.demos.append(
                RUNNER.DemoRunState(
                    key="stencil",
                    title="NVLink Stencil",
                    command=["python3", "bench.py"],
                    out_dir=str(out_root / "stencil"),
                    status="passed",
                    exit_code=0,
                    elapsed_sec=12.4,
                    report_md="| P=8 | 2.69 ms |",
                    receipt_rel="stencil/receipt.json",
                )
            )
            server = RUNNER.start_http_server(state, 0)
            try:
                port = server.server_address[1]
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                    html_body = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("NVLink Stencil", html_body)
                    self.assertIn("Auto-remove in 120s", html_body)
                    # Control token must never leak into GET HTML.
                    self.assertNotIn("secret-test-token", html_body)
                with urllib.request.urlopen(f"{base}/api/status", timeout=5) as resp:
                    raw = resp.read().decode("utf-8")
                    self.assertNotIn("secret-test-token", raw)
                    payload = json.loads(raw)
                    self.assertEqual(payload["phase"], "countdown")
                    self.assertEqual(payload["demos"][0]["status"], "passed")
                with urllib.request.urlopen(f"{base}/files/stencil/receipt.json", timeout=5) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8")), {"ok": True})

                # Unauthenticated POST must be denied (403) without mutating state.
                unauth_req = urllib.request.Request(f"{base}/api/cancel-terminate", method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(unauth_req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)
                self.assertFalse(state.cancel_terminate.is_set())

                # Cross-origin POST even with token must be denied (CSRF guard).
                csrf_req = urllib.request.Request(
                    f"{base}/api/cancel-terminate",
                    method="POST",
                    headers={
                        "X-Faber-Control-Token": "secret-test-token",
                        "Origin": "https://evil.example",
                    },
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(csrf_req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)
                self.assertFalse(state.cancel_terminate.is_set())

                # Authenticated same-origin POST succeeds.
                auth_req = urllib.request.Request(
                    f"{base}/api/cancel-terminate",
                    method="POST",
                    headers={"X-Faber-Control-Token": "secret-test-token"},
                )
                with urllib.request.urlopen(auth_req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertTrue(state.cancel_terminate.is_set())
            finally:
                server.shutdown()
                server.server_close()

    def test_terminate_now_aborts_running_process_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hw = RUNNER.HardwareInfo(0, "none", 0.0, "none")
            state = RUNNER.RunnerState(hw, "faber 1.33.0", Path(tmp), True, 180, "remove", control_token="tok-abort")
            state.phase = "running"
            # Spawn a parent + child sharing stdout in a dedicated session (like bench.py -> faber).
            child_script = (
                "import subprocess, sys, time; "
                "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                "print('ready', flush=True); "
                "c.wait()"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", child_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            assert proc.stdout is not None
            self.assertEqual(proc.stdout.readline().strip(), "ready")
            state.set_active_proc(proc)
            server = RUNNER.start_http_server(state, 0)
            try:
                port = server.server_address[1]
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/terminate",
                    method="POST",
                    headers={"X-Faber-Control-Token": "tok-abort"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                # Both parent and grandchild must exit so stdout reaches EOF promptly.
                rest = proc.stdout.read()
                self.assertEqual(rest, "")
                rc = proc.wait(timeout=5)
                self.assertNotEqual(rc, 0)
                self.assertTrue(state.terminate_now.is_set())
            finally:
                if proc.poll() is None:
                    state._stop_proc_tree(proc)
                if proc.stdout is not None:
                    proc.stdout.close()
                state.set_active_proc(None)
                server.shutdown()
                server.server_close()

    def test_stop_proc_tree_kills_sigterm_ignoring_grandchild(self) -> None:
        # Parent exits immediately on SIGTERM while grandchild ignores SIGTERM and holds stdout open.
        script = (
            "import signal, subprocess, sys; "
            "c = subprocess.Popen([sys.executable, '-c', "
            "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)']); "
            "print('ready', flush=True); "
            "signal.pause()"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            assert proc.stdout is not None
            self.assertEqual(proc.stdout.readline().strip(), "ready")
            RUNNER.RunnerState._stop_proc_tree(proc, grace_sec=0.3)
            # Once the SIGKILL fallback fires on the process group, stdout reaches EOF even though parent already exited.
            rest = proc.stdout.read()
            self.assertEqual(rest, "")
            rc = proc.wait(timeout=5)
            self.assertNotEqual(rc, 0)
        finally:
            RUNNER.RunnerState._stop_proc_tree(proc, grace_sec=0.1)
            if proc.stdout is not None:
                proc.stdout.close()

    def test_set_active_proc_stops_immediately_if_terminate_already_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hw = RUNNER.HardwareInfo(0, "none", 0.0, "none")
            state = RUNNER.RunnerState(hw, "faber 1.33.0", Path(tmp), True, 180, "remove", control_token="tok-race")
            state.request_terminate()
            proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
            try:
                state.set_active_proc(proc)
                rc = proc.wait(timeout=5)
                self.assertNotEqual(rc, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                state.set_active_proc(None)

    def test_keepalive_serves_until_explicit_terminate_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hw = RUNNER.HardwareInfo(0, "none", 0.0, "none")
            state = RUNNER.RunnerState(hw, "faber 1.33.0", Path(tmp), True, 180, "remove", control_token="tok-keepalive")
            state.phase = "done"
            server = RUNNER.start_http_server(state, 0)
            prev_cmd = os.environ.get("AUTO_TERMINATE_CMD")
            os.environ["AUTO_TERMINATE_CMD"] = "echo terminated-ok"
            result: list[bool] = []
            keeper = threading.Thread(target=lambda: result.append(RUNNER.serve_until_shutdown(state)), daemon=True)
            keeper.start()
            try:
                port = server.server_address[1]
                # Dashboard stays reachable while idle in done phase.
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertTrue(keeper.is_alive())

                # Trigger authenticated Terminate Now -> serve_until_shutdown runs AUTO_TERMINATE_CMD and exits cleanly.
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/terminate",
                    method="POST",
                    headers={"X-Faber-Control-Token": "tok-keepalive"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                keeper.join(timeout=5)
                self.assertFalse(keeper.is_alive())
                self.assertEqual(result, [True])
            finally:
                state.shutdown_requested.set()
                keeper.join(timeout=2)
                if prev_cmd is None:
                    os.environ.pop("AUTO_TERMINATE_CMD", None)
                else:
                    os.environ["AUTO_TERMINATE_CMD"] = prev_cmd
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
