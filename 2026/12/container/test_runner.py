#!/usr/bin/env python3
"""Unit and live HTTP-dashboard tests for 2026/12/container/demo-runner.py (no GPU required)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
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

    def test_live_http_dashboard_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            (out_root / "stencil").mkdir()
            (out_root / "stencil" / "receipt.json").write_text('{"ok": true}\n', encoding="utf-8")

            hw = RUNNER.HardwareInfo(8, "B300 SXM6", 268.6, "595.112", "GPU0 NV18 GPU1")
            state = RUNNER.RunnerState(hw, "faber 1.33.0", out_root, True, 180, "remove")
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
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                    html_body = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("NVLink Stencil", html_body)
                    self.assertIn("Auto-remove in 120s", html_body)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(payload["phase"], "countdown")
                    self.assertEqual(payload["demos"][0]["status"], "passed")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/files/stencil/receipt.json", timeout=5) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8")), {"ok": True})
                # Cancel auto-terminate via POST
                req = urllib.request.Request(f"http://127.0.0.1:{port}/api/cancel-terminate", method="POST")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertTrue(state.cancel_terminate.is_set())
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
