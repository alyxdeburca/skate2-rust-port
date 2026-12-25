#!/usr/bin/env python3
"""Authenticated HTTP control server wrapping `skate2-pc --agent-control`.

Runs inside Google Cloud Run (`skate2-player`) with Xvfb + Vulkan (Lavapipe or GPU)
and a private GCS-mounted Skate 2 disc image, exposing turn-by-turn state + PNG frames
to an external AI agent (e.g. DeepSeek via `tools/agent_play.py`).
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


GAME_BIN = Path(os.environ.get("SKATE2_PC_BIN", "/app/skate2-pc"))
GAME_ROOT = os.environ.get("SKATE2_GAME_ROOT", "/mnt/builds/private-data/Skate 2 (USA).iso")
CTL_DIR = Path(os.environ.get("SKATE2_AGENT_CONTROL_DIR", "/tmp/agent-ctl"))
SAVE_DIR = Path(os.environ.get("SKATE2_SAVE_ROOT", "/tmp/agent-save"))
LOG_PATH = Path("/tmp/skate2-player.log")


class GameSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.log_fh: Any = None
        self.last_seq = 0
        self.boot_thread: threading.Thread | None = None
        self.boot_result: dict[str, Any] | None = None

    def start_async(self, *, fresh_save: bool = True, start_gameplay: bool = False) -> None:
        def _boot() -> None:
            with self.lock:
                self.boot_result = self.start(fresh_save=fresh_save, start_gameplay=start_gameplay)
        self.boot_thread = threading.Thread(target=_boot, daemon=True)
        self.boot_thread.start()

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    self._write_cmd("quit\n")
                    self.proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
            self.proc = None
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:  # noqa: BLE001
                pass
            self.log_fh = None

    def start(self, *, fresh_save: bool = False, start_gameplay: bool = False) -> dict[str, Any]:
        self.stop()
        if CTL_DIR.exists():
            shutil.rmtree(CTL_DIR, ignore_errors=True)
        CTL_DIR.mkdir(parents=True, exist_ok=True)
        if fresh_save and SAVE_DIR.exists():
            shutil.rmtree(SAVE_DIR, ignore_errors=True)
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        self.last_seq = 0

        env = dict(os.environ)
        env["SKATE2_GAME_ROOT"] = GAME_ROOT
        env["SKATE2_SAVE_ROOT"] = str(SAVE_DIR)
        env["SKATE2_AGENT_CONTROL"] = str(CTL_DIR)
        env["SKATE2_TEST_INVARIANTS"] = "1"
        env["SKATE2_DIAGNOSTIC_WINDOW_SIZE"] = "854x480"
        env["SKATE2_DIAGNOSTIC_BACKGROUND_WINDOW"] = "1"
        env["SKATE2_NO_MSAA"] = "1"
        if start_gameplay:
            env["SKATE2_AGENT_START_GAMEPLAY"] = "1"
        else:
            env.pop("SKATE2_AGENT_START_GAMEPLAY", None)
        if not env.get("VK_ICD_FILENAMES") and Path("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json").is_file():
            env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
            env["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
        env.pop("WAYLAND_DISPLAY", None)

        cmd = [
            "xvfb-run",
            "-a",
            "-s",
            "-screen 0 1280x720x24",
            str(GAME_BIN),
            "--live-skating",
            "--agent-control",
            str(CTL_DIR),
        ]
        if start_gameplay:
            cmd.append("--agent-start-gameplay")

        self.log_fh = LOG_PATH.open("w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd,
            cwd="/tmp",
            env=env,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return self._wait_for_seq(1, timeout_s=240.0)

    def _write_cmd(self, text: str) -> None:
        tmp = CTL_DIR / "cmd.txt.tmp"
        final = CTL_DIR / "cmd.txt"
        tmp.write_text(text, encoding="utf-8")
        tmp.rename(final)

    def _read_state(self) -> dict[str, Any] | None:
        state_path = CTL_DIR / "state.json"
        if not state_path.is_file():
            return None
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    def _tail_log(self, lines: int = 40) -> str:
        if not LOG_PATH.is_file():
            return ""
        return "\n".join(LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])

    def _encode_frame_png(self, frame_path: Path) -> str:
        if not frame_path.is_file():
            return ""
        raw = frame_path.read_bytes()
        # `render_capture` writes BMP bytes even for .png paths; convert to real PNG for smaller
        # HTTP payloads and universal agent vision compatibility.
        if raw[:2] == b"BM" and shutil.which("ffmpeg"):
            out_png = frame_path.with_suffix(".real.png")
            proc = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(frame_path), "-vf", "scale=960:-1", str(out_png)],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and out_png.is_file():
                encoded = base64.b64encode(out_png.read_bytes()).decode("ascii")
                out_png.unlink(missing_ok=True)
                return encoded
        return base64.b64encode(raw).decode("ascii")

    def _wait_for_seq(self, target_seq: int, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            state = self._read_state()
            if state and int(state.get("seq", 0)) >= target_seq:
                self.last_seq = int(state["seq"])
                frame_path = CTL_DIR / state["frame"]
                frame_b64 = self._encode_frame_png(frame_path)
                # Keep disk tidy: delete old frames beyond last 3.
                for old in sorted(CTL_DIR.glob("frame_*.png"))[:-3]:
                    old.unlink(missing_ok=True)
                return {"ok": True, "state": state, "frame_b64": frame_b64, "log_tail": self._tail_log(12)}
            if self.proc is not None and self.proc.poll() is not None:
                return {
                    "ok": False,
                    "error": f"skate2-pc exited with code {self.proc.returncode}",
                    "log_tail": self._tail_log(60),
                }
            time.sleep(0.05)
        return {"ok": False, "error": f"timed out waiting for seq>={target_seq}", "log_tail": self._tail_log(40)}

    def get_current(self) -> dict[str, Any]:
        with self.lock:
            state = self._read_state()
            if not state:
                return {"ok": False, "error": "no state yet", "alive": self.proc is not None and self.proc.poll() is None, "log_tail": self._tail_log(30)}
            frame_path = CTL_DIR / state["frame"]
            frame_b64 = self._encode_frame_png(frame_path)
            return {"ok": True, "state": state, "frame_b64": frame_b64, "log_tail": self._tail_log(12)}

    def step(self, cmd_text: str, timeout_s: float = 180.0) -> dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return {"ok": False, "error": "skate2-pc is not running; call /restart", "log_tail": self._tail_log(40)}
            target_seq = self.last_seq + 1
            self._write_cmd(cmd_text)
            return self._wait_for_seq(target_seq, timeout_s=timeout_s)

    def restart(self, *, fresh_save: bool, start_gameplay: bool) -> dict[str, Any]:
        with self.lock:
            return self.start(fresh_save=fresh_save, start_gameplay=start_gameplay)


SESSION: GameSession | None = None


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        assert SESSION is not None
        if self.path == "/health":
            self._send_json({"ok": True, "alive": SESSION.proc is not None and SESSION.proc.poll() is None, "seq": SESSION.last_seq})
        elif self.path == "/state":
            res = SESSION.get_current()
            self._send_json(res, code=200 if res.get("ok") else 503)
        else:
            self._send_json({"ok": False, "error": f"unknown path {self.path}"}, code=404)

    def do_POST(self) -> None:  # noqa: N802
        assert SESSION is not None
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/step":
            cmd_text = str(body.get("cmd", "ticks 30\n"))
            timeout_s = float(body.get("timeout_s", 180.0))
            res = SESSION.step(cmd_text, timeout_s=timeout_s)
            self._send_json(res, code=200 if res.get("ok") else 500)
        elif self.path == "/restart":
            res = SESSION.restart(
                fresh_save=bool(body.get("fresh_save", False)),
                start_gameplay=bool(body.get("start_gameplay", False)),
            )
            self._send_json(res, code=200 if res.get("ok") else 500)
        else:
            self._send_json({"ok": False, "error": f"unknown path {self.path}"}, code=404)


def main() -> None:
    global SESSION  # noqa: PLW0603
    SESSION = GameSession()
    SESSION.start_async(fresh_save=True, start_gameplay=False)
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)

    def _shutdown(_signum: int, _frame: Any) -> None:
        if SESSION is not None:
            SESSION.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"skate2 agent_play_server listening on :{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
