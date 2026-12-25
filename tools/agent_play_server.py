#!/usr/bin/env python3
"""Authenticated HTTP control server wrapping `skate2-pc --agent-control`.

Runs inside Google Cloud Run with Xvfb + Vulkan (Lavapipe or GPU) and a private GCS-mounted
Skate 2 disc image, exposing turn-by-turn state + PNG frames to an external AI agent (e.g.
DeepSeek via `tools/agent_play.py`), while optionally streaming every Nth simulation frame
into a continuous H.264 MP4 recording backed up to GCS.
"""

from __future__ import annotations

import base64
import collections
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
from urllib.parse import parse_qs, urlparse


GAME_BIN = Path(os.environ.get("SKATE2_PC_BIN", "/app/skate2-pc"))
GAME_ROOT = os.environ.get("SKATE2_GAME_ROOT", "/mnt/builds/private-data/Skate 2 (USA).iso")
CTL_DIR = Path(os.environ.get("SKATE2_AGENT_CONTROL_DIR", "/tmp/agent-ctl"))
REC_DIR = Path(os.environ.get("SKATE2_AGENT_RECORD_DIR", "/tmp/agent-rec"))
SAVE_DIR = Path(os.environ.get("SKATE2_SAVE_ROOT", "/tmp/agent-save"))
LOG_PATH = Path("/tmp/skate2-player.log")
RECORD_ENABLED = os.environ.get("SKATE2_AGENT_RECORD", "1").strip().lower() not in {"0", "false", "no", "off"}
RECORD_EVERY = max(1, int(os.environ.get("SKATE2_AGENT_RECORD_EVERY", "6")))
RECORD_FPS = max(1, int(os.environ.get("SKATE2_AGENT_RECORD_FPS", str(max(1, round(60 / RECORD_EVERY))))))
LIVE_PREVIEW_EVERY = max(1, int(os.environ.get("SKATE2_LIVE_PREVIEW_EVERY", "1")))
LIVE_PREVIEW_FPS = max(1, round(RECORD_FPS / LIVE_PREVIEW_EVERY))
RECORD_RUN_ID = os.environ.get("SKATE2_RECORD_RUN_ID", "playthrough").strip() or "playthrough"
RECORD_GCS_DIR = Path(os.environ.get("SKATE2_RECORD_GCS_DIR", "/mnt/builds/recordings"))
LIVE_MP4_PATH = Path(f"/tmp/{RECORD_RUN_ID}_live.mp4")


class VideoRecorder:
    """Continuously ingests atomic `rec_*.bmp` frames into a fragmented H.264 MP4 stream."""

    def __init__(self, rec_dir: Path, live_mp4: Path, gcs_dir: Path, run_id: str, fps: int) -> None:
        self.rec_dir = rec_dir
        self.live_mp4 = live_mp4
        self.gcs_dir = gcs_dir
        self.run_id = run_id
        self.fps = fps
        self.lock = threading.Lock()
        self.ring_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ffmpeg: subprocess.Popen[bytes] | None = None
        self.jpeg_ffmpeg: subprocess.Popen[bytes] | None = None
        self.frames_encoded = 0
        self.preview_frames = 0
        self.last_backup_frames = 0
        self.finalized_gcs_path: str | None = None
        self.last_error: str | None = None
        self.thread: threading.Thread | None = None
        self.live_ring: collections.deque[tuple[int, str]] = collections.deque(maxlen=400)

    def start(self) -> None:
        self.rec_dir.mkdir(parents=True, exist_ok=True)
        if not shutil.which("ffmpeg"):
            self.last_error = "ffmpeg not found"
            return
        self._open_ffmpeg()
        self._open_jpeg_encoder()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def _open_jpeg_encoder(self) -> None:
        if self.jpeg_ffmpeg is not None and self.jpeg_ffmpeg.poll() is None:
            return
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "image2pipe",
            "-vcodec",
            "bmp",
            "-i",
            "-",
            "-vf",
            "scale=854:480:force_original_aspect_ratio=decrease,pad=854:480:(ow-iw)/2:(oh-ih)/2",
            "-q:v",
            "6",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
        self.jpeg_ffmpeg = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        threading.Thread(target=self._jpeg_reader_loop, args=(self.jpeg_ffmpeg,), daemon=True).start()

    def _jpeg_reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        buf = bytearray()
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                soi = buf.find(b"\xff\xd8")
                if soi < 0:
                    buf.clear()
                    break
                if soi > 0:
                    del buf[:soi]
                eoi = buf.find(b"\xff\xd9", 2)
                if eoi < 0:
                    break
                jpg = bytes(buf[: eoi + 2])
                del buf[: eoi + 2]
                b64 = base64.b64encode(jpg).decode("ascii")
                with self.ring_lock:
                    self.preview_frames += 1
                    self.live_ring.append((self.preview_frames, b64))

    def _open_ffmpeg(self) -> None:
        if self.ffmpeg is not None and self.ffmpeg.poll() is None:
            return
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "image2pipe",
            "-vcodec",
            "bmp",
            "-framerate",
            str(self.fps),
            "-i",
            "-",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
            "-bf",
            "0",
            "-g",
            str(self.fps),
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-flush_packets",
            "1",
            "-movflags",
            "+frag_keyframe+empty_moov+default_base_moof",
            str(self.live_mp4),
        ]
        self.ffmpeg = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def _consume_ready_frames(self) -> int:
        if not self.rec_dir.is_dir():
            return 0
        # Only pick finalized `rec_NNNNNN.bmp` files (never `*.tmp.bmp`).
        candidates = sorted(
            p for p in self.rec_dir.glob("rec_*.bmp") if not p.name.endswith(".tmp.bmp")
        )
        if not candidates:
            return 0
        consumed = 0
        for bmp_path in candidates:
            try:
                data = bmp_path.read_bytes()
            except OSError:
                continue
            if len(data) < 54 or data[:2] != b"BM":
                bmp_path.unlink(missing_ok=True)
                continue
            if self.ffmpeg is None or self.ffmpeg.poll() is not None:
                self._open_ffmpeg()
            assert self.ffmpeg is not None and self.ffmpeg.stdin is not None
            try:
                self.ffmpeg.stdin.write(data)
                self.ffmpeg.stdin.flush()
                self.frames_encoded += 1
                consumed += 1
                if self.frames_encoded % LIVE_PREVIEW_EVERY == 0:
                    self._feed_live_jpeg(data)
            except BrokenPipeError as exc:
                self.last_error = f"ffmpeg pipe closed: {exc}"
                break
            finally:
                bmp_path.unlink(missing_ok=True)
        return consumed

    def _feed_live_jpeg(self, bmp_bytes: bytes) -> None:
        if self.jpeg_ffmpeg is None or self.jpeg_ffmpeg.poll() is not None:
            self._open_jpeg_encoder()
        if self.jpeg_ffmpeg is not None and self.jpeg_ffmpeg.stdin is not None:
            try:
                self.jpeg_ffmpeg.stdin.write(bmp_bytes)
                self.jpeg_ffmpeg.stdin.flush()
            except OSError:
                self.jpeg_ffmpeg = None

    def get_frames_since(self, since: int, limit: int = 90) -> dict[str, Any]:
        with self.ring_lock:
            items = [{"idx": idx, "jpg_b64": b64} for idx, b64 in self.live_ring if idx > since][:limit]
            preview_frames = self.preview_frames
        frames_encoded = self.frames_encoded
        return {
            "ok": True,
            "frames_encoded": frames_encoded,
            "preview_frames": preview_frames,
            "fps": self.fps,
            "preview_fps": LIVE_PREVIEW_FPS,
            "duration_s": round(frames_encoded / float(self.fps), 2),
            "frames": items,
        }

    def _backup_live_to_gcs(self) -> None:
        if not self.live_mp4.is_file() or self.live_mp4.stat().st_size == 0:
            return
        try:
            self.gcs_dir.mkdir(parents=True, exist_ok=True)
            dst = self.gcs_dir / f"{self.run_id}.live.mp4"
            tmp = self.gcs_dir / f".{self.run_id}.live.mp4.tmp"
            shutil.copyfile(self.live_mp4, tmp)
            os.replace(tmp, dst)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"gcs live backup failed: {exc}"

    def _run_loop(self) -> None:
        backup_interval = max(250, self.fps * 30)
        while not self.stop_event.is_set():
            with self.lock:
                self._consume_ready_frames()
                if self.frames_encoded - self.last_backup_frames >= backup_interval:
                    self._backup_live_to_gcs()
                    self.last_backup_frames = self.frames_encoded
            time.sleep(0.05)

    def drain(self) -> int:
        with self.lock:
            return self._consume_ready_frames()

    def status(self) -> dict[str, Any]:
        size = self.live_mp4.stat().st_size if self.live_mp4.is_file() else 0
        frames_encoded = self.frames_encoded
        return {
            "enabled": True,
            "run_id": self.run_id,
            "fps": self.fps,
            "record_every_ticks": RECORD_EVERY,
            "frames_encoded": frames_encoded,
            "duration_s": round(frames_encoded / float(self.fps), 2),
            "live_size_bytes": size,
            "finalized_gcs_path": self.finalized_gcs_path,
            "last_error": self.last_error,
        }

    def flush(self, *, finalize: bool = False) -> dict[str, Any]:
        with self.lock:
            self._consume_ready_frames()
            if finalize and self.ffmpeg is not None and self.ffmpeg.poll() is None:
                try:
                    if self.ffmpeg.stdin is not None:
                        self.ffmpeg.stdin.close()
                    self.ffmpeg.wait(timeout=30)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"ffmpeg finalize wait failed: {exc}"
                self.ffmpeg = None

            if not self.live_mp4.is_file() or self.live_mp4.stat().st_size == 0:
                return {"ok": False, "error": "no recorded video frames yet", "frames_encoded": self.frames_encoded}

            self.gcs_dir.mkdir(parents=True, exist_ok=True)
            final_local = Path(f"/tmp/{self.run_id}_faststart.mp4")
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(self.live_mp4),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(final_local),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            src_to_copy = final_local if proc.returncode == 0 and final_local.is_file() else self.live_mp4
            dst = self.gcs_dir / f"{self.run_id}.mp4"
            tmp = self.gcs_dir / f".{self.run_id}.mp4.tmp"
            shutil.copyfile(src_to_copy, tmp)
            os.replace(tmp, dst)
            size = dst.stat().st_size
            self.finalized_gcs_path = str(dst)
            return {
                "ok": True,
                "finalized": finalize,
                "frames_encoded": self.frames_encoded,
                "duration_s": round(self.frames_encoded / float(self.fps), 2),
                "size_bytes": size,
                "gcs_path": str(dst),
                "remux_ok": proc.returncode == 0,
            }

    def shutdown(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        try:
            self.flush(finalize=True)
        except Exception:  # noqa: BLE001
            pass


class GameSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.log_fh: Any = None
        self.last_seq = 0
        self.boot_thread: threading.Thread | None = None
        self.boot_result: dict[str, Any] | None = None
        self.recorder: VideoRecorder | None = None
        if RECORD_ENABLED:
            self.recorder = VideoRecorder(REC_DIR, LIVE_MP4_PATH, RECORD_GCS_DIR, RECORD_RUN_ID, RECORD_FPS)
            self.recorder.start()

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
        if self.recorder is not None:
            self.recorder.drain()

    def start(self, *, fresh_save: bool = False, start_gameplay: bool = False) -> dict[str, Any]:
        self.stop()
        if CTL_DIR.exists():
            shutil.rmtree(CTL_DIR, ignore_errors=True)
        CTL_DIR.mkdir(parents=True, exist_ok=True)
        if RECORD_ENABLED:
            if self.recorder is not None:
                self.recorder.drain()
            if REC_DIR.exists():
                shutil.rmtree(REC_DIR, ignore_errors=True)
            REC_DIR.mkdir(parents=True, exist_ok=True)
        if fresh_save and SAVE_DIR.exists():
            shutil.rmtree(SAVE_DIR, ignore_errors=True)
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        self.last_seq = 0

        env = dict(os.environ)
        env["SKATE2_GAME_ROOT"] = GAME_ROOT
        env["SKATE2_SAVE_ROOT"] = str(SAVE_DIR)
        env["SKATE2_AGENT_CONTROL"] = str(CTL_DIR)
        env["SKATE2_TEST_INVARIANTS"] = "1"
        env["SKATE2_DIAGNOSTIC_WINDOW_SIZE"] = os.environ.get("SKATE2_DIAGNOSTIC_WINDOW_SIZE", "854x480")
        env["SKATE2_DIAGNOSTIC_BACKGROUND_WINDOW"] = "1"
        env["SKATE2_NO_MSAA"] = "1"
        if RECORD_ENABLED:
            env["SKATE2_AGENT_RECORD_DIR"] = str(REC_DIR)
            env["SKATE2_AGENT_RECORD_EVERY"] = str(RECORD_EVERY)
        else:
            env.pop("SKATE2_AGENT_RECORD_DIR", None)
        if start_gameplay:
            env["SKATE2_AGENT_START_GAMEPLAY"] = "1"
        else:
            env.pop("SKATE2_AGENT_START_GAMEPLAY", None)
        # Prefer hardware NVIDIA Vulkan ICD when a GPU is attached; fall back to Mesa Lavapipe on CPU-only.
        if not env.get("VK_ICD_FILENAMES"):
            nvidia_icds = [
                "/etc/vulkan/icd.d/nvidia_icd.json",
                "/usr/share/vulkan/icd.d/nvidia_icd.json",
                "/usr/local/nvidia/vulkan/icd.d/nvidia_icd.json",
            ]
            chosen_icd = next((p for p in nvidia_icds if Path(p).is_file()), None)
            nvidia_lib_dir = Path("/usr/local/nvidia/lib64")
            if nvidia_lib_dir.is_dir():
                prev_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{nvidia_lib_dir}:{prev_ld}" if prev_ld else str(nvidia_lib_dir)
            if chosen_icd is None and nvidia_lib_dir.is_dir():
                for candidate in ("libGLX_nvidia.so.0", "libEGL_nvidia.so.0"):
                    lib_path = nvidia_lib_dir / candidate
                    if lib_path.is_file():
                        gen_icd = Path("/tmp/nvidia_icd.json")
                        gen_icd.write_text(
                            json.dumps(
                                {
                                    "file_format_version": "1.0.0",
                                    "ICD": {
                                        "library_path": str(lib_path),
                                        "api_version": "1.3.277",
                                    },
                                }
                            ),
                            encoding="utf-8",
                        )
                        chosen_icd = str(gen_icd)
                        print(f"Generated NVIDIA Vulkan ICD at {gen_icd} -> {lib_path}", flush=True)
                        break
                if chosen_icd is None:
                    libs = sorted(p.name for p in nvidia_lib_dir.iterdir())[:30]
                    print(f"NVIDIA lib64 present but no GLX/EGL Vulkan ICD found; libs={libs}", flush=True)
            if chosen_icd:
                env["VK_ICD_FILENAMES"] = chosen_icd
                env["VK_DRIVER_FILES"] = chosen_icd
                env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
            elif Path("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json").is_file():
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
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(frame_path), "-vf", "scale=854:-1", str(out_png)],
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
                # Keep disk tidy: delete old step frames beyond last 3.
                for old in sorted(CTL_DIR.glob("frame_*.png"))[:-3]:
                    old.unlink(missing_ok=True)
                res: dict[str, Any] = {
                    "ok": True,
                    "state": state,
                    "frame_b64": frame_b64,
                    "log_tail": self._tail_log(40),
                }
                if self.recorder is not None:
                    res["recording"] = self.recorder.status()
                return res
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
                return {
                    "ok": False,
                    "error": "no state yet",
                    "alive": self.proc is not None and self.proc.poll() is None,
                    "log_tail": self._tail_log(40),
                }
            self.last_seq = int(state.get("seq", self.last_seq))
            frame_path = CTL_DIR / state["frame"]
            frame_b64 = self._encode_frame_png(frame_path)
            res: dict[str, Any] = {
                "ok": True,
                "state": state,
                "frame_b64": frame_b64,
                "log_tail": self._tail_log(40),
            }
            if self.recorder is not None:
                res["recording"] = self.recorder.status()
            return res

    def step(self, cmd_text: str, timeout_s: float = 210.0) -> dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return {"ok": False, "error": "skate2-pc is not running; call /restart", "log_tail": self._tail_log(40)}
            # Resync last_seq directly from state.json so a stale seq never livelocks.
            current_state = self._read_state()
            if current_state is not None:
                self.last_seq = int(current_state.get("seq", self.last_seq))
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
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/health":
            payload: dict[str, Any] = {
                "ok": True,
                "alive": SESSION.proc is not None and SESSION.proc.poll() is None,
                "seq": SESSION.last_seq,
                "gpu": Path("/dev/nvidia0").exists(),
            }
            if SESSION.recorder is not None:
                payload["recording"] = SESSION.recorder.status()
            self._send_json(payload)
        elif path == "/state":
            res = SESSION.get_current()
            self._send_json(res, code=200 if res.get("ok") else 503)
        elif path == "/recording/status":
            if SESSION.recorder is None:
                self._send_json({"ok": True, "enabled": False})
            else:
                self._send_json({"ok": True, **SESSION.recorder.status()})
        elif path == "/recording/frames":
            if SESSION.recorder is None:
                self._send_json({"ok": False, "error": "recording disabled"}, code=400)
            else:
                qs = parse_qs(parsed.query)
                since = int(qs.get("since", ["0"])[0])
                limit = max(1, min(150, int(qs.get("limit", ["90"])[0])))
                self._send_json(SESSION.recorder.get_frames_since(since, limit=limit))
        else:
            self._send_json({"ok": False, "error": f"unknown path {self.path}"}, code=404)

    def do_POST(self) -> None:  # noqa: N802
        assert SESSION is not None
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/step":
            cmd_text = str(body.get("cmd", "ticks 30\n"))
            timeout_s = float(body.get("timeout_s", 210.0))
            res = SESSION.step(cmd_text, timeout_s=timeout_s)
            self._send_json(res, code=200 if res.get("ok") else 500)
        elif self.path == "/restart":
            res = SESSION.restart(
                fresh_save=bool(body.get("fresh_save", False)),
                start_gameplay=bool(body.get("start_gameplay", False)),
            )
            self._send_json(res, code=200 if res.get("ok") else 500)
        elif self.path == "/recording/flush":
            if SESSION.recorder is None:
                self._send_json({"ok": False, "error": "recording disabled"}, code=400)
            else:
                res = SESSION.recorder.flush(finalize=bool(body.get("finalize", False)))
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
            if SESSION.recorder is not None:
                SESSION.recorder.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(
        f"skate2 agent_play_server listening on :{port} (record={RECORD_ENABLED}, every={RECORD_EVERY}t, fps={RECORD_FPS}, run_id={RECORD_RUN_ID})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
