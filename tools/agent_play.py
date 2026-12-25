#!/usr/bin/env python3
"""CLI for an AI agent (e.g. DeepSeek) to play Skate 2 interactively via `skate2-player` on Cloud Run.

Every command prints compact JSON state (`seq`, `ui`, `career`, `skater`, `log_tail`) and writes the
latest 1280x720 screenshot to `--out-img` so the agent can visually inspect the screen.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


BUTTON_MASKS: dict[str, int] = {
    "UP": 0x0001,
    "DOWN": 0x0002,
    "LEFT": 0x0004,
    "RIGHT": 0x0008,
    "START": 0x0010,
    "BACK": 0x0020,
    "LS": 0x0040,
    "RS": 0x0080,
    "LB": 0x0100,
    "RB": 0x0200,
    "A": 0x1000,
    "B": 0x2000,
    "X": 0x4000,
    "Y": 0x8000,
}


def parse_buttons(spec: str | None) -> int:
    if not spec:
        return 0
    mask = 0
    for part in spec.replace("+", ",").split(","):
        token = part.strip().upper()
        if not token:
            continue
        if token in BUTTON_MASKS:
            mask |= BUTTON_MASKS[token]
        elif token.startswith("0X"):
            mask |= int(token, 16)
        else:
            mask |= int(token, 10)
    return mask


TOKEN_CACHE = Path("/tmp/.skate2_gcloud_id_token")


def get_identity_token(*, force_refresh: bool = False) -> str:
    if not force_refresh and TOKEN_CACHE.is_file():
        try:
            age = time.time() - TOKEN_CACHE.stat().st_mtime
            if age < 2700:  # 45 min (tokens last 60 min)
                cached = TOKEN_CACHE.read_text(encoding="utf-8").strip()
                if cached:
                    return cached
        except OSError:
            pass
    gcloud = shutil.which("gcloud") or "/home/alyx/.local/google-cloud-sdk/bin/gcloud"
    proc = subprocess.run(
        [gcloud, "auth", "print-identity-token"],
        capture_output=True,
        text=True,
        check=True,
    )
    tok = proc.stdout.strip()
    try:
        TOKEN_CACHE.write_text(tok, encoding="utf-8")
        TOKEN_CACHE.chmod(0o600)
    except OSError:
        pass
    return tok


def api_request(base_url: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    backoffs = [2, 4, 8, 15, 25, 35]
    last_err: dict[str, Any] = {"ok": False, "error": "request failed"}
    force_refresh = False
    for attempt in range(len(backoffs) + 1):
        token = get_identity_token(force_refresh=force_refresh)
        force_refresh = False
        req = urllib.request.Request(
            url,
            data=data,
            method="POST" if payload is not None else "GET",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=260) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401 and attempt < len(backoffs):
                force_refresh = True
                continue
            if exc.code in {429, 502, 503, 504} and attempt < len(backoffs):
                time.sleep(backoffs[attempt])
                continue
            try:
                return json.loads(body)
            except Exception:  # noqa: BLE001
                return {"ok": False, "error": f"HTTP {exc.code}: {body}"}
        except urllib.error.URLError as exc:
            last_err = {"ok": False, "error": f"URLError: {exc}"}
            if attempt < len(backoffs):
                time.sleep(backoffs[attempt])
                continue
            return last_err
    return last_err


def handle_response(res: dict[str, Any], out_img: str | None) -> int:
    frame_b64 = res.pop("frame_b64", "")
    if out_img and frame_b64:
        p = Path(out_img)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(base64.b64decode(frame_b64))
        res["saved_frame"] = str(p.resolve())
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Interactive Skate 2 controller CLI for AI agents")
    parser.add_argument("--url", default=os.environ.get("SKATE2_PLAYER_URL", ""), help="Cloud Run skate2-player URL")
    parser.add_argument("--out-img", default="/tmp/skate2_play/frame.png", help="Where to save latest screenshot PNG")
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("state", help="Fetch current state and frame without advancing ticks")

    p_press = sub.add_parser("press", help="Press one or more buttons (e.g. A, B, START, UP, LB+B) then wait")
    p_press.add_argument("buttons", help="Button names joined by + or , (e.g. A, DOWN, LB+B)")
    p_press.add_argument("--hold", type=int, default=8, help="Ticks to hold button(s)")
    p_press.add_argument("--wait", type=int, default=45, help="Neutral ticks after release")

    p_step = sub.add_parser("step", help="Advance ticks with held pad inputs")
    p_step.add_argument("--ticks", type=int, default=60)
    p_step.add_argument("--buttons", default="")
    p_step.add_argument("--lt", type=int, default=0)
    p_step.add_argument("--rt", type=int, default=0)
    p_step.add_argument("--lx", type=int, default=0)
    p_step.add_argument("--ly", type=int, default=0)
    p_step.add_argument("--rx", type=int, default=0)
    p_step.add_argument("--ry", type=int, default=0)

    p_ollie = sub.add_parser("ollie", help="Push, crouch right stick down, flick up to Ollie (optional spin/grab)")
    p_ollie.add_argument("--push-ticks", type=int, default=30)
    p_ollie.add_argument("--crouch-ticks", type=int, default=16)
    p_ollie.add_argument("--spin-x", type=int, default=0, help="Left stick X during air (-32767..32767)")
    p_ollie.add_argument("--grab", choices=["none", "lt", "rt", "both"], default="none")

    p_flip = sub.add_parser("flip", help="Execute a Flick-It flip trick")
    p_flip.add_argument("trick", choices=["kickflip", "heelflip", "shuvit", "tre"])
    p_flip.add_argument("--push-ticks", type=int, default=25)

    p_text = sub.add_parser("text", help="Type text into an active name/nickname prompt and accept")
    p_text.add_argument("value")
    p_text.add_argument("--wait", type=int, default=45)

    p_travel = sub.add_parser("travel", help="Travel to world coordinates")
    p_travel.add_argument("x", type=float)
    p_travel.add_argument("y", type=float)
    p_travel.add_argument("z", type=float)
    p_travel.add_argument("yaw", type=float, default=0.0, nargs="?")
    p_travel.add_argument("--wait", type=int, default=60)

    p_cmd = sub.add_parser("cmd", help="Send raw multi-line cmd.txt payload")
    p_cmd.add_argument("text")

    sub.add_parser("fullscreen", help="Toggle fullscreen and advance 30 ticks")

    p_signup = sub.add_parser("sign-up", help="Sign up for a named campaign challenge (e.g. m_1a_03_tutorial_fliptricks)")
    p_signup.add_argument("challenge")
    p_signup.add_argument("--wait", type=int, default=60)

    p_complete = sub.add_parser("complete-challenge", help="Mark a named progression challenge complete (for checkpoint setup)")
    p_complete.add_argument("challenge")
    p_complete.add_argument("--wait", type=int, default=30)

    p_activate = sub.add_parser("activate-challenge", help="Activate a challenge by title")
    p_activate.add_argument("title")
    p_activate.add_argument("--wait", type=int, default=60)

    sub.add_parser("abandon-challenge", help="Abandon the currently running challenge")
    sub.add_parser("force-objectives", help="Force active challenge objectives complete (diagnostic fallback)")

    p_cash = sub.add_parser("add-cash", help="Add career cash")
    p_cash.add_argument("amount", type=int)

    p_restart = sub.add_parser("restart", help="Restart skate2-pc cleanly")
    p_restart.add_argument("--fresh-save", action="store_true")
    p_restart.add_argument("--gameplay", action="store_true")

    sub.add_parser("recording-status", help="Inspect continuous MP4 recording progress")
    p_rec_flush = sub.add_parser("recording-flush", help="Flush/export continuous MP4 recording to GCS")
    p_rec_flush.add_argument("--finalize", action="store_true", help="Close live encoder and write final faststart MP4")

    args = parser.parse_args(argv)
    if not args.url:
        print("Error: set SKATE2_PLAYER_URL or pass --url", file=sys.stderr)
        return 2

    if args.action == "state":
        return handle_response(api_request(args.url, "/state"), args.out_img)
    if args.action == "recording-status":
        return handle_response(api_request(args.url, "/recording/status"), None)
    if args.action == "recording-flush":
        return handle_response(api_request(args.url, "/recording/flush", {"finalize": args.finalize}), None)
    if args.action == "restart":
        return handle_response(
            api_request(args.url, "/restart", {"fresh_save": args.fresh_save, "start_gameplay": args.gameplay}),
            args.out_img,
        )

    if args.action == "press":
        mask = parse_buttons(args.buttons)
        total = max(1, args.hold + args.wait)
        cmd_text = f"ticks {total}\npad 0..{max(1, args.hold)} buttons=0x{mask:04x}\n"
    elif args.action == "step":
        mask = parse_buttons(args.buttons)
        cmd_text = (
            f"ticks {args.ticks}\n"
            f"pad 0..{args.ticks} buttons=0x{mask:04x} lt={args.lt} rt={args.rt} "
            f"lx={args.lx} ly={args.ly} rx={args.rx} ry={args.ry}\n"
        )
    elif args.action == "ollie":
        t0 = args.push_ticks
        t1 = t0 + 10
        t2 = t1 + args.crouch_ticks
        t3 = t2 + 4
        t4 = t3 + 55
        lines = [f"ticks {t4}"]
        if t0 > 0:
            lines.append(f"pad 0..{t0} buttons=0x1000")
        lines.append(f"pad {t1}..{t2} ry=-32000")
        lines.append(f"pad {t2}..{t3} ry=32000")
        if args.spin_x != 0:
            lines.append(f"pad {t3}..{t3 + 30} lx={args.spin_x}")
        if args.grab == "lt":
            lines.append(f"pad {t3 + 4}..{t3 + 26} lt=255")
        elif args.grab == "rt":
            lines.append(f"pad {t3 + 4}..{t3 + 26} rt=255")
        elif args.grab == "both":
            lines.append(f"pad {t3 + 4}..{t3 + 26} lt=255 rt=255")
        cmd_text = "\n".join(lines) + "\n"
    elif args.action == "flip":
        t0 = args.push_ticks
        t1 = t0 + 8
        t2 = t1 + 14
        t3 = t2 + 4
        t4 = t3 + 60
        lines = [f"ticks {t4}"]
        if t0 > 0:
            lines.append(f"pad 0..{t0} buttons=0x1000")
        if args.trick == "kickflip":
            lines.append(f"pad {t1}..{t2} ry=-32000")
            lines.append(f"pad {t2}..{t3} rx=-28000 ry=20000")
        elif args.trick == "heelflip":
            lines.append(f"pad {t1}..{t2} ry=-32000")
            lines.append(f"pad {t2}..{t3} rx=28000 ry=20000")
        elif args.trick == "shuvit":
            lines.append(f"pad {t1}..{t2} ry=-32000")
            lines.append(f"pad {t2}..{t2 + 6} rx=30000 ry=-12000")
            lines.append(f"pad {t2 + 6}..{t2 + 12} rx=30000 ry=18000")
        else:  # tre flip (360 flip)
            lines.append(f"pad {t1}..{t2} rx=22000 ry=-26000")
            lines.append(f"pad {t2}..{t2 + 5} rx=30000 ry=-10000")
            lines.append(f"pad {t2 + 5}..{t2 + 10} rx=-26000 ry=24000")
        cmd_text = "\n".join(lines) + "\n"
    elif args.action == "text":
        cmd_text = f"ticks {args.wait}\ntext {args.value}\n"
    elif args.action == "travel":
        cmd_text = f"ticks {args.wait}\ntravel {args.x} {args.y} {args.z} {args.yaw}\n"
    elif args.action == "fullscreen":
        cmd_text = "ticks 30\nfullscreen\n"
    elif args.action == "sign-up":
        cmd_text = f"ticks {args.wait}\nsign_up {args.challenge}\n"
    elif args.action == "complete-challenge":
        cmd_text = f"ticks {args.wait}\ncomplete_challenge {args.challenge}\n"
    elif args.action == "activate-challenge":
        cmd_text = f"ticks {args.wait}\nactivate_challenge {args.title}\n"
    elif args.action == "abandon-challenge":
        cmd_text = "ticks 45\nabandon_challenge\n"
    elif args.action == "force-objectives":
        cmd_text = "ticks 45\nforce_objectives\n"
    elif args.action == "add-cash":
        cmd_text = f"ticks 15\nadd_cash {args.amount}\n"
    elif args.action == "cmd":
        cmd_text = args.text if args.text.endswith("\n") else args.text + "\n"
    else:
        return 2

    return handle_response(api_request(args.url, "/step", {"cmd": cmd_text}), args.out_img)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
