#!/usr/bin/env python3
"""Render promo/promo.html into deterministic MP4/GIF/stills using headless Chrome + ffmpeg.

Zero external Python packages required (pure stdlib RFC6455 WebSocket CDP client).

Examples:
    python3 promo/render.py --lang ko --out promo/ghostsub-ko.mp4
    python3 promo/render.py --lang en --out promo/ghostsub-en.mp4 --gif promo/demo.gif
    python3 promo/render.py --lang ja --out promo/ghostsub-ja.mp4
    python3 promo/render.py --lang ko --stills /tmp/ghostsub_stills
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class SimpleCDPClient:
    """Minimal pure-stdlib WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        self._sock = socket.create_connection((host, port), timeout=30.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed")
            buf += chunk
        header_end = buf.index(b"\r\n\r\n") + 4
        if b"101" not in buf[:header_end]:
            raise RuntimeError(f"CDP WebSocket handshake failed: {buf[:header_end]!r}")
        self._rx = bytearray(buf[header_end:])
        self._next_id = 1

    def _read_exact(self, n: int) -> bytes:
        while len(self._rx) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise RuntimeError("CDP WebSocket closed unexpectedly")
            self._rx.extend(chunk)
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> str:
        chunks: list[bytes] = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", self._read_exact(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", self._read_exact(8))
            mask_key = self._read_exact(4) if masked else b""
            data = self._read_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise RuntimeError("CDP WebSocket closed by Chrome")
            if opcode == 0x9:  # ping -> pong
                continue
            chunks.append(data)
            if fin:
                return b"".join(chunks).decode("utf-8")

    def call(self, method: str, params: dict | None = None, session_id: str | None = None) -> dict:
        call_id = self._next_id
        self._next_id += 1
        msg: dict = {"id": call_id, "method": method, "params": params or {}}
        if session_id:
            msg["sessionId"] = session_id
        self._send_text(json.dumps(msg))
        while True:
            raw = self._recv_message()
            obj = json.loads(raw)
            if obj.get("id") == call_id:
                if "error" in obj:
                    raise RuntimeError(f"CDP {method} error: {obj['error']}")
                return obj.get("result", {})

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", choices=["ko", "en", "ja"], default="ko")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", type=Path, default=None, help="Output MP4 path")
    ap.add_argument("--gif", type=Path, default=None, help="Output lightweight README GIF path (960x540 @ 15fps)")
    ap.add_argument("--stills", type=Path, default=None, help="Save key scene stills for visual inspection")
    args = ap.parse_args()

    if not Path(CHROME).is_file():
        raise FileNotFoundError(f"Google Chrome not found at {CHROME}")

    profile = Path(tempfile.mkdtemp(prefix="ghostsub-promo-"))
    chrome = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            f"--user-data-dir={profile}",
            "--remote-debugging-port=0",
            "--no-first-run",
            "--allow-file-access-from-files",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1920,1200",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cdp: SimpleCDPClient | None = None
    try:
        port_file = profile / "DevToolsActivePort"
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if port_file.exists():
                lines = port_file.read_text().splitlines()
                if len(lines) >= 2:
                    port = int(lines[0].strip())
                    ws_path = lines[1].strip()
                    cdp = SimpleCDPClient(f"ws://127.0.0.1:{port}{ws_path}")
                    break
            time.sleep(0.1)
        if cdp is None:
            raise RuntimeError("Timed out waiting for Chrome DevToolsActivePort")

        page = (Path(__file__).resolve().parent / "promo.html").as_uri() + f"?lang={args.lang}"
        tid = cdp.call("Target.createTarget", {"url": page})["targetId"]
        sid = cdp.call("Target.attachToTarget", {"targetId": tid, "flatten": True})["sessionId"]
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1920, "height": 1080, "deviceScaleFactor": 1, "mobile": False},
            sid,
        )
        time.sleep(0.8)

        def ev(expr: str):
            r = cdp.call(
                "Runtime.evaluate",
                {"expression": expr, "returnByValue": True, "awaitPromise": True},
                sid,
            )
            if r.get("exceptionDetails"):
                raise RuntimeError(json.dumps(r["exceptionDetails"], ensure_ascii=False)[:600])
            return r["result"].get("value")

        ev("Promise.all([document.fonts.ready, ...[...document.images].map((i) => i.decode())]).then(() => 1)")
        duration = float(ev("DURATION"))

        def capture(t: float) -> bytes:
            ev(f"seek({t:.4f})")
            data = cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 93}, sid)["data"]
            return base64.b64decode(data)

        if args.stills:
            args.stills.mkdir(parents=True, exist_ok=True)
            sample_times = [2.2, 6.6, 14.3, 18.0, 20.1, 25.0]
            for idx, st in enumerate(sample_times):
                if st < duration:
                    (args.stills / f"scene_{idx}_{st:04.1f}s.jpg").write_bytes(capture(st))
            print(f"Saved {len(sample_times)} stills to {args.stills} (duration={duration:.1f}s)")

        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            total = int(round(duration * args.fps))
            ff = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "image2pipe",
                    "-framerate",
                    str(args.fps),
                    "-c:v",
                    "mjpeg",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "21",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(args.out),
                ],
                stdin=subprocess.PIPE,
            )
            assert ff.stdin is not None
            for i in range(total):
                ff.stdin.write(capture(i / args.fps))
            ff.stdin.close()
            if ff.wait() != 0:
                return 1
            print(f"Rendered MP4: {args.out} ({duration:.1f}s, {total} frames)")

            if args.gif:
                args.gif.parent.mkdir(parents=True, exist_ok=True)
                # Convert rendered MP4 into crisp, compact 900px-wide 12fps README GIF
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(args.out),
                        "-vf",
                        "fps=12,scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
                        str(args.gif),
                    ],
                    check=True,
                )
                print(f"Rendered GIF: {args.gif} ({args.gif.stat().st_size / (1024 * 1024):.2f} MB)")

        return 0
    finally:
        if cdp:
            cdp.close()
        chrome.terminate()
        try:
            chrome.wait(timeout=8)
        except subprocess.TimeoutExpired:
            chrome.kill()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
