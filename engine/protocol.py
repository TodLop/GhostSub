"""Binary framed stdin (PCM + control JSON) and stdout JSONL protocol."""

from __future__ import annotations

import json
import struct
import sys
from typing import Any, BinaryIO

import numpy as np

MSG_PCM = 0x01
MSG_CTRL = 0x02

_HEADER = struct.Struct("<BI")
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MB safety cap


def encode_frame(msg_type: int, payload: bytes) -> bytes:
    """Pack a 5-byte little-endian header followed by raw payload."""
    return _HEADER.pack(msg_type, len(payload)) + payload


def encode_pcm(samples: np.ndarray) -> bytes:
    """Encode a 1-D float32 numpy array into a PCM frame."""
    arr = np.ascontiguousarray(samples, dtype="<f4")
    return encode_frame(MSG_PCM, arr.tobytes())


def encode_ctrl(command: dict[str, Any]) -> bytes:
    """Encode a control dictionary into a CTRL frame."""
    return encode_frame(MSG_CTRL, json.dumps(command, ensure_ascii=False).encode("utf-8"))


def _read_exact(stream: BinaryIO, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def read_frame(stream: BinaryIO) -> tuple[int, bytes] | None:
    """Read a single framed message from ``stream``. Returns None on EOF."""
    header = _read_exact(stream, _HEADER.size)
    if header is None:
        return None
    msg_type, length = _HEADER.unpack(header)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"Frame length {length} exceeds cap {MAX_FRAME_BYTES}")
    payload = _read_exact(stream, length) if length > 0 else b""
    if payload is None:
        return None
    return msg_type, payload


def decode_pcm(payload: bytes) -> np.ndarray:
    """Decode raw little-endian float32 bytes into a 1-D float32 numpy array."""
    if not payload:
        return np.empty(0, dtype=np.float32)
    usable = (len(payload) // 4) * 4
    return np.frombuffer(payload[:usable], dtype="<f4").copy()


def decode_ctrl(payload: bytes) -> dict[str, Any]:
    """Decode a UTF-8 JSON control payload."""
    return json.loads(payload.decode("utf-8"))


def emit_event(event: dict[str, Any], out=None) -> None:
    """Write a single JSON line event to stdout and flush immediately."""
    target = out if out is not None else sys.stdout
    target.write(json.dumps(event, ensure_ascii=False) + "\n")
    target.flush()
