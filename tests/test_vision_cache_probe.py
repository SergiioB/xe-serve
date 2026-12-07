"""Vision prefix-cache probe for xe-serve v0.7.1+.

Sends same-image and distinct-image vision requests to a running server and
reports cached_tokens for each. The release notes for v0.7.1 report a
cached=2048 bit-exact hit on the same image and cached=0 on a distinct image
with identical dimensions and token IDs (PR #28, image content-hash keying).

Usage:
    python3 tests/test_vision_cache_probe.py [BASE_URL]

Defaults to http://127.0.0.1:8001. The server must run with --vision and a
prefix-cache budget.
"""

import base64
import json
import struct
import sys
import urllib.request
import zlib


def _chunk(typ: bytes, data: bytes) -> bytes:
    c = typ + data
    return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)


def _mkpng(w: int, h: int, rgb: tuple) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b""
    for _ in range(h):
        raw += b"\x00" + bytes(rgb) * w
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


def _ask(base: str, b64: str, label: str) -> None:
    body = {
        "model": "Qwen4-35B-A3B-XeBit4.9",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this image? One word."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                ],
            }
        ],
        "max_tokens": 24,
        "temperature": 0,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    r = urllib.request.urlopen(req, timeout=180)
    d = json.loads(r.read())
    cached = d["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
    print(label, d["choices"][0]["message"]["content"], "cached:", cached, "prompt_tokens:", d["usage"].get("prompt_tokens"))


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001"
    red = base64.b64encode(_mkpng(576, 576, (255, 0, 0))).decode()
    blue = base64.b64encode(_mkpng(576, 576, (0, 0, 255))).decode()
    _ask(base, red, "576x576 red first:")
    _ask(base, red, "576x576 red again:")
    _ask(base, blue, "576x576 blue:")


if __name__ == "__main__":
    main()
