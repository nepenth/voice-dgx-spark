"""Zero-dependency stdlib HTTP server wrapping Fish Audio Realtime1-Mini-ATD (320ms semantic turn detection)."""
from __future__ import annotations

import base64
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

MODEL_DIR = os.environ.get("ATD_MODEL_DIR", "/var/cache/flare-voice/models/fishaudio--realtime1-mini-atd")
PREROLL_CHUNKS = int(os.environ.get("ATD_PREROLL_CHUNKS", "4"))
HOST = os.environ.get("ATD_HOST", "127.0.0.1")
PORT = int(os.environ.get("ATD_PORT", "8022"))

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from streaming_engine import AtdStreamingEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [flare_voice.atd] %(message)s")
log = logging.getLogger("flare_voice.atd")

_lock = threading.Lock()
_engine: AtdStreamingEngine | None = None
_active_session: str | None = None
_ready = False


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return  # quiet per-320ms-chunk access logs

    def do_GET(self) -> None:
        if self.path in ("/healthz", "/readyz"):
            if not _ready:
                _send_json(self, 503, {"ok": False, "detail": "loading"})
                return
            _send_json(self, 200, {
                "ok": True,
                "service": "flare-voice-atd",
                "vram_gib": round(torch.cuda.memory_allocated() / 1073741824, 2),
                "active_session": _active_session,
            })
            return
        _send_json(self, 404, {"error": "not found"})

    def do_POST(self) -> None:
        global _active_session
        if not _ready or _engine is None:
            _send_json(self, 503, {"error": "loading"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length) or b"{}")

        if self.path == "/v1/atd/reset":
            sid = str(req.get("session_id", "*"))
            with _lock:
                _engine.reset()
                _engine.run_preroll_head()
                _active_session = None if sid == "*" else sid
            _send_json(self, 200, {"ok": True})
            return

        if self.path == "/v1/atd/step":
            sid = str(req["session_id"])
            raw = base64.b64decode(req["pcm16_b64"])
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            playing = bool(req.get("playing", False))
            reset = bool(req.get("reset", False))
            with _lock:
                if reset:
                    _engine.reset()
                    _active_session = sid
                elif _active_session is None:
                    # Reuse pre-warmed preroll head from startup or /v1/atd/reset
                    _active_session = sid
                elif _active_session != sid:
                    _engine.reset()
                    _active_session = sid
                res = _engine.step(pcm, playing=playing)
            _send_json(self, 200, {
                "chunk": int(res.chunk),
                "raw": res.raw_token,
                "aggregated": res.aggregated_token,
                "decoded": res.decoded_token,
                "step_ms": round(float(res.step_ms), 2),
                "reset_due": res.reset_due,
            })
            return

        _send_json(self, 404, {"error": "not found"})


def main() -> None:
    global _engine, _ready
    t0 = time.perf_counter()
    log.info("Loading Fish ATD from %s ...", MODEL_DIR)
    eng = AtdStreamingEngine(MODEL_DIR, device="cuda", preroll_chunks=PREROLL_CHUNKS)
    eng.warmup()
    eng.run_preroll_head()
    _engine = eng
    _ready = True
    vram = torch.cuda.memory_allocated() / 1073741824
    log.info("Fish ATD ready in %.2fs (VRAM %.2f GiB) listening on %s:%d", time.perf_counter() - t0, vram, HOST, PORT)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
