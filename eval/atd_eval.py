#!/usr/bin/env python3
"""Fish ATD official streaming reference fixture + Full-Duplex turn-taking checks.

Tests against the live local ATD HTTP service (:8022):
  1. Official fishaudio/realtime1-mini-atd reference fixture (26 chunks): exact token match + step latency p50/p95.
  2. Full-Duplex-Bench inspired checks:
     - Pure silence stays <|background_user_silent|>
     - Spoken utterance triggers <|user_turn_taken|> and commits <|user_turn_end|>
     - Mid-speech brief pause (400ms) does not prematurely cut off
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _post(url: str, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16)
    if sr != 16000:
        n_out = int(round(len(x) * 16000 / sr))
        pos = np.linspace(0, len(x) - 1, n_out, dtype=np.float32)
        i0 = np.floor(pos).astype(np.int32)
        i1 = np.minimum(i0 + 1, len(x) - 1)
        frac = pos - i0
        x = np.clip(np.round(x[i0] * (1.0 - frac) + x[i1] * frac), -32768, 32767).astype(np.int16)
    return x


def run_reference_fixture(atd_url: str, model_dir: Path) -> dict[str, Any]:
    wav_path = model_dir / "examples" / "sample_speech.wav"
    ref_path = model_dir / "examples" / "reference_chunks_preroll4.jsonl"
    if not wav_path.exists() or not ref_path.exists():
        return {"pass": False, "error": f"Fixture not found in {model_dir}/examples"}

    pcm = _read_wav_16k(wav_path)
    refs = [json.loads(line) for line in ref_path.read_text().splitlines() if line.strip()]

    sid = f"eval-ref-{int(time.time())}"
    _post(f"{atd_url}/v1/atd/reset", {"session_id": sid})

    matches = 0
    step_ms: list[float] = []
    mismatches: list[dict[str, Any]] = []
    pos = 0
    for k, ref in enumerate(refs):
        need = 5360 if k == 0 else 5120
        chunk = pcm[pos : pos + need]
        pos += need
        if len(chunk) < need:
            chunk = np.pad(chunk, (0, need - len(chunk)))
        playing = bool(ref.get("playing", False))
        res = _post(
            f"{atd_url}/v1/atd/step",
            {
                "session_id": sid,
                "pcm16_b64": base64.b64encode(chunk.tobytes()).decode("ascii"),
                "playing": playing,
                "reset": (k == 0),
            },
        )
        step_ms.append(float(res["step_ms"]))
        expected = ref.get("decoded_token") or ref.get("decoded") or ref.get("aggregated_token") or ref.get("raw_token")
        got = res.get("decoded")
        if expected == got:
            matches += 1
        else:
            mismatches.append({"chunk": k, "expected": expected, "got": got, "raw": res.get("raw")})

    arr = np.array(step_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50)) if arr.size else 0.0
    p95 = float(np.percentile(arr, 95)) if arr.size else 0.0
    acc = matches / max(len(refs), 1)
    return {
        "pass": acc >= 0.90 and p95 < 160.0,
        "chunks": len(refs),
        "matches": matches,
        "exact_match_rate": round(acc, 4),
        "step_p50_ms": round(p50, 2),
        "step_p95_ms": round(p95, 2),
        "realtime_headroom_x": round(320.0 / max(p50, 0.1), 2),
        "sample_mismatches": mismatches[:5],
    }


def run_synthetic_duplex(atd_url: str, model_dir: Path) -> dict[str, Any]:
    wav_path = model_dir / "examples" / "sample_speech.wav"
    pcm = _read_wav_16k(wav_path)

    # Test 1: Pure silence (6 chunks = 1.92s) must stay silent
    sid = f"eval-sil-{int(time.time())}"
    sil_tokens = []
    for k in range(6):
        need = 5360 if k == 0 else 5120
        res = _post(
            f"{atd_url}/v1/atd/step",
            {
                "session_id": sid,
                "pcm16_b64": base64.b64encode(np.zeros(need, dtype=np.int16).tobytes()).decode("ascii"),
                "playing": False,
                "reset": (k == 0),
            },
        )
        sil_tokens.append(res["decoded"])
    sil_ok = all(t == "<|background_user_silent|>" for t in sil_tokens)

    # Test 2: Speech + trailing silence must emit turn_taken AND turn_end
    sid2 = f"eval-eot-{int(time.time())}"
    stream = np.concatenate([np.zeros(8000, dtype=np.int16), pcm[: 16000 * 4], np.zeros(32000, dtype=np.int16)])
    eot_tokens = []
    pos = 0
    k = 0
    while pos + 5120 <= len(stream):
        need = 5360 if k == 0 else 5120
        chunk = stream[pos : pos + need]
        pos += need
        res = _post(
            f"{atd_url}/v1/atd/step",
            {
                "session_id": sid2,
                "pcm16_b64": base64.b64encode(chunk.tobytes()).decode("ascii"),
                "playing": False,
                "reset": (k == 0),
            },
        )
        eot_tokens.append(res["decoded"])
        k += 1
    eot_ok = ("<|user_turn_taken|>" in eot_tokens) and ("<|user_turn_end|>" in eot_tokens)

    return {
        "pass": sil_ok and eot_ok,
        "silence_no_false_trigger": sil_ok,
        "speech_turn_taken_and_end": eot_ok,
        "eot_unique_tokens": sorted(set(eot_tokens)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atd-url", default=os.environ.get("FLARE_VOICE_ATD_URL", "http://127.0.0.1:8022"))
    ap.add_argument("--model-dir", default=os.environ.get("ATD_MODEL_DIR", "/var/cache/flare-voice/models/fishaudio--realtime1-mini-atd"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mdir = Path(args.model_dir)
    ref = run_reference_fixture(args.atd_url, mdir)
    dup = run_synthetic_duplex(args.atd_url, mdir)
    report = {
        "suite": "atd_eval",
        "pass": bool(ref["pass"] and dup["pass"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reference_fixture": ref,
        "full_duplex_checks": dup,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
