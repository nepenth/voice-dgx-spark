#!/usr/bin/env python3
"""Qwen3-TTS Q8_0 speed, audio integrity, and roundtrip WER evaluation.

Synthesizes 20 diverse English test prompts (conversational, numbers, technical terms,
multi-clause summaries) on Qwen3-TTS (:8021), measures RTF / audio RMS / clipping,
and computes roundtrip Word Error Rate (WER) by transcribing the synthesized WAV
through Fish Thinker's native audio encoder (:8020).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
import wave
from typing import Any

import numpy as np

PROMPTS = [
    "The capital of Oregon is Salem, located in the Willamette Valley.",
    "Turn off the living room lamp and set the thermostat to sixty eight degrees.",
    "Voice version two runs at seventy six tokens per second with fifty seven millisecond latency.",
    "Please remind me at three thirty tomorrow afternoon to check the backup logs.",
    "The Columbia River forms much of the border between Oregon and Washington.",
    "Memory headroom stays above forty gigabytes on node one and twenty seven on node two.",
    "Can you summarize the latest release notes in two short sentences?",
    "Flight four hundred twelve departs gate twelve at nine forty five in the morning.",
    "Thermal limits remained steady at sixty four degrees Celsius under sustained load.",
    "Hello! How can I help you with your home automation setup today?",
    "Yes, the front door is locked and all downstairs lights are currently turned off.",
    "Artificial intelligence benchmarks should always measure both accuracy and real-world latency.",
    "Switch the bedroom lights to warm white at thirty percent brightness.",
    "The quick brown fox jumps over the lazy dog near the quiet riverbank.",
    "Streaming audio synthesis must stay well below real time to prevent playback underruns.",
    "Your package was delivered to the porch at two fifteen this afternoon.",
    "Wait a second, let me double check the temperature sensor in the garage.",
    "Native eight-bit quantization preserves quality while cutting memory usage in half.",
    "There is a twenty percent chance of light rain later tonight around midnight.",
    "All seven cluster services are healthy and responding within normal limits.",
]


def _norm_words(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [w for w in s.split() if w]


def _wer(ref: str, hyp: str) -> float:
    r = _norm_words(ref)
    h = _norm_words(hyp)
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1] / len(r)


def _pcm24_to_wav16_b64(pcm24: bytes) -> str:
    x = np.frombuffer(pcm24, dtype=np.int16)
    n_out = min((x.size * 2) // 3, 16000 * 29)  # stay within Thinker 30s audio window
    pos = np.linspace(0, min(x.size - 1, (n_out * 3) // 2), n_out, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int32)
    i1 = np.minimum(i0 + 1, x.size - 1)
    frac = pos - i0
    y = np.clip(np.round(x[i0] * (1.0 - frac) + x[i1] * frac), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(y.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts-url", default=os.environ.get("FLARE_TTS_URL", "http://127.0.0.1:8021"))
    ap.add_argument("--tts-model", default=os.environ.get("FLARE_TTS_MODEL", "qwen3-tts-12hz-1.7b-base"))
    ap.add_argument("--voice", default=os.environ.get("FLARE_VOICE_DEFAULT", "atlas_male"))
    ap.add_argument("--thinker-url", default=os.environ.get("FLARE_THINKER_URL", "http://127.0.0.1:8020"))
    ap.add_argument("--thinker-model", default=os.environ.get("FLARE_THINKER_MODEL", "fish-realtime1-mini-thinker"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rtfs: list[float] = []
    wers: list[float] = []
    rms_list: list[float] = []
    clip_pcts: list[float] = []
    items: list[dict[str, Any]] = []

    for idx, text in enumerate(PROMPTS):
        ts = time.perf_counter()
        req = urllib.request.Request(
            f"{args.tts_url}/v1/audio/speech",
            data=json.dumps({
                "model": args.tts_model,
                "input": text,
                "voice": args.voice,
                "response_format": "pcm",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            pcm = r.read()
        wall = time.perf_counter() - ts
        audio_s = len(pcm) / 48000.0
        rtf = wall / max(audio_s, 0.01)
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
        clip_pct = float(np.mean(np.abs(x) >= 32700.0) * 100.0) if x.size else 0.0

        # Roundtrip transcription via Thinker's native audio encoder
        wav_b64 = _pcm24_to_wav16_b64(pcm)
        treq = urllib.request.Request(
            f"{args.thinker_url}/v1/chat/completions",
            data=json.dumps({
                "model": args.thinker_model,
                "messages": [
                    {"role": "system", "content": "Transcribe the spoken audio verbatim. Output ONLY the exact words spoken, nothing else."},
                    {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]},
                ],
                "max_tokens": 96,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(treq, timeout=45) as r:
            hyp = (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()
        w = _wer(text, hyp)
        rtfs.append(rtf)
        wers.append(w)
        rms_list.append(rms)
        clip_pcts.append(clip_pct)
        items.append({
            "idx": idx,
            "audio_s": round(audio_s, 2),
            "wall_s": round(wall, 2),
            "rtf": round(rtf, 3),
            "rms": round(rms, 1),
            "wer_pct": round(w * 100.0, 2),
            "hyp": hyp,
        })

    mean_rtf = float(np.mean(rtfs))
    mean_wer = float(np.mean(wers) * 100.0)
    min_rms = float(np.min(rms_list))
    max_clip = float(np.max(clip_pcts))
    ok = mean_rtf < 0.50 and mean_wer < 10.0 and min_rms >= 500.0 and max_clip < 1.0
    report = {
        "suite": "tts_eval",
        "pass": ok,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "prompts": len(PROMPTS),
        "mean_rtf": round(mean_rtf, 3),
        "p95_rtf": round(float(np.percentile(rtfs, 95)), 3),
        "roundtrip_wer_pct": round(mean_wer, 2),
        "min_rms": round(min_rms, 1),
        "max_clip_pct": round(max_clip, 3),
        "items": items,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
