#!/usr/bin/env python3
"""Deterministic live-stack gate for Spark Voice V2 (/v1/realtime + Thinker + TTS + ATD).

Verifies:
  1. Health/readiness of Thinker (:8020), TTS (:8021), ATD (:8022), Gateway (:8765)
  2. Spoken turn triggered automatically by Fish ATD (zero manual commit) + TTFA
  3. Multi-turn warm TTFA (3 sequential turns)
  4. Concurrent 2-clause TTS KV-cache stress (catches kv=512 preemption/truncation)
  5. Long-summary downlink lead-cap & RMS continuity (catches client drain-timeout cutoffs)
  6. Parallel tool-calling accuracy directly on Thinker (:8020)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from typing import Any

import numpy as np
import websockets


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _tts_pcm24(tts_url: str, tts_model: str, voice: str, text: str, timeout: float = 45.0) -> tuple[bytes, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{tts_url}/v1/audio/speech",
        data=json.dumps({
            "model": tts_model,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        pcm = r.read()
    return pcm, time.perf_counter() - t0


def _downsample_24k_to_16k(pcm24: bytes) -> bytes:
    x = np.frombuffer(pcm24, dtype=np.int16)
    n_out = (x.size * 2) // 3
    pos = np.linspace(0, x.size - 1, n_out, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int32)
    i1 = np.minimum(i0 + 1, x.size - 1)
    frac = pos - i0
    y = x[i0].astype(np.float32) * (1.0 - frac) + x[i1].astype(np.float32) * frac
    return np.clip(np.round(y), -32768, 32767).astype(np.int16).tobytes()


def check_health(thinker_url: str, tts_url: str, atd_url: str, gw_http: str) -> dict[str, Any]:
    thinker = _http_json(f"{thinker_url}/v1/models", timeout=10)
    tts = _http_json(f"{tts_url}/v1/models", timeout=10)
    atd = _http_json(f"{atd_url}/readyz", timeout=10)
    gw = _http_json(f"{gw_http}/healthz", timeout=10)
    return {
        "pass": bool(thinker.get("data") and tts.get("data") and atd.get("ok") and gw.get("voices")),
        "thinker_model": thinker["data"][0]["id"],
        "tts_model": tts["data"][0]["id"],
        "atd_vram_gib": atd.get("vram_gib"),
        "voices": gw.get("voices", []),
    }


def check_concurrent_tts(tts_url: str, tts_model: str, voice: str) -> dict[str, Any]:
    clauses = [
        "Phase one reduced the gateway prebuffer to ninety milliseconds, tightened clause chunking, raised audio history to ten turns, and bumped the thinker cache to sixty five thousand tokens.",
        "Phase two upgraded the fish thinker to native MXFP8 with fifty seven millisecond cold latency and seventy six tokens per second decode while keeping TTS at eight bit.",
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_tts_pcm24, tts_url, tts_model, voice, c) for c in clauses]
        res = [f.result() for f in futs]
    items = []
    ok = True
    for idx, (pcm, wall) in enumerate(res):
        audio_s = len(pcm) / 48000.0
        rtf = wall / max(audio_s, 0.01)
        items.append({"clause": idx, "wall_s": round(wall, 2), "audio_s": round(audio_s, 2), "rtf": round(rtf, 3)})
        if audio_s < 4.0 or audio_s > 25.0 or rtf > 0.75:
            ok = False
    return {"pass": ok, "clauses": items}


def check_parallel_tools(thinker_url: str, thinker_model: str) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "ha_light_turn_off",
                "description": "Turn off a smart light by room or entity name.",
                "parameters": {"type": "object", "properties": {"entity": {"type": "string"}}, "required": ["entity"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ha_climate_set_temp",
                "description": "Set home thermostat target temperature in Fahrenheit.",
                "parameters": {"type": "object", "properties": {"temp_f": {"type": "integer"}}, "required": ["temp_f"]},
            },
        },
    ]
    t0 = time.perf_counter()
    resp = _http_json(
        f"{thinker_url}/v1/chat/completions",
        {
            "model": thinker_model,
            "messages": [
                {"role": "system", "content": "You are a helpful home assistant. Call tools directly without preamble."},
                {"role": "user", "content": "Turn off the living room lamp and set the thermostat to 68 degrees."},
            ],
            "tools": tools,
            "max_tokens": 256,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=30,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    tcs = resp["choices"][0]["message"].get("tool_calls") or []
    names = sorted(tc["function"]["name"] for tc in tcs)
    ok = names == ["ha_climate_set_temp", "ha_light_turn_off"]
    return {"pass": ok, "wall_ms": round(wall_ms, 1), "tool_calls": names}


async def check_ws_suite(ws_url: str, token: str, tts_url: str, tts_model: str, voice: str) -> dict[str, Any]:
    hdr = {"Authorization": f"Bearer {token}"} if token else {}

    # 1. Fish ATD automatic spoken turn (16 kHz PCM16 input, zero manual commit)
    speech24, _ = _tts_pcm24(tts_url, tts_model, voice, "What is two plus two?")
    speech16 = _downsample_24k_to_16k(speech24)
    stream16 = (b"\x00\x00" * 8000) + speech16 + (b"\x00\x00" * 32000)

    atd_events: list[str] = []
    atd_ttfa = None
    atd_txt: list[str] = []
    atd_audio = 0
    async with websockets.connect(ws_url, additional_headers=hdr) as ws:
        await ws.recv()
        for off in range(0, len(stream16), 3200):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(stream16[off : off + 3200]).decode("ascii"),
            }))
        t_commit = None
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            tp = m.get("type")
            if tp in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed"):
                atd_events.append(tp)
                if tp == "input_audio_buffer.speech_stopped":
                    t_commit = time.perf_counter()
            elif tp in ("response.audio.delta", "response.output_audio.delta"):
                if atd_ttfa is None and t_commit is not None:
                    atd_ttfa = (time.perf_counter() - t_commit) * 1000.0
                atd_audio += len(base64.b64decode(m["delta"]))
            elif tp in ("response.audio_transcript.delta", "response.output_audio_transcript.delta"):
                atd_txt.append(m.get("delta", ""))
            elif tp == "response.done":
                break
    atd_text = "".join(atd_txt).strip()
    atd_ok = (
        "input_audio_buffer.speech_stopped" in atd_events
        and ("four" in atd_text.lower() or "4" in atd_text)
        and atd_audio > 48000
        and (atd_ttfa or 9999) < 1500
    )

    # 2. Multi-turn warm TTFA
    warm_turns = []
    prompts = [
        "What is the capital of Oregon? Answer in one short sentence.",
        "What state is directly north of it? One short sentence.",
        "Name one famous river there. One short sentence.",
    ]
    async with websockets.connect(ws_url, additional_headers=hdr) as ws:
        await ws.recv()
        for p in prompts:
            t0 = time.perf_counter()
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": p}]},
            }))
            await ws.send(json.dumps({"type": "response.create"}))
            ttfa = None
            ab = 0
            txt = []
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                tp = m.get("type")
                if tp in ("response.audio.delta", "response.output_audio.delta"):
                    if ttfa is None:
                        ttfa = (time.perf_counter() - t0) * 1000.0
                    ab += len(base64.b64decode(m["delta"]))
                elif tp in ("response.audio_transcript.delta", "response.output_audio_transcript.delta"):
                    txt.append(m.get("delta", ""))
                elif tp == "response.done":
                    break
            warm_turns.append({
                "ttfa_ms": round(ttfa or 0.0, 1),
                "audio_s": round(ab / 96000.0, 2),
                "text": "".join(txt).strip(),
            })
    warm_ok = all(t["ttfa_ms"] > 0 and t["ttfa_ms"] < 1000 and t["audio_s"] >= 1.0 for t in warm_turns)

    # 3. Long-summary downlink pacing & RMS continuity
    summary_prompt = (
        "Summarize in 3 clear sentences for voice playback: Voice V2 upgraded the Thinker to native MXFP8 "
        "with 57ms cold TTFT and 76 tok/s decode, raised Qwen3-TTS Q8_0 KV cache to 8192 tokens for smooth "
        "concurrent synthesis, and added Fish ATD 320ms semantic turn detection on port 8022."
    )
    async with websockets.connect(ws_url, additional_headers=hdr) as ws:
        await ws.recv()
        t0 = time.perf_counter()
        await ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": summary_prompt}]},
        }))
        await ws.send(json.dumps({"type": "response.create"}))
        s_ttfa = None
        pcm_all = bytearray()
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
            tp = m.get("type")
            if tp in ("response.audio.delta", "response.output_audio.delta"):
                if s_ttfa is None:
                    s_ttfa = (time.perf_counter() - t0) * 1000.0
                pcm_all.extend(base64.b64decode(m["delta"]))
            elif tp == "response.done":
                break
        wall_s = time.perf_counter() - t0
    audio_s = len(pcm_all) / 96000.0
    queued_at_done_s = max(0.0, audio_s - (wall_s - (s_ttfa or 0.0) / 1000.0))
    x = np.frombuffer(bytes(pcm_all), dtype=np.int16).astype(np.float32)
    win_rms = [
        float(np.sqrt(np.mean(x[i : i + 96000] ** 2)))
        for i in range(0, len(x), 96000)
        if len(x[i : i + 96000]) >= 24000
    ]
    min_rms = min(win_rms) if win_rms else 0.0
    summary_ok = audio_s >= 8.0 and queued_at_done_s <= 13.5 and min_rms >= 250.0

    return {
        "atd_e2e": {
            "pass": atd_ok,
            "events": atd_events,
            "ttfa_ms": round(atd_ttfa or 0.0, 1),
            "audio_s": round(atd_audio / 96000.0, 2),
            "text": atd_text,
        },
        "warm_multiturn": {"pass": warm_ok, "turns": warm_turns},
        "summary_pacing_rms": {
            "pass": summary_ok,
            "ttfa_ms": round(s_ttfa or 0.0, 1),
            "wall_s": round(wall_s, 2),
            "audio_s": round(audio_s, 2),
            "queued_at_done_s": round(queued_at_done_s, 2),
            "min_2s_rms": round(min_rms, 1),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinker-url", default=os.environ.get("FLARE_THINKER_URL", "http://127.0.0.1:8020"))
    ap.add_argument("--tts-url", default=os.environ.get("FLARE_TTS_URL", "http://127.0.0.1:8021"))
    ap.add_argument("--atd-url", default=os.environ.get("FLARE_VOICE_ATD_URL", "http://127.0.0.1:8022"))
    ap.add_argument("--gateway-http", default="http://127.0.0.1:8765")
    ap.add_argument("--gateway-ws", default="ws://127.0.0.1:8765/v1/realtime")
    ap.add_argument("--token", default=os.environ.get("FLARE_VOICE_AUTH_TOKEN", ""))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    health = check_health(args.thinker_url, args.tts_url, args.atd_url, args.gateway_http)
    voice = health["voices"][0]
    conc = check_concurrent_tts(args.tts_url, health["tts_model"], voice)
    tools = check_parallel_tools(args.thinker_url, health["thinker_model"])
    ws_res = asyncio.run(check_ws_suite(args.gateway_ws, args.token, args.tts_url, health["tts_model"], voice))

    all_pass = all([
        health["pass"],
        conc["pass"],
        tools["pass"],
        ws_res["atd_e2e"]["pass"],
        ws_res["warm_multiturn"]["pass"],
        ws_res["summary_pacing_rms"]["pass"],
    ])
    report = {
        "suite": "voice_gate",
        "pass": all_pass,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "health": health,
        "concurrent_tts": conc,
        "parallel_tools": tools,
        **ws_res,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
