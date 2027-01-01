"""Native Hyperflare Realtime Voice Gateway (/v1/realtime -> Fish Thinker TP2 + Qwen3-TTS + Tool/MCP Hub)."""
from __future__ import annotations

import asyncio
import base64
import collections
import io
import json
import logging
import os
import random
import re
import time
import uuid
import wave
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from flare_voice.gateway.tools import ToolRegistry

logging.basicConfig(
    level=os.environ.get("FLARE_VOICE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("flare_voice.gateway")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

INPUT_SAMPLE_RATE_HZ = 16000
TTS_SAMPLE_RATE_HZ = int(os.environ.get("FLARE_TTS_SAMPLE_RATE", "44100"))
DEFAULT_OUTPUT_SAMPLE_RATE_HZ = int(os.environ.get("FLARE_VOICE_OUTPUT_RATE", str(TTS_SAMPLE_RATE_HZ)))
TTS_CONCURRENCY = max(1, int(os.environ.get("FLARE_TTS_CONCURRENCY", "1")))
TTS_LANGUAGE = os.environ.get("FLARE_TTS_LANGUAGE", "auto").strip() or "auto"

_LANGUAGE_MAP = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "russian": "ru",
    "dutch": "nl",
    "polish": "pl",
    "auto": "auto",
}


def _normalize_tts_language(value: Any) -> str:
    if not isinstance(value, str):
        return TTS_LANGUAGE
    norm = value.strip().lower()
    if not norm:
        return TTS_LANGUAGE
    return _LANGUAGE_MAP.get(norm, norm)
PCM16_BYTES_PER_SAMPLE = 2
MAX_AUDIO_BASE64_CHARS = 350_000
MAX_AUDIO_DECODED_BYTES = 192 * 1024
MAX_TURN_AUDIO_BYTES = INPUT_SAMPLE_RATE_HZ * PCM16_BYTES_PER_SAMPLE * 30  # 30s cap
MAX_HISTORY_MESSAGES = 20
MAX_AUDIO_TURNS_IN_HISTORY = max(1, int(os.environ.get("FLARE_MAX_AUDIO_TURNS", "3")))
MAX_TOOL_HOPS = 4
TTS_SILENCE_CUTOFF_FRAMES = max(0, int(os.environ.get("FLARE_TTS_SILENCE_CUTOFF_FRAMES", "30")))
TTS_INSTRUCTIONS = os.environ.get("FLARE_TTS_INSTRUCTIONS", "").strip()

THINKER_URL = os.environ.get("FLARE_THINKER_URL", "http://127.0.0.1:8020").rstrip("/")
THINKER_MODEL = os.environ.get("FLARE_THINKER_MODEL", "fish-realtime1-mini-thinker")
THINKER_ASR_MODE = os.environ.get("FLARE_THINKER_ASR_MODE", "chat").strip().lower()
THINKER_ENABLE_THINKING = os.environ.get("FLARE_THINKER_ENABLE_THINKING", "0").strip().lower() in ("1", "true", "yes", "on")
THINKER_MAX_TOKENS = max(64, int(os.environ.get("FLARE_THINKER_MAX_TOKENS", "512")))
VOICE_DEFAULT_MAX_TOKENS = max(64, int(os.environ.get("FLARE_VOICE_DEFAULT_MAX_TOKENS", "512")))
TTS_FIRST_SENT_MIN = max(12, int(os.environ.get("FLARE_TTS_FIRST_SENT_MIN", "24")))
TTS_FIRST_CLAUSE_MIN = max(24, int(os.environ.get("FLARE_TTS_FIRST_CLAUSE_MIN", "55")))
TTS_FIRST_WORD_MIN = max(40, int(os.environ.get("FLARE_TTS_FIRST_WORD_MIN", "85")))
THINKER_TEMPERATURE = float(os.environ.get("FLARE_THINKER_TEMPERATURE", "0.4"))
ASR_URL = os.environ.get("FLARE_ASR_URL", "").strip().rstrip("/")
AUDIO_TRANSCRIPT_WAIT_TIMEOUT_S = max(0.0, float(os.environ.get("FLARE_AUDIO_TRANSCRIPT_WAIT_S", "2.5")))
TTS_URL = os.environ.get("FLARE_TTS_URL", "http://127.0.0.1:8021").rstrip("/")
ATD_URL = os.environ.get("FLARE_VOICE_ATD_URL", "http://127.0.0.1:8022").rstrip("/")
TTS_MODEL = os.environ.get("FLARE_TTS_MODEL", "zonos3-small")
DEFAULT_VOICE = os.environ.get("FLARE_VOICE_DEFAULT", "aria_warm")
VOICES_DIR = Path(os.environ.get("FLARE_VOICES_DIR", "/var/lib/flare-voice/voices"))
TOOLS_CONFIG_PATH = os.environ.get("FLARE_VOICE_TOOLS_CONFIG", "/etc/flare-voice/tools.toml")
AUTH_TOKEN = os.environ.get("FLARE_VOICE_AUTH_TOKEN") or os.environ.get("AMPHION_AUTH_TOKEN", "")
MAX_SESSIONS = int(os.environ.get("FLARE_VOICE_MAX_SESSIONS", "4"))

DEFAULT_SYSTEM_INSTRUCTIONS = (
    "You are a warm, friendly, relaxed, natural live voice assistant. "
    "Speak with a helpful, upbeat, approachable tone—never clipped or annoyed. "
    "Keep spoken replies crisp and conversational (1 to 2 short sentences for simple questions, "
    "expanding only when the user explicitly asks for detail or a full summary). "
    "Avoid markdown formatting, bullet lists, parenthetical formulas, code fences, or stage directions "
    "in spoken responses. "
    "Whenever the user asks for live information (weather, news, scores, prices, current facts) "
    "or a smart-home/device action (lights, switches, sensors, thermostat), invoke the appropriate tool immediately in the same turn. "
    "Never say 'let me look that up', 'I am checking', or 'still working on it' in plain text "
    "without actually emitting the tool call—nothing is searched or controlled unless you call a tool, "
    "and the system automatically speaks a short cue when you call one. After receiving tool results, immediately answer the user in plain conversational speech using those results—do not call the same search again or emit <tool_call> tags."
)


def _evt_id() -> str:
    return f"evt_{uuid.uuid4().hex[:20]}"


def _pcm16_to_wav_b64(pcm16: bytes, sample_rate: int = INPUT_SAMPLE_RATE_HZ) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_message_text(item: Mapping[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for entry in content:
            if not isinstance(entry, Mapping):
                continue
            if entry.get("type") in ("input_text", "text", "output_text"):
                txt = entry.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        return "\n".join(parts)
    return ""


def _chat_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert flat Realtime API tool specs or Chat Completions specs to OpenAI chat tools."""
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        if isinstance(t.get("function"), Mapping) and isinstance(t["function"].get("name"), str):
            out.append(dict(t))
        elif isinstance(t.get("name"), str):
            fn: dict[str, Any] = {"name": t["name"]}
            if isinstance(t.get("description"), str):
                fn["description"] = t["description"]
            if isinstance(t.get("parameters"), Mapping):
                fn["parameters"] = dict(t["parameters"])
            out.append({"type": "function", "function": fn})
    return out


def merge_tool_specs(
    client_tools: list[dict[str, Any]],
    server_tools: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Merge client-declared and server-registered tools (client wins on name collision).

    Returns ``(merged_openai_tools, server_owned_names)``.
    """
    normalized_client = _chat_tools(client_tools)
    client_names = {t["function"]["name"] for t in normalized_client}
    merged: list[dict[str, Any]] = list(normalized_client)
    server_owned: set[str] = set()
    for st in _chat_tools(server_tools):
        name = st["function"]["name"]
        if name in client_names:
            continue
        merged.append(st)
        server_owned.add(name)
    return merged, server_owned


def _parse_inline_tool_calls(raw: str) -> list[dict[str, str]]:
    """Extract JSON tool calls from raw ``<tool_call>{...}`` blocks if the model emitted inline JSON."""
    results: list[dict[str, str]] = []
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = raw.find("<tool_call>", pos)
        if idx < 0:
            break
        brace = raw.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(raw, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        pos = end
        if isinstance(obj, Mapping) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            results.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:16]}",
                    "name": obj["name"],
                    "arguments": args_str,
                }
            )
    return results


def _count_audio_clips(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(isinstance(c, Mapping) and c.get("type") == "input_audio" for c in m["content"])
    )


def _compact_old_audio_history(
    history: list[dict[str, Any]],
    audio_transcripts: dict[int, str],
    max_audio_turns: int = MAX_AUDIO_TURNS_IN_HISTORY,
) -> None:
    """Replace excess older input_audio clips with text transcripts instead of dropping turns."""
    audio_indices = [
        i
        for i, m in enumerate(history)
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(isinstance(c, Mapping) and c.get("type") == "input_audio" for c in m["content"])
    ]
    if len(audio_indices) <= max_audio_turns:
        return
    for i in audio_indices[:-max_audio_turns]:
        msg = history[i]
        tx = audio_transcripts.pop(id(msg), "").strip()
        msg["content"] = tx if tx else "[earlier spoken message]"


async def _await_pending_audio_transcripts(
    history: list[dict[str, Any]],
    pending_tasks: dict[int, asyncio.Task[None]],
    max_audio_turns: int = MAX_AUDIO_TURNS_IN_HISTORY,
    timeout_s: float = AUDIO_TRANSCRIPT_WAIT_TIMEOUT_S,
) -> None:
    """Await in-flight transcription tasks for audio turns about to be compacted."""
    if timeout_s <= 0 or not pending_tasks:
        return
    audio_indices = [
        i
        for i, m in enumerate(history)
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(isinstance(c, Mapping) and c.get("type") == "input_audio" for c in m["content"])
    ]
    if len(audio_indices) <= max_audio_turns:
        return
    wait_tasks = []
    for i in audio_indices[:-max_audio_turns]:
        task = pending_tasks.get(id(history[i]))
        if task is not None and not task.done():
            wait_tasks.append(task)
    if wait_tasks:
        try:
            await asyncio.wait_for(asyncio.gather(*wait_tasks, return_exceptions=True), timeout=timeout_s)
        except asyncio.TimeoutError:
            pass


def _safe_history_slice(history: list[dict[str, Any]], limit: int = MAX_HISTORY_MESSAGES) -> list[dict[str, Any]]:
    """Slice recent history without starting on an orphaned tool result message."""
    if len(history) <= limit:
        return list(history)
    start = len(history) - limit
    while start < len(history) and history[start].get("role") == "tool":
        start += 1
    return history[start:]


def _drop_oldest_turn(history: list[dict[str, Any]]) -> bool:
    """Drop the oldest conversational turn (respecting tool_call/tool pairs) on context overflow."""
    if len(history) <= 1:
        return False
    # Find the next user message after index 0 so we drop an entire clean turn.
    for idx in range(1, len(history)):
        if history[idx].get("role") == "user":
            del history[:idx]
            return True
    return False


class _ThinkerHttpError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Thinker HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


def _clean_for_tts(text: str) -> str:
    t = re.sub(r"^\s*\[(?:voice_cue|audio_cue|tone)[^\]]*\]\s*", "", text, flags=re.IGNORECASE)
    t = re.sub(r"<tool_call>.*", " ", t, flags=re.DOTALL)
    t = re.sub(r"</?(?:tool_call|function|parameter)[^>]*>", " ", t)
    t = re.sub(r"```.*?```", " ", t, flags=re.DOTALL)
    t = t.replace("\u2014", ", ").replace("\u2013", ", ")
    t = re.sub(r"[*_`#>]+", "", t)
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,+", ", ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class StreamingResampler:
    """Stateful phase-continuous linear resampler (in_rate s16le -> out_rate s16le)."""

    def __init__(self, in_rate: int, out_rate: int) -> None:
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self._step = self.in_rate / self.out_rate if self.out_rate > 0 else 1.0
        self._prev: float | None = None
        self._pos: float = 1.0

    def reset(self) -> None:
        self._prev = None
        self._pos = 1.0

    def process(self, pcm_s16: bytes) -> bytes:
        if self.in_rate == self.out_rate:
            return pcm_s16
        n = len(pcm_s16) // 2
        if n == 0:
            return b""
        x = np.frombuffer(pcm_s16[: n * 2], dtype=np.int16).astype(np.float32)
        if self._prev is None:
            self._prev = float(x[0])
            self._pos = 1.0
        if self._pos > n:
            self._pos -= n
            self._prev = float(x[-1])
            return b""
        ext = np.empty(n + 1, dtype=np.float32)
        ext[0] = self._prev
        ext[1:] = x
        count = int((n - self._pos) / self._step) + 1
        if count <= 0:
            self._pos -= n
            self._prev = float(x[-1])
            return b""
        ts = self._pos + np.arange(count, dtype=np.float64) * self._step
        ts = ts[ts <= n + 1e-12]
        if ts.size == 0:
            self._pos -= n
            self._prev = float(x[-1])
            return b""
        idx = np.floor(ts).astype(np.int64)
        frac = (ts - idx).astype(np.float32)
        idx0 = np.minimum(idx, n)
        idx1 = np.minimum(idx + 1, n)
        out = ext[idx0] * (1.0 - frac) + ext[idx1] * frac
        self._pos = float(ts[-1] + self._step) - n
        self._prev = float(x[-1])
        return np.clip(np.rint(out), -32768.0, 32767.0).astype(np.int16).tobytes()


class EnergyVAD:
    """Lightweight adaptive-floor energy VAD on 16 kHz PCM16 frames (20 ms steps)."""

    FRAME_MS = 20
    FRAME_SAMPLES = INPUT_SAMPLE_RATE_HZ * FRAME_MS // 1000  # 320 samples
    FRAME_BYTES = FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE  # 640 bytes

    def __init__(
        self,
        *,
        threshold_rms: float = 480.0,
        silence_duration_ms: int = 680,
        prefix_padding_ms: int = 300,
        min_speech_ms: int = 240,
        barge_in_ms: int = 240,
    ) -> None:
        self.threshold_rms = threshold_rms
        self.silence_frames = max(1, silence_duration_ms // self.FRAME_MS)
        self.prefix_frames = max(1, prefix_padding_ms // self.FRAME_MS)
        self.min_speech_frames = max(1, min_speech_ms // self.FRAME_MS)
        self.barge_in_frames = max(1, barge_in_ms // self.FRAME_MS)
        self._remainder = bytearray()
        self._ring: collections.deque[bytes] = collections.deque(maxlen=self.prefix_frames)
        self._utterance = bytearray()
        self._noise_floor = 180.0
        self._in_speech = False
        self._speech_frames = 0
        self._silence_count = 0
        self._barge_in_count = 0

    def reset(self) -> None:
        self._remainder.clear()
        self._ring.clear()
        self._utterance.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._silence_count = 0
        self._barge_in_count = 0

    def push(self, pcm16: bytes, *, assistant_speaking: bool) -> list[tuple[str, bytes]]:
        """Feed raw 16 kHz PCM16 bytes. Returns list of ('speech_started'|'barge_in'|'utterance', data)."""
        events: list[tuple[str, bytes]] = []
        self._remainder.extend(pcm16)
        while len(self._remainder) >= self.FRAME_BYTES:
            frame = bytes(self._remainder[: self.FRAME_BYTES])
            del self._remainder[: self.FRAME_BYTES]
            samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(samples * samples)))

            dyn_thresh = max(self.threshold_rms, self._noise_floor * 2.6)
            if assistant_speaking:
                dyn_thresh = max(dyn_thresh * 1.45, 750.0)

            is_voiced = rms >= dyn_thresh
            if not is_voiced and not self._in_speech:
                self._noise_floor = 0.96 * self._noise_floor + 0.04 * min(rms, 600.0)

            if is_voiced:
                if assistant_speaking:
                    self._barge_in_count += 1
                    if self._barge_in_count == self.barge_in_frames:
                        events.append(("barge_in", b""))
                else:
                    self._barge_in_count = 0

                if not self._in_speech:
                    self._in_speech = True
                    self._speech_frames = 1
                    self._silence_count = 0
                    self._utterance.clear()
                    for prev in self._ring:
                        self._utterance.extend(prev)
                    self._utterance.extend(frame)
                    events.append(("speech_started", b""))
                else:
                    self._speech_frames += 1
                    self._silence_count = 0
                    if len(self._utterance) < MAX_TURN_AUDIO_BYTES:
                        self._utterance.extend(frame)
            else:
                self._barge_in_count = 0
                if self._in_speech:
                    self._silence_count += 1
                    if len(self._utterance) < MAX_TURN_AUDIO_BYTES:
                        self._utterance.extend(frame)
                    if self._silence_count >= self.silence_frames:
                        if self._speech_frames >= self.min_speech_frames:
                            events.append(("utterance", bytes(self._utterance)))
                        self._utterance.clear()
                        self._in_speech = False
                        self._speech_frames = 0
                        self._silence_count = 0
                else:
                    self._ring.append(frame)
        return events


class ClauseChunker:
    """Coalesces streamed LLM tokens into fluent clauses tuned for ZONOS3-Small prosody."""

    _SENT_END = re.compile(r"(?<=[.!?])\s+")
    _CLAUSE_END = re.compile(r"(?<=[,;:])\s+")

    def __init__(self) -> None:
        self._buf = ""
        self._emitted_any = False

    def push(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            sent_min = TTS_FIRST_SENT_MIN if not self._emitted_any else 120
            clause_min = TTS_FIRST_CLAUSE_MIN if not self._emitted_any else 180
            word_min = TTS_FIRST_WORD_MIN if not self._emitted_any else 180
            hard_max = 220

            best_sent = None
            for m in self._SENT_END.finditer(self._buf):
                if len(self._buf[: m.start()].strip()) >= sent_min:
                    best_sent = m
                    break
            if best_sent is not None:
                chunk = self._buf[: best_sent.start()].strip()
                self._buf = self._buf[best_sent.end() :]
                out.append(chunk)
                self._emitted_any = True
                continue

            if len(self._buf) >= clause_min:
                best_clause = None
                for cm in self._CLAUSE_END.finditer(self._buf):
                    if len(self._buf[: cm.start()].strip()) >= clause_min:
                        best_clause = cm
                        break
                if best_clause is not None:
                    chunk = self._buf[: best_clause.start()].strip()
                    self._buf = self._buf[best_clause.end() :]
                    out.append(chunk)
                    self._emitted_any = True
                    continue

            if len(self._buf) >= word_min and self._buf.endswith(" "):
                chunk = self._buf.strip()
                self._buf = ""
                out.append(chunk)
                self._emitted_any = True
                continue

            if len(self._buf) >= hard_max:
                sp = max(self._buf.rfind(", ", 100, hard_max), self._buf.rfind("; ", 100, hard_max))
                if sp > 0:
                    sp += 1
                else:
                    sp = self._buf.rfind(" ", 100, hard_max)
                if sp > 0:
                    chunk = self._buf[:sp].strip()
                    self._buf = self._buf[sp + 1 :]
                    out.append(chunk)
                    self._emitted_any = True
                    continue
            break
        return out

    def flush(self) -> str | None:
        rem = self._buf.strip()
        self._buf = ""
        return rem or None


@dataclass
class SessionConfig:
    model: str = THINKER_MODEL
    voice: str = DEFAULT_VOICE
    instructions: str = DEFAULT_SYSTEM_INSTRUCTIONS
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: Any = "auto"
    server_tools_enabled: bool = True
    ptt_mode: bool = False
    output_sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE_HZ
    language: str = TTS_LANGUAGE

    def effective_instructions(self, extra_server_instructions: str) -> str:
        base = self.instructions.strip()
        if not self.server_tools_enabled or not extra_server_instructions:
            return base
        return f"{base}\n\n{extra_server_instructions}".strip() if base else extra_server_instructions

    def payload(self, session_id: str, voices: list[str], server_tools: list[str] | None = None) -> dict[str, Any]:
        return {
            "id": session_id,
            "model": self.model,
            "voice": self.voice,
            "voices": voices,
            "server_tools": list(server_tools or []) if self.server_tools_enabled else [],
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE_HZ}},
                "output": {"format": {"type": "audio/pcm", "rate": self.output_sample_rate}},
            },
        }




class FishAtdVAD:
    """Semantic 320ms turn detector backed by local Fish ATD (:8022), with EnergyVAD fallback."""

    CHUNK_SAMPLES_16K = 5120  # 320ms @ 16kHz
    PREROLL_EXTRA_16K = 240   # 15ms lookahead on chunk 0 (chunk_available_at_samples)
    PRE_SPEECH_BYTES_16K = INPUT_SAMPLE_RATE_HZ * PCM16_BYTES_PER_SAMPLE  # 1.0s pre-speech preroll @ 16kHz PCM16

    def __init__(self, http: httpx.AsyncClient, atd_url: str, session_id: str, fallback: EnergyVAD) -> None:
        self.http = http
        self.atd_url = atd_url.rstrip("/")
        self.session_id = session_id
        self.fallback = fallback
        self._buf_16k = np.zeros(0, dtype=np.int16)
        self._preroll_24k = bytearray()
        self._utterance_24k = bytearray()
        self._in_speech = False
        self._chunk_idx = 0
        self._need_reset = True
        self._atd_failed = False

    def reset(self) -> None:
        self._buf_16k = np.zeros(0, dtype=np.int16)
        self._preroll_24k.clear()
        self._utterance_24k.clear()
        self._in_speech = False
        self._chunk_idx = 0
        self._need_reset = True
        self.fallback.reset()

    async def push_async(self, chunk_16k: bytes, *, assistant_speaking: bool = False) -> list[tuple[str, bytes]]:
        if not self.atd_url or self._atd_failed:
            return self.fallback.push(chunk_16k, assistant_speaking=assistant_speaking)

        if self._in_speech:
            if len(self._utterance_24k) + len(chunk_16k) <= MAX_TURN_AUDIO_BYTES:
                self._utterance_24k.extend(chunk_16k)
        else:
            self._preroll_24k.extend(chunk_16k)
            if len(self._preroll_24k) > self.PRE_SPEECH_BYTES_16K:
                del self._preroll_24k[: len(self._preroll_24k) - self.PRE_SPEECH_BYTES_16K]

        usable = (len(chunk_16k) // 2) * 2
        s16 = np.frombuffer(chunk_16k[:usable], dtype=np.int16) if usable else np.zeros(0, dtype=np.int16)
        if s16.size > 0:
            self._buf_16k = np.concatenate((self._buf_16k, s16))

        events: list[tuple[str, bytes]] = []
        while True:
            need = self.CHUNK_SAMPLES_16K + (self.PREROLL_EXTRA_16K if self._chunk_idx == 0 else 0)
            if self._buf_16k.size < need:
                break
            slice_16k = self._buf_16k[:need]
            self._buf_16k = self._buf_16k[need:]
            try:
                r = await self.http.post(
                    f"{self.atd_url}/v1/atd/step",
                    json={
                        "session_id": self.session_id,
                        "pcm16_b64": base64.b64encode(slice_16k.tobytes()).decode("ascii"),
                        "playing": assistant_speaking,
                        "reset": self._need_reset,
                    },
                    timeout=2.0,
                )
                r.raise_for_status()
                data = r.json()
                self._need_reset = False
                self._chunk_idx += 1
            except Exception as exc:
                logger.warning("Fish ATD step failed (%s); falling back to EnergyVAD for session %s", exc, self.session_id)
                self._atd_failed = True
                return self.fallback.push(chunk_16k, assistant_speaking=assistant_speaking)

            tok = data.get("decoded") or ""
            if tok == "<|user_backchannel|>" and assistant_speaking:
                # Ignore contentless backchannels ("uh-huh", "yeah") while assistant is speaking
                continue
            if tok == "<|user_turn_taken|>" or (tok == "<|user_backchannel|>" and not assistant_speaking):
                if not self._in_speech:
                    self._in_speech = True
                    self._utterance_24k = bytearray(self._preroll_24k)
                    self._preroll_24k.clear()
                    events.append(("barge_in" if assistant_speaking else "speech_started", b""))
            elif tok == "<|user_turn_end|>":
                if self._in_speech:
                    audio_out = bytes(self._utterance_24k)
                    self._utterance_24k.clear()
                    self._in_speech = False
                    if len(audio_out) >= INPUT_SAMPLE_RATE_HZ * PCM16_BYTES_PER_SAMPLE // 5:
                        events.append(("utterance", audio_out))
            elif tok == "<|user_turn_resumed|>":
                if not self._in_speech:
                    self._in_speech = True
                    self._utterance_24k = bytearray(self._preroll_24k)
                    self._preroll_24k.clear()
        return events


class VoiceGateway:
    def __init__(
        self,
        *,
        tools: ToolRegistry | None = None,
        http: httpx.AsyncClient | None = None,
        thinker_url: str | None = None,
        tts_url: str | None = None,
        asr_url: str | None = None,
    ) -> None:
        self.http = http or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self._owns_http = http is None
        self.thinker_url = (thinker_url or THINKER_URL).rstrip("/")
        self.tts_url = (tts_url or TTS_URL).rstrip("/")
        self.asr_url = (ASR_URL if asr_url is None else asr_url).strip().rstrip("/")
        self.tools = tools if tools is not None else ToolRegistry.from_toml_file(TOOLS_CONFIG_PATH)
        self.registered_voices: list[str] = [DEFAULT_VOICE]
        self.active_sessions: set[str] = set()

    async def _transcribe_via_asr(self, pcm16: bytes) -> dict[str, Any]:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(INPUT_SAMPLE_RATE_HZ)
            wf.writeframes(pcm16)
        r = await self.http.post(
            f"{self.asr_url}/v1/audio/transcriptions",
            content=buf.getvalue(),
            headers={"Content-Type": "audio/wav"},
            timeout=8.0,
        )
        r.raise_for_status()
        return dict(r.json() or {})

    async def warmup_thinker_prefix(self) -> None:
        try:
            extra = self.tools.extra_system_instructions()
            sys_prompt = DEFAULT_SYSTEM_INSTRUCTIONS if not extra else f"{DEFAULT_SYSTEM_INSTRUCTIONS}\n\n{extra}"
            payload: dict[str, Any] = {
                "model": THINKER_MODEL,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "hi"},
                ],
                "max_tokens": 1,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": THINKER_ENABLE_THINKING},
            }
            schemas = self.tools.server_tool_specs()
            if schemas:
                payload["tools"] = schemas
            t0 = time.monotonic()
            r = await self.http.post(f"{self.thinker_url}/v1/chat/completions", json=payload, timeout=15.0)
            logger.info("Thinker prefix warmup HTTP %s in %.0fms (tools=%d)", r.status_code, (time.monotonic() - t0) * 1000, len(schemas))
        except Exception as exc:
            logger.warning("Thinker prefix warmup deferred/failed: %s", exc)

    async def startup(self) -> None:
        await asyncio.gather(
            self.ensure_voices_registered(),
            self.tools.refresh(self.http),
        )
        await self.warmup_thinker_prefix()

    async def _transcribe_user_audio(self, wav_b64: str) -> str:
        if THINKER_ASR_MODE == "whisper":
            try:
                wav_bytes = base64.b64decode(wav_b64)
                r = await self.http.post(
                    f"{self.thinker_url}/v1/audio/transcriptions",
                    data={"model": THINKER_MODEL},
                    files={"file": ("turn.wav", wav_bytes, "audio/wav")},
                    timeout=8.0,
                )
                if r.status_code == 200:
                    txt = str((r.json() or {}).get("text") or "").strip()
                    if txt:
                        return txt
                else:
                    logger.debug("Whisper ASR HTTP %s; falling back to chat ASR", r.status_code)
            except Exception as exc:
                logger.debug("Whisper ASR failed (%s); falling back to chat ASR", exc)
        try:
            r = await self.http.post(
                f"{self.thinker_url}/v1/chat/completions",
                json={
                    "model": THINKER_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Transcribe the user audio verbatim. Output only the exact spoken words with no commentary or quotes.",
                        },
                        {
                            "role": "user",
                            "content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}],
                        },
                    ],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=8.0,
            )
            if r.status_code != 200:
                return ""
            data = r.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            txt = (choices[0].get("message") or {}).get("content") or ""
            return str(txt).strip()
        except Exception as exc:
            logger.debug("Async audio transcription skipped: %s", exc)
            return ""

    async def shutdown(self) -> None:
        if self._owns_http:
            await self.http.aclose()

    async def ensure_voices_registered(self) -> None:
        try:
            resp = await self.http.get(f"{self.tts_url}/v1/audio/voices", timeout=5.0)
            existing: set[str] = set()
            if resp.status_code == 200:
                data = resp.json()
                items = data.get("voices") or data.get("data") or []
                for v in items:
                    if isinstance(v, Mapping):
                        name = v.get("name") or v.get("id")
                        if isinstance(name, str) and name:
                            existing.add(name.lower())
                    elif isinstance(v, str):
                        existing.add(v.lower())
            if VOICES_DIR.is_dir():
                for wav_path in sorted(VOICES_DIR.glob("*.wav")):
                    vname = wav_path.stem.lower()
                    if vname not in existing:
                        logger.info("Registering voice %r from %s on %s", vname, wav_path, self.tts_url)
                        with wav_path.open("rb") as f:
                            r = await self.http.post(
                                f"{self.tts_url}/v1/audio/voices",
                                data={"name": vname},
                                files={"audio": (wav_path.name, f.read(), "audio/wav")},
                                timeout=30.0,
                            )
                        if r.status_code < 300:
                            existing.add(vname)
                            logger.info("Registered voice %r successfully", vname)
                        else:
                            logger.warning("Voice registration failed for %r: %s %s", vname, r.status_code, r.text[:200])
            if existing:
                ordered = [DEFAULT_VOICE] if DEFAULT_VOICE in existing else []
                ordered += [n for n in sorted(existing) if n not in ordered]
                self.registered_voices = ordered
        except Exception as exc:
            logger.warning("ensure_voices_registered deferred/failed: %s", exc)

    def resolve_voice(self, requested: str | None) -> str:
        if requested:
            v = requested.strip().lower()
            if v in self.registered_voices:
                return v
        return self.registered_voices[0] if self.registered_voices else DEFAULT_VOICE

    async def _send_json(self, ws: WebSocket, payload: dict[str, Any]) -> None:
        await ws.send_text(json.dumps(payload, ensure_ascii=False))

    async def _send_error(
        self,
        ws: WebSocket,
        message: str,
        *,
        code: str = "invalid_request_error",
        err_type: str = "invalid_request_error",
    ) -> None:
        try:
            await self._send_json(
                ws,
                {"type": "error", "event_id": _evt_id(), "error": {"type": err_type, "code": code, "message": message}},
            )
        except Exception:
            pass

    async def handle_realtime(self, ws: WebSocket) -> None:
        await ws.accept()
        session_id = f"sess_{uuid.uuid4().hex[:20]}"
        cfg = SessionConfig(voice=self.resolve_voice(DEFAULT_VOICE))
        await self._send_json(
            ws,
            {
                "type": "session.created",
                "event_id": _evt_id(),
                "session": cfg.payload(session_id, self.registered_voices, self.tools.tool_names()),
            },
        )

        if len(self.active_sessions) >= MAX_SESSIONS:
            await self._send_error(
                ws,
                "server full: max concurrent voice sessions reached",
                code="server_full",
                err_type="rate_limit_error",
            )
            await ws.close(code=1013)
            return

        self.active_sessions.add(session_id)
        history: list[dict[str, Any]] = []
        audio_transcripts: dict[int, str] = {}
        transcript_tasks: set[asyncio.Task[None]] = set()
        transcript_tasks_by_msg: dict[int, asyncio.Task[None]] = {}
        pcm_buffer = bytearray()

        def schedule_audio_transcription(user_msg: dict[str, Any], wav_b64: str) -> None:
            msg_key = id(user_msg)
            async def _run_tx() -> None:
                try:
                    txt = await self._transcribe_user_audio(wav_b64)
                    if txt:
                        audio_transcripts[msg_key] = txt
                finally:
                    transcript_tasks_by_msg.pop(msg_key, None)
            task = asyncio.create_task(_run_tx(), name=f"tx-{session_id}")
            transcript_tasks.add(task)
            transcript_tasks_by_msg[msg_key] = task
            task.add_done_callback(transcript_tasks.discard)
        vad = FishAtdVAD(self.http, ATD_URL, session_id, EnergyVAD())
        active_task: asyncio.Task[None] | None = None
        active_response_id: str | None = None
        last_tool_call_id: str | None = None
        ws_send_lock = asyncio.Lock()

        async def safe_send(payload: dict[str, Any]) -> None:
            async with ws_send_lock:
                await self._send_json(ws, payload)

        async def cancel_active_response(*, emit_cancelled: bool = True, insert_interrupted: bool = False) -> None:
            nonlocal active_task, active_response_id
            t = active_task
            rid = active_response_id
            active_task = None
            active_response_id = None
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
            if insert_interrupted and history and history[-1].get("role") == "user":
                history.append({"role": "assistant", "content": "[interrupted]"})
            if emit_cancelled and rid is not None:
                try:
                    await safe_send(
                        {
                            "type": "response.done",
                            "event_id": _evt_id(),
                            "response": {"id": rid, "status": "cancelled"},
                        }
                    )
                except Exception:
                    pass

        async def run_response(*, allow_tools: bool = True, tone_hint: str = "") -> None:
            nonlocal active_response_id, last_tool_call_id
            resp_id = f"resp_{uuid.uuid4().hex[:16]}"
            item_id = f"item_{uuid.uuid4().hex[:16]}"
            active_response_id = resp_id
            t0 = time.perf_counter()

            await safe_send(
                {
                    "type": "response.created",
                    "event_id": _evt_id(),
                    "response": {"id": resp_id, "status": "in_progress"},
                }
            )

            tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
            resampler = StreamingResampler(TTS_SAMPLE_RATE_HZ, cfg.output_sample_rate)
            emitted_audio_bytes = 0
            first_audio_ms: float | None = None
            prebuffer_ms = max(0, int(os.environ.get("FLARE_VOICE_PREBUFFER_MS", "240")))
            prebuffer_bytes = int(cfg.output_sample_rate * 2 * prebuffer_ms / 1000)

            async def tts_worker() -> None:
                nonlocal emitted_audio_bytes, first_audio_ms
                carry = bytearray()
                prebuf = bytearray()
                prebuf_flushed = (prebuffer_bytes == 0)

                max_ahead_s = float(os.environ.get("FLARE_VOICE_MAX_AHEAD_S", "12.0"))
                playback_start_t: float | None = None

                async def _send_pcm(out_pcm: bytes) -> None:
                    nonlocal emitted_audio_bytes, first_audio_ms, playback_start_t
                    if not out_pcm:
                        return
                    now = time.perf_counter()
                    if first_audio_ms is None:
                        first_audio_ms = (now - t0) * 1000.0
                        playback_start_t = now
                    elif max_ahead_s > 0 and playback_start_t is not None:
                        emitted_s = emitted_audio_bytes / (cfg.output_sample_rate * 2)
                        elapsed_s = now - playback_start_t
                        excess_s = emitted_s - elapsed_s - max_ahead_s
                        if excess_s > 0.05:
                            await asyncio.sleep(min(excess_s, 1.0))
                    emitted_audio_bytes += len(out_pcm)
                    await safe_send(
                        {
                            "type": "response.output_audio.delta",
                            "event_id": _evt_id(),
                            "response_id": resp_id,
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": base64.b64encode(out_pcm).decode("ascii"),
                        }
                    )

                async def _emit_raw24(raw24: bytes) -> None:
                    nonlocal prebuf_flushed
                    out_pcm = resampler.process(raw24) if cfg.output_sample_rate != TTS_SAMPLE_RATE_HZ else raw24
                    if not out_pcm:
                        return
                    if not prebuf_flushed:
                        prebuf.extend(out_pcm)
                        if len(prebuf) >= prebuffer_bytes:
                            burst = bytes(prebuf)
                            prebuf.clear()
                            prebuf_flushed = True
                            await _send_pcm(burst)
                    else:
                        await _send_pcm(out_pcm)

                # 2-way clause prefetch pipeline bounded to flare-voice-tts concurrency=2:
                # synthesizes clause N+1 concurrently while streaming clause N to eliminate
                # inter-clause TTFA gaps without over-queuing the GPU TTS server.
                tts_sem = asyncio.Semaphore(TTS_CONCURRENCY)
                inflight: asyncio.Queue[tuple[asyncio.Queue[bytes | None], asyncio.Task[None]] | None] = asyncio.Queue(maxsize=TTS_CONCURRENCY)
                active_fetchers: set[asyncio.Task[None]] = set()
                clause_count_box[0] = 0

                async def _fetch_clause(spoken: str, out_q: asyncio.Queue[bytes | None]) -> None:
                    # Proportional codec token ceiling + non-zero seed avoids deterministic
                    # seed=0 EOS misses across 12.5-15 Hz streaming TTS models.
                    max_tts_tokens = max(64, min(700, int(len(spoken) * 2.2) + 64))
                    tts_body: dict[str, Any] = {
                        "model": TTS_MODEL,
                        "input": spoken,
                        "voice": cfg.voice,
                        "language": _normalize_tts_language(cfg.language),
                        "response_format": "pcm",
                        "stream": True,
                        "max_tokens": max_tts_tokens,
                        "seed": random.randint(1, 2_147_483_647),
                    }
                    if TTS_INSTRUCTIONS:
                        tts_body["instructions"] = TTS_INSTRUCTIONS
                    # Trailing-silence cutoff (disabled when FLARE_TTS_SILENCE_CUTOFF_FRAMES=0).
                    # Default 30 frames (2.0s @ 44.1 kHz, RMS < 10) preserves natural em-dash pauses.
                    frame_bytes = 5880 if TTS_SAMPLE_RATE_HZ == 44100 else 3840
                    voiced_rms_thresh = 250.0
                    silent_rms_thresh = 10.0
                    max_trailing_silent_frames = TTS_SILENCE_CUTOFF_FRAMES
                    keep_tail_frames = 4
                    try:
                        async with tts_sem:
                            async with self.http.stream("POST", f"{self.tts_url}/v1/audio/speech", json=tts_body) as r:
                                if r.status_code >= 400:
                                    err_txt = (await r.aread()).decode("utf-8", errors="replace")[:300]
                                    logger.warning("TTS HTTP %s for clause %r: %s", r.status_code, spoken[:60], err_txt)
                                    return
                                buf = bytearray()
                                pending_silent: list[bytes] = []
                                voiced_seen = False
                                truncated_silence = False
                                async for chunk in r.aiter_bytes(chunk_size=frame_bytes):
                                    if not chunk:
                                        continue
                                    buf.extend(chunk)
                                    while len(buf) >= frame_bytes:
                                        frame = bytes(buf[:frame_bytes])
                                        del buf[:frame_bytes]
                                        pcm = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
                                        rms = float(np.sqrt(np.mean(pcm * pcm)))
                                        if not voiced_seen:
                                            if rms >= voiced_rms_thresh:
                                                voiced_seen = True
                                            await out_q.put(frame)
                                        elif max_trailing_silent_frames > 0 and rms < silent_rms_thresh:
                                            pending_silent.append(frame)
                                            if len(pending_silent) >= max_trailing_silent_frames:
                                                for tail_f in pending_silent[:keep_tail_frames]:
                                                    await out_q.put(tail_f)
                                                pending_silent.clear()
                                                truncated_silence = True
                                                logger.info(
                                                    "TTS trailing-silence cutoff triggered for clause %r",
                                                    spoken[:60],
                                                )
                                                break
                                        else:
                                            if pending_silent:
                                                for sil_f in pending_silent:
                                                    await out_q.put(sil_f)
                                                pending_silent.clear()
                                            await out_q.put(frame)
                                    if truncated_silence:
                                        break
                                if not truncated_silence:
                                    for sil_f in pending_silent:
                                        await out_q.put(sil_f)
                                    if buf:
                                        await out_q.put(bytes(buf))
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning("TTS stream error: %s", exc)
                    finally:
                        await out_q.put(None)

                async def _dispatcher() -> None:
                    try:
                        while True:
                            clause = await tts_queue.get()
                            if clause is None:
                                break
                            spoken = _clean_for_tts(clause)
                            if not spoken:
                                continue
                            clause_count_box[0] += 1
                            out_q: asyncio.Queue[bytes | None] = asyncio.Queue()
                            ftask = asyncio.create_task(_fetch_clause(spoken, out_q), name=f"tts-fetch-{resp_id}")
                            active_fetchers.add(ftask)
                            ftask.add_done_callback(active_fetchers.discard)
                            await inflight.put((out_q, ftask))
                    finally:
                        await inflight.put(None)

                disp_task = asyncio.create_task(_dispatcher(), name=f"tts-disp-{resp_id}")
                try:
                    while True:
                        item = await inflight.get()
                        if item is None:
                            break
                        out_q, ftask = item
                        while True:
                            chunk = await out_q.get()
                            if chunk is None:
                                break
                            carry.extend(chunk)
                            usable = (len(carry) // 2) * 2
                            if usable == 0:
                                continue
                            raw24 = bytes(carry[:usable])
                            del carry[:usable]
                            await _emit_raw24(raw24)
                        await ftask
                    if prebuf:
                        burst = bytes(prebuf)
                        prebuf.clear()
                        prebuf_flushed = True
                        await _send_pcm(burst)
                finally:
                    if not disp_task.done():
                        disp_task.cancel()
                    for ft in list(active_fetchers):
                        if not ft.done():
                            ft.cancel()
                    await asyncio.gather(disp_task, *list(active_fetchers), return_exceptions=True)

            worker = asyncio.create_task(tts_worker(), name=f"tts-{resp_id}")
            chunker = ClauseChunker()
            full_text_parts: list[str] = []
            total_server_tools = 0
            total_client_tools = 0
            cue_emitted = False
            web_search_ran = False
            last_finish_reason = ""
            clause_count_box = [0]
            committed_history_len = len(history)

            async def emit_spoken_piece(piece: str, *, hop_parts: list[str] | None = None) -> None:
                if not piece:
                    return
                full_text_parts.append(piece)
                if hop_parts is not None:
                    hop_parts.append(piece)
                await safe_send(
                    {
                        "type": "response.output_audio_transcript.delta",
                        "event_id": _evt_id(),
                        "response_id": resp_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": piece,
                    }
                )
                for clause in chunker.push(piece):
                    await tts_queue.put(clause)

            try:
                server_specs = self.tools.server_tool_specs() if cfg.server_tools_enabled else []
                merged_tools, server_owned_names = merge_tool_specs(cfg.tools, server_specs)
                sys_prompt = cfg.effective_instructions(self.tools.extra_system_instructions())
                if tone_hint:
                    sys_prompt = f"{sys_prompt}\n\n{tone_hint}".strip() if sys_prompt else tone_hint
                is_default_voice_prompt = (cfg.instructions.strip() == DEFAULT_SYSTEM_INSTRUCTIONS.strip())
                turn_max_tokens = VOICE_DEFAULT_MAX_TOKENS if is_default_voice_prompt else THINKER_MAX_TOKENS

                for hop in range(MAX_TOOL_HOPS):
                    hop_allow_tools = allow_tools and (hop < MAX_TOOL_HOPS - 1) and cfg.tool_choice != "none" and not web_search_ran
                    msgs: list[dict[str, Any]] = []
                    if sys_prompt:
                        msgs.append({"role": "system", "content": sys_prompt})
                    msgs.extend(history[-MAX_HISTORY_MESSAGES:])

                    req_body: dict[str, Any] = {
                        "model": cfg.model,
                        "messages": msgs,
                        "stream": True,
                        "max_tokens": turn_max_tokens,
                        "temperature": THINKER_TEMPERATURE,
                        "chat_template_kwargs": {"enable_thinking": THINKER_ENABLE_THINKING},
                    }
                    if hop_allow_tools and merged_tools:
                        req_body["tools"] = merged_tools
                        req_body["tool_choice"] = cfg.tool_choice

                    hop_text_parts: list[str] = []
                    tool_calls_acc: dict[int, dict[str, str]] = {}
                    in_inline_tool_call = False
                    inline_tool_buf: list[str] = []
                    pending_tag_buf = ""

                    async def _stream_thinker_hop(body: dict[str, Any]) -> None:
                        nonlocal in_inline_tool_call, pending_tag_buf, last_finish_reason
                        async with self.http.stream("POST", f"{self.thinker_url}/v1/chat/completions", json=body) as r:
                            if r.status_code >= 400:
                                err_txt = (await r.aread()).decode("utf-8", errors="replace")[:400]
                                raise _ThinkerHttpError(r.status_code, err_txt)
                            async for line in r.aiter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                payload_str = line[5:].strip()
                                if payload_str == "[DONE]":
                                    break
                                try:
                                    obj = json.loads(payload_str)
                                except json.JSONDecodeError:
                                    continue
                                choices = obj.get("choices") or []
                                if not choices:
                                    continue
                                fr = choices[0].get("finish_reason")
                                if fr:
                                    last_finish_reason = str(fr)
                                delta = choices[0].get("delta") or {}
                                text_piece = delta.get("content")
                                if isinstance(text_piece, str) and text_piece:
                                    if in_inline_tool_call:
                                        inline_tool_buf.append(text_piece)
                                    else:
                                        combined = pending_tag_buf + text_piece
                                        pending_tag_buf = ""
                                        tag_idx = combined.find("<tool_call>")
                                        if tag_idx >= 0:
                                            await emit_spoken_piece(combined[:tag_idx], hop_parts=hop_text_parts)
                                            in_inline_tool_call = True
                                            inline_tool_buf.append(combined[tag_idx:])
                                        else:
                                            hold = 0
                                            marker = "<tool_call>"
                                            for k in range(min(len(marker) - 1, len(combined)), 0, -1):
                                                if combined.endswith(marker[:k]):
                                                    hold = k
                                                    break
                                            if hold:
                                                await emit_spoken_piece(combined[:-hold], hop_parts=hop_text_parts)
                                                pending_tag_buf = combined[-hold:]
                                            else:
                                                await emit_spoken_piece(combined, hop_parts=hop_text_parts)

                                tcs = delta.get("tool_calls")
                                if isinstance(tcs, list):
                                    for tc in tcs:
                                        idx = int(tc.get("index", 0))
                                        entry = tool_calls_acc.setdefault(
                                            idx,
                                            {
                                                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                                                "name": "",
                                                "arguments": "",
                                            },
                                        )
                                        if tc.get("id"):
                                            entry["id"] = tc["id"]
                                        fn = tc.get("function") or {}
                                        if isinstance(fn.get("name"), str):
                                            entry["name"] += fn["name"]
                                        if isinstance(fn.get("arguments"), str):
                                            entry["arguments"] += fn["arguments"]

                    await _await_pending_audio_transcripts(
                        history,
                        transcript_tasks_by_msg,
                        max_audio_turns=MAX_AUDIO_TURNS_IN_HISTORY,
                    )
                    _compact_old_audio_history(history, audio_transcripts, max_audio_turns=MAX_AUDIO_TURNS_IN_HISTORY)
                    for attempt in range(3):
                        msgs = []
                        if sys_prompt:
                            msgs.append({"role": "system", "content": sys_prompt})
                        msgs.extend(_safe_history_slice(history, MAX_HISTORY_MESSAGES))
                        if not hop_allow_tools and total_server_tools > 0:
                            msgs.append({
                                "role": "system",
                                "content": "Answer the user directly right now using the tool results above in 1 to 2 warm, concise spoken sentences. Do NOT call any tools, emit <tool_call> tags, or say you are searching again.",
                            })
                        req_body["messages"] = msgs
                        try:
                            await _stream_thinker_hop(req_body)
                            break
                        except _ThinkerHttpError as exc:
                            if exc.status_code == 400 and "context_length_exceeded" in exc.detail and attempt < 2:
                                if _drop_oldest_turn(history):
                                    committed_history_len = min(committed_history_len, len(history))
                                    logger.warning(
                                        "Context limit hit on Thinker; pruned oldest history turn and retrying (remaining=%d)",
                                        len(history),
                                    )
                                    continue
                            raise RuntimeError(f"Thinker HTTP {exc.status_code}: {exc.detail}") from exc

                    if pending_tag_buf and not in_inline_tool_call:
                        await emit_spoken_piece(pending_tag_buf, hop_parts=hop_text_parts)
                    if inline_tool_buf and not tool_calls_acc and hop_allow_tools:
                        for idx, parsed_tc in enumerate(_parse_inline_tool_calls("".join(inline_tool_buf))):
                            tool_calls_acc[idx] = parsed_tc

                    hop_text = "".join(hop_text_parts).strip()

                    if not tool_calls_acc:
                        if hop_text:
                            history.append({"role": "assistant", "content": hop_text})
                            committed_history_len = len(history)
                        break

                    ordered_tcs = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
                    server_tcs = [tc for tc in ordered_tcs if tc["name"] in server_owned_names]
                    client_tcs = [tc for tc in ordered_tcs if tc["name"] not in server_owned_names]

                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": hop_text or None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"},
                            }
                            for tc in ordered_tcs
                        ],
                    }
                    history.append(assistant_msg)

                    if server_tcs:
                        total_server_tools += len(server_tcs)
                        # Speak any buffered preamble or the tool's spoken cue immediately before awaiting execution.
                        rem_pre = chunker.flush()
                        if rem_pre:
                            await tts_queue.put(rem_pre)
                        if not hop_text and not cue_emitted:
                            cue = next((self.tools.spoken_cue(tc["name"]) for tc in server_tcs if self.tools.spoken_cue(tc["name"])), "")
                            if cue:
                                cue_emitted = True
                                prefix = " " if full_text_parts and not full_text_parts[-1].endswith((" ", "\n")) else ""
                                await emit_spoken_piece(f"{prefix}{cue} ")
                                cue_rem = chunker.flush()
                                if cue_rem:
                                    await tts_queue.put(cue_rem)

                        for tc in server_tcs:
                            await safe_send(
                                {
                                    "type": "flare.tool_call.started",
                                    "event_id": _evt_id(),
                                    "response_id": resp_id,
                                    "call_id": tc["id"],
                                    "name": tc["name"],
                                    "arguments": tc["arguments"] or "{}",
                                }
                            )

                        exec_results = await asyncio.gather(
                            *(self.tools.execute(tc["name"], tc["arguments"]) for tc in server_tcs)
                        )
                        for tc, (ok, out_text, dur_ms) in zip(server_tcs, exec_results):
                            if tc["name"] == "web_search" and ok and out_text.strip():
                                web_search_ran = True
                            history.append({"role": "tool", "tool_call_id": tc["id"], "content": out_text})
                            await safe_send(
                                {
                                    "type": "flare.tool_call.completed",
                                    "event_id": _evt_id(),
                                    "response_id": resp_id,
                                    "call_id": tc["id"],
                                    "name": tc["name"],
                                    "ok": ok,
                                    "duration_ms": round(dur_ms, 1),
                                }
                            )

                    if client_tcs:
                        total_client_tools += len(client_tcs)
                        last_tool_call_id = client_tcs[-1]["id"]
                        committed_history_len = len(history)
                        for tc in client_tcs:
                            await safe_send(
                                {
                                    "type": "response.function_call_arguments.done",
                                    "event_id": _evt_id(),
                                    "response_id": resp_id,
                                    "item_id": item_id,
                                    "call_id": tc["id"],
                                    "name": tc["name"],
                                    "arguments": tc["arguments"] or "{}",
                                }
                            )
                        break

                    # Server-only tools completed cleanly; commit hop and loop back to Fish Thinker!
                    committed_history_len = len(history)
                    if full_text_parts and not full_text_parts[-1].endswith((" ", "\n")):
                        full_text_parts.append(" ")

                rem = chunker.flush()
                if rem:
                    await tts_queue.put(rem)
                await tts_queue.put(None)
                await worker

                full_text = "".join(full_text_parts).strip()

                await safe_send(
                    {
                        "type": "response.output_audio.done",
                        "event_id": _evt_id(),
                        "response_id": resp_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                    }
                )
                await safe_send(
                    {
                        "type": "response.output_audio_transcript.done",
                        "event_id": _evt_id(),
                        "response_id": resp_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "transcript": full_text,
                    }
                )
                await safe_send(
                    {
                        "type": "response.done",
                        "event_id": _evt_id(),
                        "response": {"id": resp_id, "status": "completed"},
                    }
                )
                logger.info(
                    "Turn done resp=%s clauses=%d audio_clips=%d history=%d ttfa=%.0fms total=%.0fms audio=%.2fs chars=%d server_tools=%d client_tools=%d finish=%s tail=%r",
                    resp_id,
                    clause_count_box[0],
                    _count_audio_clips(history),
                    len(history),
                    first_audio_ms or 0.0,
                    (time.perf_counter() - t0) * 1000.0,
                    emitted_audio_bytes / (cfg.output_sample_rate * 2),
                    len(full_text),
                    total_server_tools,
                    total_client_tools,
                    last_finish_reason or "unknown",
                    full_text[-80:],
                )
            except asyncio.CancelledError:
                del history[committed_history_len:]
                worker.cancel()
                try:
                    await worker
                except (asyncio.CancelledError, Exception):
                    pass
                raise
            except Exception as exc:
                del history[committed_history_len:]
                worker.cancel()
                try:
                    await worker
                except (asyncio.CancelledError, Exception):
                    pass
                logger.exception("Response pipeline error")
                await self._send_error(ws, str(exc), code="server_error", err_type="server_error")
                await safe_send(
                    {
                        "type": "response.done",
                        "event_id": _evt_id(),
                        "response": {"id": resp_id, "status": "failed"},
                    }
                )
            finally:
                if active_response_id == resp_id:
                    active_response_id = None

        def start_response(*, allow_tools: bool = True, tone_hint: str = "") -> None:
            nonlocal active_task
            active_task = asyncio.create_task(
                run_response(allow_tools=allow_tools, tone_hint=tone_hint),
                name=f"turn-{session_id}",
            )

        async def handle_committed_audio(audio_bytes: bytes, item_id: str) -> None:
            if self.asr_url:
                try:
                    asr_res = await self._transcribe_via_asr(audio_bytes)
                except Exception as exc:
                    logger.warning("ASR request failed (%s); falling back to error event", exc)
                    await self._send_error(ws, f"ASR error: {exc}", code="server_error", err_type="server_error")
                    return
                transcript = str(asr_res.get("text") or "").strip()
                tone_hint = str(asr_res.get("tone_hint") or "").strip()
                tone = str(asr_res.get("tone") or "neutral")
                logger.info(
                    "ASR ok item=%s tone=%s score=%.2f asr=%.0fms jev=%.0fms total=%.0fms chars=%d text=%r",
                    item_id,
                    tone,
                    float(asr_res.get("tone_score") or 0.0),
                    float(asr_res.get("asr_ms") or 0.0),
                    float(asr_res.get("jev_ms") or 0.0),
                    float(asr_res.get("total_ms") or 0.0),
                    len(transcript),
                    transcript[:80],
                )
                if not transcript:
                    logger.info("ASR returned empty/silence for item=%s; skipping turn", item_id)
                    return
                history.append({"role": "user", "content": transcript})
                await safe_send(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "event_id": _evt_id(),
                        "item_id": item_id,
                        "transcript": transcript,
                    }
                )
                start_response(allow_tools=True, tone_hint=tone_hint)
            else:
                wav_b64 = _pcm16_to_wav_b64(audio_bytes)
                user_msg = {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
                    ],
                }
                history.append(user_msg)
                schedule_audio_transcription(user_msg, wav_b64)
                start_response(allow_tools=True)

        try:
            while True:
                raw_frame = await ws.receive()
                if raw_frame["type"] == "websocket.disconnect":
                    break
                raw_text = raw_frame.get("text")
                if raw_text is None:
                    await self._send_error(ws, "Expected JSON text frame on /v1/realtime")
                    continue
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    await self._send_error(ws, f"Invalid JSON: {exc}")
                    continue
                if not isinstance(msg, Mapping):
                    await self._send_error(ws, "Client message must be a JSON object")
                    continue

                msg_type = msg.get("type")

                if msg_type == "capabilities.get":
                    await safe_send(
                        {
                            "type": "capabilities",
                            "event_id": _evt_id(),
                            "model": cfg.model,
                            "default_voice": self.resolve_voice(DEFAULT_VOICE),
                            "voices": self.registered_voices,
                            "server_tools": self.tools.tool_names() if cfg.server_tools_enabled else [],
                            "input_sample_rate": INPUT_SAMPLE_RATE_HZ,
                            "output_sample_rate": cfg.output_sample_rate,
                        }
                    )

                elif msg_type == "session.update":
                    sess = msg.get("session")
                    if not isinstance(sess, Mapping):
                        await self._send_error(ws, "session.update requires a session object")
                        continue
                    if isinstance(sess.get("voice"), str):
                        cfg.voice = self.resolve_voice(sess["voice"])
                    if isinstance(sess.get("instructions"), str) and sess["instructions"].strip():
                        cfg.instructions = sess["instructions"].strip()
                    if isinstance(sess.get("tools"), list):
                        cfg.tools = [dict(t) for t in sess["tools"] if isinstance(t, Mapping)]
                    if "tool_choice" in sess:
                        cfg.tool_choice = sess["tool_choice"]
                    if isinstance(sess.get("server_tools"), bool):
                        cfg.server_tools_enabled = sess["server_tools"]
                    elif isinstance(sess.get("tools"), list):
                        # When a client explicitly supplies its own tool list (e.g., Matrix room
                        # facilitation with `tools: [delegate]`), honor that toolset cleanly without
                        # injecting competing gateway server tools or server-tool instructions.
                        # Clients that omit `tools` (General Live Voice) or pass `server_tools: true`
                        # keep server tools enabled.
                        cfg.server_tools_enabled = len(cfg.tools) == 0 and cfg.tool_choice != "none"
                    if "turn_detection" in sess:
                        td = sess["turn_detection"]
                        cfg.ptt_mode = td is None or (isinstance(td, Mapping) and td.get("type") is None)
                    audio_obj = sess.get("audio")
                    if isinstance(audio_obj, Mapping):
                        out_fmt = (
                            audio_obj.get("output", {}).get("format")
                            if isinstance(audio_obj.get("output"), Mapping)
                            else None
                        )
                        if isinstance(out_fmt, Mapping) and out_fmt.get("rate") in (24000, 44100, 48000):
                            cfg.output_sample_rate = int(out_fmt["rate"])
                    logger.info(
                        "session.update id=%s voice=%s rate=%d server_tools=%s client_tools=%d tool_choice=%r ptt=%s",
                        session_id,
                        cfg.voice,
                        cfg.output_sample_rate,
                        cfg.server_tools_enabled,
                        len(cfg.tools),
                        cfg.tool_choice,
                        cfg.ptt_mode,
                    )
                    await safe_send(
                        {
                            "type": "session.updated",
                            "event_id": _evt_id(),
                            "session": cfg.payload(session_id, self.registered_voices, self.tools.tool_names()),
                        }
                    )

                elif msg_type == "input_audio_buffer.append":
                    audio_b64 = msg.get("audio")
                    if not isinstance(audio_b64, str) or not audio_b64:
                        await self._send_error(ws, "input_audio_buffer.append requires base64 audio")
                        continue
                    if len(audio_b64) > MAX_AUDIO_BASE64_CHARS:
                        await self._send_error(ws, "audio chunk exceeds max size")
                        continue
                    try:
                        decoded = base64.b64decode(audio_b64, validate=True)
                    except Exception:
                        await self._send_error(ws, "invalid base64 in input_audio_buffer.append")
                        continue
                    if len(decoded) > MAX_AUDIO_DECODED_BYTES:
                        await self._send_error(ws, "decoded audio chunk exceeds max size")
                        continue
                    even_len = (len(decoded) // PCM16_BYTES_PER_SAMPLE) * PCM16_BYTES_PER_SAMPLE
                    if even_len == 0:
                        continue
                    chunk = decoded[:even_len]
                    if cfg.ptt_mode:
                        if len(pcm_buffer) + len(chunk) <= MAX_TURN_AUDIO_BYTES:
                            pcm_buffer.extend(chunk)
                    else:
                        speaking = active_task is not None and not active_task.done()
                        for ev_name, ev_bytes in await vad.push_async(chunk, assistant_speaking=speaking):
                            if ev_name == "barge_in":
                                await cancel_active_response(emit_cancelled=True)
                                await safe_send({"type": "input_audio_buffer.speech_started", "event_id": _evt_id()})
                            elif ev_name == "speech_started" and not speaking:
                                await safe_send({"type": "input_audio_buffer.speech_started", "event_id": _evt_id()})
                            elif ev_name == "utterance":
                                await cancel_active_response(emit_cancelled=True, insert_interrupted=True)
                                await safe_send({"type": "input_audio_buffer.speech_stopped", "event_id": _evt_id()})
                                item_id = f"item_{uuid.uuid4().hex[:16]}"
                                await safe_send(
                                    {"type": "input_audio_buffer.committed", "event_id": _evt_id(), "item_id": item_id}
                                )
                                await handle_committed_audio(ev_bytes, item_id)

                elif msg_type == "input_audio_buffer.clear":
                    pcm_buffer.clear()
                    vad.reset()
                    await safe_send({"type": "input_audio_buffer.cleared", "event_id": _evt_id()})

                elif msg_type == "input_audio_buffer.commit":
                    audio_bytes = bytes(pcm_buffer)
                    pcm_buffer.clear()
                    item_id = f"item_{uuid.uuid4().hex[:16]}"
                    await safe_send({"type": "input_audio_buffer.committed", "event_id": _evt_id(), "item_id": item_id})
                    if len(audio_bytes) >= INPUT_SAMPLE_RATE_HZ * PCM16_BYTES_PER_SAMPLE // 5:
                        await cancel_active_response(emit_cancelled=True, insert_interrupted=True)
                        await handle_committed_audio(audio_bytes, item_id)

                elif msg_type == "conversation.item.create":
                    item = msg.get("item")
                    if not isinstance(item, Mapping):
                        await self._send_error(ws, "conversation.item.create requires an item object")
                        continue
                    item_id = str(item.get("id") or f"item_{uuid.uuid4().hex[:16]}")
                    item_type = item.get("type")
                    if item_type == "function_call_output":
                        raw_out = str(item.get("output") or "").strip()
                        call_id = str(item.get("call_id") or last_tool_call_id or f"call_{uuid.uuid4().hex[:16]}")
                        history.append({"role": "tool", "tool_call_id": call_id, "content": raw_out})
                        await safe_send(
                            {
                                "type": "conversation.item.created",
                                "event_id": _evt_id(),
                                "item": {**dict(item), "id": item_id},
                            }
                        )
                        await cancel_active_response(emit_cancelled=True)
                        start_response(allow_tools=True)
                    elif item_type == "message":
                        text = _extract_message_text(item)
                        if text:
                            history.append({"role": "user", "content": text})
                        await safe_send(
                            {
                                "type": "conversation.item.created",
                                "event_id": _evt_id(),
                                "item": {**dict(item), "id": item_id},
                            }
                        )
                    else:
                        await self._send_error(ws, f"Unsupported conversation item type: {item_type!r}")

                elif msg_type == "response.create":
                    resp_obj = msg.get("response")
                    allow_tools = True
                    if isinstance(resp_obj, Mapping) and resp_obj.get("tool_choice") == "none":
                        allow_tools = False
                    if active_task is None or active_task.done():
                        if history:
                            start_response(allow_tools=allow_tools)

                elif msg_type == "response.cancel":
                    await cancel_active_response(emit_cancelled=True)

                else:
                    await self._send_error(ws, f"Unsupported client event type: {msg_type!r}", code="unknown_event")
        except WebSocketDisconnect:
            pass
        finally:
            for tx_task in list(transcript_tasks):
                tx_task.cancel()
            await cancel_active_response(emit_cancelled=False)
            self.active_sessions.discard(session_id)


def _check_http_auth(request: Request, auth_token: str | None = None) -> None:
    expected = AUTH_TOKEN if auth_token is None else auth_token
    if not expected:
        return
    auth = request.headers.get("authorization", "")
    if auth != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def create_app(
    *,
    gateway: VoiceGateway | None = None,
    auth_token: str | None = None,
) -> FastAPI:
    gw = gateway or VoiceGateway()
    expected_token = AUTH_TOKEN if auth_token is None else auth_token

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await gw.startup()
        try:
            yield
        finally:
            await gw.shutdown()

    app = FastAPI(title="flare-voice-gateway", lifespan=_lifespan)
    app.state.gateway = gw

    @app.get("/healthz")
    @app.get("/health")
    async def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "flare-voice-gateway",
            "voices": gw.registered_voices,
            "server_tools": gw.tools.tool_names(),
            "active_sessions": len(gw.active_sessions),
        }

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        thinker_ok = False
        tts_ok = False
        asr_ok = True if not gw.asr_url else False
        try:
            r1 = await gw.http.get(f"{gw.thinker_url}/v1/models", timeout=2.0)
            thinker_ok = r1.status_code == 200
        except Exception:
            pass
        try:
            r2 = await gw.http.get(f"{gw.tts_url}/v1/models", timeout=2.0)
            tts_ok = r2.status_code == 200
        except Exception:
            pass
        if gw.asr_url:
            try:
                r3 = await gw.http.get(f"{gw.asr_url}/readyz", timeout=2.0)
                asr_ok = r3.status_code == 200
            except Exception:
                pass
        if tts_ok and not gw.registered_voices:
            await gw.ensure_voices_registered()
        ok = thinker_ok and tts_ok and asr_ok
        return JSONResponse(
            {
                "ok": ok,
                "thinker": thinker_ok,
                "tts": tts_ok,
                "asr": asr_ok if gw.asr_url else None,
                "voices": gw.registered_voices,
                "tools": gw.tools.summary(),
            },
            status_code=200 if ok else 503,
        )

    @app.get("/v1/tools")
    async def list_tools(request: Request) -> dict[str, Any]:
        _check_http_auth(request, expected_token)
        return gw.tools.summary()

    @app.post("/v1/tools/refresh")
    async def refresh_tools(request: Request) -> dict[str, Any]:
        _check_http_auth(request, expected_token)
        return await gw.tools.refresh(gw.http)

    @app.post("/v1/audio/speech")
    async def proxy_speech(request: Request) -> StreamingResponse:
        _check_http_auth(request, expected_token)
        body = await request.json()
        body.setdefault("model", TTS_MODEL)
        body["voice"] = gw.resolve_voice(body.get("voice"))
        body["language"] = _normalize_tts_language(body.get("language"))
        inst_raw = str(body.get("instructions") or "").strip()
        if not inst_raw and TTS_INSTRUCTIONS:
            inst_raw = TTS_INSTRUCTIONS
        if inst_raw:
            body["instructions"] = inst_raw

        req = gw.http.build_request("POST", f"{gw.tts_url}/v1/audio/speech", json=body)
        r = await gw.http.send(req, stream=True)
        if r.status_code >= 400:
            err_body = (await r.aread()).decode("utf-8", errors="replace")
            await r.aclose()
            raise HTTPException(status_code=r.status_code, detail=err_body)

        async def _gen():
            try:
                async for chunk in r.aiter_bytes():
                    yield chunk
            finally:
                await r.aclose()

        fmt = str(body.get("response_format") or "wav").lower()
        ctype = {"wav": "audio/wav", "pcm": "audio/pcm", "flac": "audio/flac"}.get(fmt, "application/octet-stream")
        return StreamingResponse(_gen(), media_type=ctype)

    @app.websocket("/v1/realtime")
    async def realtime_ws(websocket: WebSocket) -> None:
        if websocket.query_params.get("token") or websocket.query_params.get("api_key"):
            await websocket.close(code=4401)
            return
        if expected_token:
            auth = websocket.headers.get("authorization", "")
            if auth != f"Bearer {expected_token}":
                await websocket.close(code=4401)
                return
        await gw.handle_realtime(websocket)

    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("FLARE_VOICE_HOST", "0.0.0.0")
    port = int(os.environ.get("FLARE_VOICE_PORT", "8765"))
    uvicorn.run(app, host=host, port=port, log_level="info", ws_max_size=64 * 1024 * 1024)
