"""Lightweight stdlib HTTP ASR + paralinguistic tone server (Cohere Transcribe 2 Nano + optional Qwen-Audio-3.1-Jev-Tiny)."""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from email.policy import default as email_default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

HOST = os.environ.get('ASR_HOST', '127.0.0.1')
PORT = int(os.environ.get('ASR_PORT', '8023'))
ASR_MODEL_DIR = os.environ.get('ASR_MODEL_DIR', '/var/cache/flare-voice/models/cohere-transcribe-2.0-nano')
ASR_LANGUAGE = os.environ.get('ASR_LANGUAGE', 'en').strip() or 'en'
JEV_ENABLED = os.environ.get('ASR_JEV_ENABLED', '1').strip().lower() not in ('0', 'false', 'no', 'off')
JEV_MODEL_DIR = os.environ.get('ASR_JEV_MODEL_DIR', '/var/cache/flare-voice/models/qwen-audio-3.1-jev-tiny')
JEV_THRESHOLD = float(os.environ.get('ASR_JEV_THRESHOLD', '0.92'))
JEV_MARGIN = float(os.environ.get('ASR_JEV_MARGIN', '0.65'))
MAX_AUDIO_SECONDS = float(os.environ.get('ASR_MAX_AUDIO_SECONDS', '30.0'))
SILENCE_RMS_SKIP = float(os.environ.get('ASR_SILENCE_RMS_SKIP', '40.0'))

JEV_QUESTION = 'Does the speaker sound strongly emotional (frustrated, excited, exhausted, or playful) or mostly calm and neutral in audio_0?'
JEV_LABELS = [
    'mostly calm neutral matter-of-fact voice',
    'strongly frustrated irritated or impatient voice',
    'strongly excited upbeat or enthusiastic voice',
    'strongly tired sleepy or low-energy voice',
    'strongly playful amused or teasing voice',
]
JEV_LABEL_MAP = {
    'mostly calm neutral matter-of-fact voice': 'neutral',
    'strongly frustrated irritated or impatient voice': 'frustrated',
    'strongly excited upbeat or enthusiastic voice': 'excited',
    'strongly tired sleepy or low-energy voice': 'tired',
    'strongly playful amused or teasing voice': 'playful',
}
TONE_HINTS = {
    'frustrated': 'Vocal delivery note: the user sounds frustrated and impatient; stay extra calm, empathetic, and direct without commenting on their tone.',
    'excited': 'Vocal delivery note: the user sounds excited and upbeat; match their warm energy naturally without commenting on their tone.',
    'tired': 'Vocal delivery note: the user sounds tired and low-energy; keep your reply gentle, soothing, and brief without commenting on their tone.',
    'playful': 'Vocal delivery note: the user sounds playful and amused; respond with light, friendly warmth without commenting on their tone.',
}

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s [flare_voice.asr] %(message)s')
log = logging.getLogger('flare_voice.asr')

_lock = threading.Lock()
_proc = None
_asr = None
_jev = None
_s_asr = None
_s_jev = None
_exec = ThreadPoolExecutor(max_workers=2)
_ready = False


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _extract_wav_bytes(headers, raw_body: bytes) -> bytes:
    ctype = (headers.get('Content-Type') or '').lower()
    if 'application/json' in ctype:
        obj = json.loads(raw_body.decode('utf-8'))
        b64 = obj.get('wav_b64') or obj.get('audio') or ''
        if not isinstance(b64, str) or not b64:
            raise ValueError('JSON body requires wav_b64')
        return base64.b64decode(b64)
    if 'multipart/form-data' in ctype:
        raw_msg = f'Content-Type: {headers.get("Content-Type")}\r\n\r\n'.encode('latin1') + raw_body
        msg = BytesParser(policy=email_default).parsebytes(raw_msg)
        for part in msg.iter_parts():
            cd = part.get('Content-Disposition') or ''
            if 'name="file"' in cd or part.get_filename():
                payload = part.get_payload(decode=True)
                if payload:
                    return payload
        raise ValueError('multipart body missing file part')
    return raw_body


def _wav_stats(wav_bytes: bytes) -> tuple[float, float, int]:
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur = len(data) / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean((data * 32768.0) ** 2))) if data.size > 0 else 0.0
    return dur, rms, int(sr)


def _run_asr(wav_path: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    with torch.cuda.stream(_s_asr):
        inputs = _proc.apply_transcription_request(wav_path, language=ASR_LANGUAGE).to('cuda', dtype=torch.bfloat16)
        with torch.inference_mode():
            out = _asr.generate(**inputs, max_new_tokens=256)
        kw = {'audio_chunk_index': inputs['audio_chunk_index']} if 'audio_chunk_index' in inputs else {}
        text = _proc.decode(out, skip_special_tokens=True, **kw)[0].strip()
        _s_asr.synchronize()
    return text, (time.perf_counter() - t0) * 1000.0


def _run_jev(wav_path: str) -> tuple[str, float, float, float]:
    if _jev is None:
        return 'neutral', 0.0, 0.0, 0.0
    t0 = time.perf_counter()
    with torch.cuda.stream(_s_jev):
        res = _jev(wav_path, candidate_labels=JEV_LABELS, question=JEV_QUESTION)
        _s_jev.synchronize()
    scores = {JEV_LABEL_MAP[x['label']]: float(x['score']) for x in res}
    top_k = max(scores, key=scores.get)
    top_s = scores[top_k]
    neu_s = scores.get('neutral', 0.0)
    margin = top_s - neu_s
    tone = top_k if (top_k != 'neutral' and top_s >= JEV_THRESHOLD and margin >= JEV_MARGIN) else 'neutral'
    return tone, top_s, margin, (time.perf_counter() - t0) * 1000.0


def _transcribe_wav(wav_bytes: bytes) -> dict[str, Any]:
    t_all = time.perf_counter()
    dur, rms, sr = _wav_stats(wav_bytes)
    if dur > MAX_AUDIO_SECONDS:
        raise ValueError(f'Audio duration {dur:.1f}s exceeds {MAX_AUDIO_SECONDS:.0f}s cap')
    if dur < 0.15 or rms < SILENCE_RMS_SKIP:
        return {
            'text': '',
            'tone': 'neutral',
            'tone_score': 0.0,
            'tone_margin': 0.0,
            'tone_hint': '',
            'duration_s': round(dur, 3),
            'rms': round(rms, 1),
            'asr_ms': 0.0,
            'jev_ms': 0.0,
            'total_ms': round((time.perf_counter() - t_all) * 1000.0, 1),
            'skipped_silence': True,
        }
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=True) as tmp:
        tmp.write(wav_bytes)
        tmp.flush()
        with _lock:
            fa = _exec.submit(_run_asr, tmp.name)
            fj = _exec.submit(_run_jev, tmp.name) if _jev is not None else None
            text, asr_ms = fa.result()
            if fj is not None:
                tone, top_s, margin, jev_ms = fj.result()
            else:
                tone, top_s, margin, jev_ms = 'neutral', 0.0, 0.0, 0.0
    if not text:
        tone = 'neutral'
    return {
        'text': text,
        'tone': tone,
        'tone_score': round(top_s, 4),
        'tone_margin': round(margin, 4),
        'tone_hint': TONE_HINTS.get(tone, ''),
        'duration_s': round(dur, 3),
        'rms': round(rms, 1),
        'asr_ms': round(asr_ms, 1),
        'jev_ms': round(jev_ms, 1),
        'total_ms': round((time.perf_counter() - t_all) * 1000.0, 1),
        'skipped_silence': False,
    }


def _load_models() -> None:
    global _proc, _asr, _jev, _s_asr, _s_jev, _ready
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    _s_asr = torch.cuda.Stream()
    _s_jev = torch.cuda.Stream()
    log.info('Loading Cohere Transcribe 2 Nano from %s...', ASR_MODEL_DIR)
    _proc = AutoProcessor.from_pretrained(ASR_MODEL_DIR)
    _asr = AutoModelForSpeechSeq2Seq.from_pretrained(ASR_MODEL_DIR, dtype=torch.bfloat16, use_kernels=False).to('cuda').eval()
    if JEV_ENABLED:
        log.info('Loading Qwen-Audio-3.1-Jev-Tiny from %s (T=%.2f M=%.2f)...', JEV_MODEL_DIR, JEV_THRESHOLD, JEV_MARGIN)
        _jev = pipeline(
            'audio-classification',
            model=JEV_MODEL_DIR,
            trust_remote_code=True,
            device='cuda',
            dtype=torch.bfloat16,
            model_kwargs={'use_kernels': False},
        )
    # Warmup with 1s tone burst
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 4000.0).astype(np.int16)
        wf.writeframes(pcm.tobytes())
    _ = _transcribe_wav(buf.getvalue())
    vram_gib = torch.cuda.memory_allocated() / 1073741824.0
    _ready = True
    log.info('flare-voice-asr ready in %.1fs (jev=%s vram=%.2f GiB)', time.perf_counter() - t0, _jev is not None, vram_gib)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path in ('/healthz', '/readyz', '/v1/models'):
            if not _ready:
                _send_json(self, 503, {'ok': False, 'detail': 'loading'})
                return
            payload = {
                'ok': True,
                'service': 'flare-voice-asr',
                'model': 'cohere-transcribe-2.0-nano',
                'jev_enabled': _jev is not None,
                'jev_threshold': JEV_THRESHOLD,
                'jev_margin': JEV_MARGIN,
                'vram_gib': round(torch.cuda.memory_allocated() / 1073741824.0, 2),
            }
            if self.path == '/v1/models':
                payload['object'] = 'list'
                payload['data'] = [{'id': 'cohere-transcribe-2.0-nano', 'object': 'model'}]
            _send_json(self, 200, payload)
            return
        _send_json(self, 404, {'error': 'not found'})

    def do_POST(self) -> None:
        if self.path != '/v1/audio/transcriptions':
            _send_json(self, 404, {'error': 'not found'})
            return
        if not _ready:
            _send_json(self, 503, {'error': 'loading'})
            return
        try:
            n = int(self.headers.get('Content-Length') or '0')
            if n <= 0 or n > 10 * 1024 * 1024:
                _send_json(self, 400, {'error': 'invalid content length'})
                return
            raw = self.rfile.read(n)
            wav_bytes = _extract_wav_bytes(self.headers, raw)
            res = _transcribe_wav(wav_bytes)
            _send_json(self, 200, res)
        except Exception as exc:
            log.exception('Transcription error')
            _send_json(self, 400, {'error': str(exc)})


def main() -> None:
    _load_models()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info('Listening on http://%s:%d', HOST, PORT)
    srv.serve_forever()


if __name__ == '__main__':
    main()
