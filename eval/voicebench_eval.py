#!/usr/bin/env python3
"""Standardized spoken-audio evaluation for Fish Thinker MXFP8 (:8020).

Streams real spoken WAV items directly from HuggingFace datasets-server (no heavy
`datasets`/`torchaudio` dependencies required) and evaluates native audio-in comprehension:
  - VoiceBench (hlt-lab/voicebench):
      * openbookqa/test   (spoken science MCQA — exact A/B/C/D)
      * mmsu/engineering  (spoken MMLU engineering MCQA — exact A/B/C/D)
      * sd-qa/usa         (human US-English spoken factual QA — normalized match)
  - Big Bench Audio (ArtificialAnalysis/big_bench_audio):
      * default/train     (spoken reasoning — normalized exact match)

Default limits (100 / 107 / 100 / 100 = 407 real spoken items) complete in ~6-10 minutes.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from typing import Any


def _http_get_bytes(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "voice-dgx-spark-eval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while limit <= 0 or len(rows) < limit:
        batch = 100 if limit <= 0 else min(100, limit - len(rows))
        qs = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": batch,
        })
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        data = json.loads(_http_get_bytes(url, timeout=30))
        got = [item["row"] for item in data.get("rows", [])]
        if not got:
            break
        rows.extend(got)
        offset += len(got)
        if offset >= int(data.get("num_rows_total", 0)):
            break
    return rows


def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_mc_letter(text: str) -> str:
    t = text.strip()
    # Look for explicit leading letter or "Answer: X"
    m = re.match(r"^\s*(?:answer\s*[:\-]?\s*)?\(?([A-Da-d])\)?(?:\b|[.):])", t)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b(?:option|choice|answer\s+is)\s+\(?([A-Da-d])\)?\b", t, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", t)
    return m.group(1).upper() if m else ""


def _score_item(kind: str, pred: str, ref: str) -> bool:
    if kind == "mc":
        return _extract_mc_letter(pred) == ref.strip().upper()[:1]
    np_ = _norm(pred)
    nr = _norm(ref)
    if not nr:
        return False
    if nr in np_:
        return True
    # Also match single-word yes/no or valid/invalid at start
    if nr in ("yes", "no", "valid", "invalid", "true", "false"):
        return bool(re.search(rf"\b{re.escape(nr)}\b", np_))
    return False


def _to_wav16(raw: bytes) -> bytes:
    if raw[:4] == b"RIFF":
        return raw
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-t", "29.5", tmp.name],
            input=raw,
            capture_output=True,
            check=True,
        )
        return open(tmp.name, "rb").read()


def _query_thinker(
    thinker_url: str,
    model: str,
    audio_src_url: str,
    sys_prompt: str,
    max_tokens: int,
) -> tuple[str, float]:
    raw_bytes = _http_get_bytes(audio_src_url, timeout=30)
    wav_bytes = _to_wav16(raw_bytes)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                ],
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{thinker_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        resp = json.loads(r.read())
    lat_ms = (time.perf_counter() - t0) * 1000.0
    txt = (resp["choices"][0]["message"].get("content") or "").strip()
    return txt, lat_ms


def eval_split(
    thinker_url: str,
    model: str,
    name: str,
    dataset: str,
    config: str,
    split: str,
    kind: str,
    ref_key: str,
    limit: int,
    workers: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows = _fetch_hf_rows(dataset, config, split, limit)
    if kind == "mc":
        sys_prompt = "Listen carefully to the spoken multiple-choice question. Reply with ONLY the single correct option letter (A, B, C, or D)."
        max_tokens = 16
    elif kind == "bba":
        sys_prompt = "Listen carefully to the spoken reasoning question and give the exact final answer concisely."
        max_tokens = 64
    else:
        sys_prompt = "Listen carefully to the spoken factual question and answer concisely with the exact answer."
        max_tokens = 48

    def _one(row: dict[str, Any]) -> tuple[bool, float, str | None]:
        audio_info = row["audio"]
        if isinstance(audio_info, list):
            audio_url = audio_info[0]["src"]
        else:
            audio_url = audio_info["src"]
        ref = str(row[ref_key])
        try:
            pred, lat_ms = _query_thinker(thinker_url, model, audio_url, sys_prompt, max_tokens)
            return _score_item(kind, pred, ref), lat_ms, None
        except Exception as exc:
            return False, 0.0, str(exc)

    correct = 0
    errors = 0
    lats: list[float] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for ok, lat, err in ex.map(_one, rows):
            if err:
                errors += 1
            else:
                lats.append(lat)
                if ok:
                    correct += 1
    n_eval = len(rows) - errors
    acc = (correct / n_eval) if n_eval else 0.0
    lats.sort()
    p50 = lats[len(lats) // 2] if lats else 0.0
    return {
        "name": name,
        "dataset": f"{dataset}:{config}/{split}",
        "total": len(rows),
        "evaluated": n_eval,
        "errors": errors,
        "correct": correct,
        "accuracy_pct": round(acc * 100.0, 2),
        "lat_p50_ms": round(p50, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinker-url", default=os.environ.get("FLARE_THINKER_URL", "http://127.0.0.1:8020"))
    ap.add_argument("--model", default=os.environ.get("FLARE_THINKER_MODEL", "fish-realtime1-mini-thinker"))
    ap.add_argument("--limit", type=int, default=100, help="Max items per split (0 = full split)")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent Thinker requests")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    splits = [
        ("voicebench_openbookqa", "hlt-lab/voicebench", "openbookqa", "test", "mc", "reference", args.limit),
        ("voicebench_mmsu_engineering", "hlt-lab/voicebench", "mmsu", "engineering", "mc", "reference", args.limit if args.limit > 0 else 0),
        ("voicebench_sdqa_usa", "hlt-lab/voicebench", "sd-qa", "usa", "qa", "reference", args.limit),
        ("big_bench_audio", "ArtificialAnalysis/big_bench_audio", "default", "train", "bba", "official_answer", args.limit),
    ]
    results = []
    for name, ds, cfg, sp, kind, rk, lim in splits:
        res = eval_split(args.thinker_url, args.model, name, ds, cfg, sp, kind, rk, lim, args.workers)
        results.append(res)
        print(
            f"[{name}] {res['correct']}/{res['evaluated']} = {res['accuracy_pct']}% "
            f"(p50={res['lat_p50_ms']}ms, err={res['errors']}, {res['elapsed_s']}s)",
            file=sys.stderr,
            flush=True,
        )

    avg_acc = sum(r["accuracy_pct"] for r in results) / max(len(results), 1)
    total_err = sum(r["errors"] for r in results)
    report = {
        "suite": "voicebench_and_bba",
        "pass": total_err == 0 and avg_acc >= 50.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "macro_accuracy_pct": round(avg_acc, 2),
        "total_items": sum(r["evaluated"] for r in results),
        "total_errors": total_err,
        "splits": results,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
