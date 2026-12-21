#!/usr/bin/env python3
"""Run the standardized voice evaluation suite (baseline subset)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/latest")
    ap.add_argument("--voicebench-limit", type=int, default=100, help="Max items per VoiceBench/BBA split (0 = full)")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    steps = [
        ("voice_gate", [py, str(here / "voice_gate.py"), "--out", str(out_dir / "voice_gate.json")]),
        ("atd_eval", [py, str(here / "atd_eval.py"), "--out", str(out_dir / "atd_eval.json")]),
        ("tts_eval", [py, str(here / "tts_eval.py"), "--out", str(out_dir / "tts_eval.json")]),
        (
            "voicebench_eval",
            [
                py,
                str(here / "voicebench_eval.py"),
                "--limit",
                str(args.voicebench_limit),
                "--workers",
                str(args.workers),
                "--out",
                str(out_dir / "voicebench_eval.json"),
            ],
        ),
    ]

    t0 = time.perf_counter()
    summary = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "suites": {}}
    all_ok = True
    for name, cmd in steps:
        print(f"=== Running {name} ===", flush=True)
        ts = time.perf_counter()
        rc = subprocess.run(cmd, env=os.environ.copy()).returncode
        out_file = out_dir / f"{name}.json"
        data = json.loads(out_file.read_text()) if out_file.exists() else {"pass": False, "rc": rc}
        summary["suites"][name] = {
            "pass": bool(rc == 0 and data.get("pass")),
            "elapsed_s": round(time.perf_counter() - ts, 1),
            "rc": rc,
        }
        if not summary["suites"][name]["pass"]:
            all_ok = False
        print(f"=== {name}: {'PASS' if summary['suites'][name]['pass'] else 'FAIL'} ({summary['suites'][name]['elapsed_s']}s) ===", flush=True)

    summary["pass"] = all_ok
    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
