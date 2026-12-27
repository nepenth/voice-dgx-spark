# AGENTS.md — Coding Agent Guide for `voice-dgx-spark`

This repository documents and packages our production **100% native Hyperflare full-duplex live voice stack** co-hosted on **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** clusters connected over dual-rail 200GbE ConnectX-7 RoCEv2.

## Quick Orientation

- **Target Platform Note:** 2× GB10 SM121 over dual-rail RoCEv2 TP2 is a community-validated setup. Only add upstream's `unqualified` tag inside upstream Hyperflare PRs if reviewers expect it.
- **Zero External Comparisons:** Keep this repo standalone. Do not add comparative tables, claims, or references to other users' recipes or engines.
- **Co-Hosted Invariant:** The voice stack is designed to share the 2× GB10 cluster cleanly alongside a 24/7 primary LLM (`:8000`) while maintaining zero swap (`0 B`) and generous `MemAvailable` headroom.

## Core Architecture

1. **Fish Thinker (`flare-voice-thinker-r0/r1`, `:8020`):** `fishaudio/realtime1-mini-thinker` exported as **MXFP8 W8A8 TP2** with inline BF16 audio encoder (`patches/0001-fish-omni-mxfp8.patch`, `20.7 GiB`/rank, `--memory-limit -4G --kv-cache-limit 262144` for `41` snapshots, pinned to Cortex-A725 cores `0-4,10-14`). Never regress to older NVFP4 Thinker exports.
2. **Streaming TTS (`flare-voice-tts`, `:8021`):** Live production runs [`nepenth/zonos3-small-dgx-spark`](https://github.com/nepenth/zonos3-small-dgx-spark) (Recipe v3.2, native Hyperflare streaming `44.1 kHz` PCM, `#1488` `SpeechPromptFormat`, `#1490` warm-voice feature cache `439 ms` TTFA, `0.40 RTF`); committed 4-suite baseline receipts in `results/verified/` document the earlier `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`24 kHz`, `~0.36 RTF`) stack.
3. **Semantic Turn Detection (`flare-voice-atd`, `:8022` on Node 1):** `fishaudio/realtime1-mini-atd` (`320 ms` chunks, `4`-chunk preroll, `9.24 GiB` VRAM) accelerated with isolated pure-Triton `fla-core` + SM121 `causal_conv1d` (`/opt/flare-voice/atd_deps`, `TRITON_CACHE_DIR=/var/cache/flare-voice/triton`), pre-warmed `run_preroll_head()`, `OMP_NUM_THREADS=1`, and pinned to a single `3.9 GHz` Cortex-X925 core (`taskset -c 19`, `Nice=5` so the primary LLM at `Nice=0` retains strict scheduling priority).
4. **Realtime WebSocket Gateway (`flare-voice-gateway`, `:8765`):** OpenAI-compatible `/v1/realtime` (`Authorization: Bearer` header only; query-string tokens rejected), native `44.1 kHz` output default (`aria_warm`), `90 ms` prebuffer, proportional `max_tokens` ceiling + randomized non-zero `seed` + streaming trailing-silence cutoff, async audio-history compaction, plus parallel MCP tool hub, `web_search`, and `ask_deep_model`.

## Repository Layout

- `assets/` — Dark-mode SVGs (`voice-architecture.svg`, `voice-benchmarks.svg`, `upstream-pr-status.svg`).
- `docs/` — `BUILD.md` (cluster setup, isolated `fla-core` ATD acceleration, systemd startup ordering, and troubleshooting).
- `eval/` — Reproducible 4-suite harness (`run_all.py`, `voice_gate.py`, `atd_eval.py`, `tts_eval.py`, `voicebench_eval.py`).
- `gateway/` — Realtime WebSocket server (`server.py`), ATD HTTP sidecar (`atd_server.py`), MCP/tool registry (`tools.py`), and sanitized config examples.
- `patches/` — `0001-fish-omni-mxfp8.patch` (BF16→MXFP8 W8A8 + inline BF16 audio encoder).
- `results/` — `baseline/` (pre-fix co-hosted load baseline preserved as regression signal) and `verified/` (post-fix idle verification passing all 4 suites).
- `scripts/` — `check-privacy.sh` (generic structural privacy guard + local untracked blocklist).
- `systemd/` — Sanitized unit templates (`__RENDEZVOUS__` placeholders, FHS `/opt`, `/var/lib`, `/var/cache`, `/etc`).

## Public Repo Hygiene (MANDATORY)

- **Never commit credentials, env files, voice recordings, private domains, real names, `/home/<real-user>` paths, or non-example IPs.**
- **Always run the privacy guard before committing:**
  ```bash
  ./scripts/check-privacy.sh --all
  ```
- **Git Author Identity:** Ensure repo-local `user.name` and `user.email` use the public GitHub noreply identity before committing.
