# voice-dgx-spark

> **Co-Hosted 100% Native Hyperflare Full-Duplex Realtime Voice Stack on 2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)**
>
> **Environment:** `SM121 / RoCEv2 TP2` · Dual-Rail 200GbE ConnectX-7 RoCEv2 · Zero-NFS Local NVMe · Co-Hosted Alongside 24/7 Primary LLM

<p align="center">
  <img src="assets/voice-benchmarks.svg" alt="Verified 4/4 PASS Voice Stack Evaluation Card on 2x NVIDIA DGX Spark GB10" width="100%" />
</p>

## Highlights

- **All 4 Standardized Voice Suites PASS (`289.2 s` total):** `voice_gate` (**6/6 PASS**, **`349.6 ms`** end-to-end ATD turn TTFA), `atd_eval` (**`64.8 ms` p50 / `65.5 ms` p95**, **`26/26`** exact token parity, **`4.94×`** real-time headroom), `tts_eval` (**`0.362` mean RTF**, **`5.1%`** roundtrip WER, `0.0%` clipping), and `voicebench_eval` (**`62.25%`** macro accuracy across 400 spoken items, `92.0%` OpenBookQA, `0` errors).
- **Co-Hosted by Design:** Runs 24/7 alongside a primary TP2 LLM (`:8000`) across 256 GiB UMA with **zero swap (`0 B`)** and **`~41 GiB` / `~27 GiB` `MemAvailable`** headroom on Node 1 / Node 2, automatically coordinated via [`nepenth/llm-switch`](https://github.com/nepenth/llm-switch) (`LLM_SWITCH_COHOSTED_HEAD_SERVICES` / `LLM_SWITCH_COHOSTED_WORKER_SERVICES`).
- **Native Hyperflare End-to-End:** Fish Thinker MXFP8 W8A8 TP2 with inline BF16 audio encoder (`:8020`) + native Hyperflare `#1140` streaming Qwen3-TTS-12Hz-1.7B (`:8021`) + `fla-core` SM121 Triton-accelerated Fish ATD 320 ms semantic turn detector (`:8022`) + OpenAI-compatible `/v1/realtime` WebSocket gateway with parallel MCP tools (`:8765`).

---

## Voice Stack v4.0 (Live Production Default — Decoupled ASR + Primary LLM)

> **Promoted 2027-01-01:** Replaced the `45.5 GiB` TP2 dense `fish-realtime1-mini-thinker` (`:8020`) with a decoupled **`2.72 GiB`** dual-CUDA-stream perception front-end (**`Cohere Transcribe 2 Nano`** + calibrated **`Qwen-Audio-3.1-Jev-Tiny`**) feeding the existing primary **Mistral 5 Nano v3.8 (`:8000`)** — reclaiming **`~41–42 GiB`** of cluster memory while improving TTFT, reasoning, and multi-tool accuracy.

| Service | Node & Port | Model / Engine | Footprint / Key Config |
| :--- | :---: | :--- | :--- |
| **`flare-voice-asr`** | Node 1 (`:8023`) | `CohereLabs/cohere-transcribe-2.0-nano` + `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` (BF16, TF32, dual CUDA streams) | **`2.72 GiB` VRAM** · `T=0.92, M=0.65` (`0/12` neutral/silence FP, `3/4` prosody recall) · `~1 ms` Jev overlap overhead · `0 ms` silence skip (`RMS < 40`) |
| **`flare-voice-atd`** | Node 1 (`:8022`) | `fishaudio/realtime1-mini-atd` (`4.8B` BF16, `320 ms` chunks) | `9.24 GiB`, isolated Triton `fla-core`, `taskset -c 19`, `Nice=5` |
| **`flare-voice-tts`** | Node 2 (`:8021`) | `ZONOS3-Small` Recipe v3.3 (`C=2`, `44.1 kHz`, `#1649` `--cuda-stream-priority high` under MPS) | `37.6 GiB` · `nova_sharp` default (`4` voices) · `~454 ms` warm TTFA |
| **`flare-voice-gateway`** | Node 2 (`:8765`) | `flare_voice.gateway.server` (`/v1/realtime` WebSocket) | Routes ASR transcripts to `:8000` (`enable_thinking=false`, `temp=0.4`, `max_tokens=240` default / `512` custom), system-role natural-language tone hints (`0` leaks), tuned `ClauseChunker` (`24/55/85`), `[deep_model]` disabled to avoid self-recursion |

**Verified v4.0 Results (vs. retired Fish Thinker TP2):**
- **Cluster `MemAvailable`:** Node 1 **`48 GiB`** (up from `29 GiB`) · Node 2 **`28 GiB`** (up from `6.0 GiB`) · **`Swap: 0 B`**
- **Brain TTFT (p50):** **`112.6 ms`** vs `243.4 ms` (**`2.16×` faster**) · **Blind order-swapped A/B v2:** **Nano `4` – `3` Thinker (`5` ties)**, `0/15` cue leaks, `0/15` tool-tag leaks
- **Live `:8765` WebSocket 8-turn suite:** **`884.7 ms`** (`conv_t3`, `767 ms` gw) / **`941.4 ms`** (`conv_t2`, `840 ms` gw) real client E2E TTFA, `web_search` `910.5 ms` OK, `0.0000%` clipping, exact 3-turn recall, `0` silence hallucinations

---

## Architecture (Historical v3.x 4-Suite Baseline — Retired Fish Thinker TP2)

<p align="center">
  <img src="assets/voice-architecture.svg" alt="2x NVIDIA DGX Spark Co-Hosted Full-Duplex Voice Stack Architecture" width="100%" />
</p>

| Service | Node & Port | Model / Engine | Key Runtime Configuration |
| :--- | :---: | :--- | :--- |
| **`flare-voice-thinker-r0/r1`** | Node 1 & 2 (`:8020`) | `fishaudio/realtime1-mini-thinker` (**MXFP8 W8A8 TP2** + inline BF16 audio encoder) | `20.7 GiB`/rank, `--memory-limit -4G --kv-cache-limit 262144` (`41` prefix-cache snapshots), RoCEv2 port `29641`, cores `0-4,10-14` |
| **`flare-voice-tts`** | Node 2 (`:8021`) | [`nepenth/zonos3-small-dgx-spark`](https://github.com/nepenth/zonos3-small-dgx-spark) (Recipe v3.2, native `44.1 kHz` streaming, `#1488` `SpeechPromptFormat` + `#1490` speaker cache) or `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`24 kHz`) | Native Hyperflare streaming TTS (`:8021`); verified 4-suite baseline below uses `Qwen3-TTS-1.7B`, while live production runs ZONOS3-Small v3.2 (`44.1 kHz`, `439 ms` warm TTFA, `0.40 RTF`) |
| **`flare-voice-atd`** | Node 1 (`:8022`) | `fishaudio/realtime1-mini-atd` (`4.8B` BF16, `320 ms` chunks, `4`-chunk preroll) | `9.24 GiB`, isolated Triton `fla-core` + SM121 `causal_conv1d`, pre-warmed `run_preroll_head()`, `taskset -c 19`, `Nice=5`, `OMP_NUM_THREADS=1` |
| **`flare-voice-gateway`** | Node 2 (`:8765`) | `flare_voice.gateway.server` (`/v1/realtime` WebSocket) | `Authorization: Bearer` only (query tokens rejected), `44.1 kHz` native PCM default (`aria_warm`), `90 ms` prebuffer, streaming trailing-silence cutoff, MCP + `web_search` + `ask_deep_model`, async audio-history compaction |

---

## Verified Evaluation Results (Before vs. After)

Both full JSON result sets are committed for full reproducibility:
- **[`results/baseline/`](results/baseline/)**: Initial pre-fix run under active primary-LLM contention (`dd18248`, `432.3 s`, **FAIL** — preserved as a regression signal).
- **[`results/verified/`](results/verified/)**: Post-fix verified run on idle cluster (`289.2 s`, **4/4 PASS**).

| Suite / Check | Gate | Baseline (`results/baseline/`) | **Verified (`results/verified/`)** | Key Engineering Change |
| :--- | :---: | :---: | :---: | :--- |
| **`voice_gate` — `health`** | Services healthy | PASS (`9.27 GiB`) | **PASS** (`9.27 GiB`, `atlas_male`) | — |
| **`voice_gate` — `concurrent_tts`** | `< 0.75` RTF (2-way) | `0.848 / 0.850` (FAIL) | **`0.378 / 0.382` (PASS)** | Idle cluster (no `spark-llm` bus contention) |
| **`voice_gate` — `parallel_tools`** | `< 3,000 ms`, 2 tools | `935 ms` (PASS) | **`939.0 ms` (PASS)** | Parallel MCP tool-call dispatch |
| **`voice_gate` — `atd_e2e` TTFA** | `< 1,500 ms` | `2,453 ms` (FAIL) | **`349.6 ms` (PASS · `7.0×` faster)** | `fla-core` + X925 core 19 eliminates ATD↔Thinker stalls |
| **`voice_gate` — `warm_multiturn`** | `< 1,000 ms` / turn | `1,951 / 686 / 882 ms` (FAIL) | **`864.5 / 876.9 / 934.6 ms` (PASS)** | Warm Thinker KV prefix cache verified |
| **`voice_gate` — `summary_pacing_rms`** | `min_2s_rms > 150` | `10.7` (FAIL · EOS loop) | **`1,021.7` (PASS)** (`388.2 ms` TTFA) | Gateway random `seed`, `max_tokens` cap & `0.64 s` trailing-silence cutoff |
| **`atd_eval` — `reference_fixture`** | `>=90%` parity, `<160 ms` p95 | `26/26`, `270.4 ms` p95 (FAIL) | **`26/26`, `65.54 ms` p95 (PASS · `4.94×` RT)** | Isolated Triton `fla-core` + core 19 `Nice=5` + `run_preroll_head()` |
| **`atd_eval` — `full_duplex_checks`** | No false trigger + EoT | PASS | **PASS** | Silence + turn-taken/turn-end verified |
| **`tts_eval` (`20` prompts)** | `< 0.50` RTF, `< 10%` WER | `0.802` RTF, `3.21%` WER (FAIL) | **`0.362` RTF (`0.367` p95), `5.1%` WER (PASS)** | `min_rms = 742.8`, `0.0%` clipping |
| **`voicebench_eval` (`400` items)** | `0` errors | `63.75%` macro (PASS) | **`62.25%` macro (`92%` OBQA, `71%` MMSU, `46%` SD-QA, `40%` BBA, PASS)** | Latency dropped `855 → 476 ms` p50 on OpenBookQA |

### What Actually Caused the Baseline Failures (Root-Cause Breakdown)

1. **Fish ATD Pure-Python GDN Fallback + Efficiency-Core Pinning (`270.4 ms` → `65.5 ms` p95):**
   - Without `flash-linear-attention`, `transformers` fell back to a 64-step eager Python loop across all 24 Gated DeltaNet layers (`169.3 ms` even at `0%` GPU). Installing pure-Triton `fla-core` into isolated `/opt/flare-voice/atd_deps` activated SM121 Triton kernels (`26/26` exact match).
   - Pinning ATD to GB10's `2.8 GHz` Cortex-A725 efficiency cores (`0-4,10-14`) left Python kernel launch CPU-bound at `142 ms`. Moving ATD to a single `3.9 GHz` Cortex-X925 P-core (`taskset -c 19`, `Nice=5` so the primary LLM at `Nice=0` retains strict priority, plus `OMP_NUM_THREADS=1`) halved latency again to **`64.8 ms` p50 / `65.5 ms` p95** (`4.94×` real-time headroom — staying `< 160 ms` even under heavy co-hosted LLM load).
   - Pre-running `_engine.run_preroll_head()` at startup and on `/v1/atd/reset` eliminated the `858 ms` chunk-0 preroll spike (`~131 ms`).
2. **Qwen3-TTS Deterministic `seed=0` EOS Silence Runaway (`min_2s_rms: 10.7` → `1,021.7`):**
   - When `/v1/audio/speech` callers omit `seed`, Hyperflare defaults to `seed=0`, which deterministically missed `codec_eos_id` on certain clauses and streamed `15–34 s` of `RMS ≈ 0.6` digital silence until hitting `max_model_len=512` (`39.84 s`).
   - Adding a randomized non-zero `seed`, a proportional `max_tokens` cap, and a streaming trailing-silence cutoff (`>= 0.64 s` of `RMS < 25` after voiced speech) in `gateway/server.py` caught mid-flight EOS misses cleanly and aborted runaway TTS decoding immediately.
3. **Co-Hosted LPDDR5X Contention During the Initial Run:**
   - During the initial `dd18248` baseline, the co-hosted primary LLM was active on Node 2, slowing TTS (`0.36 → 0.80 RTF`, still `< 1.0` real-time) and Thinker turns. Rerunning on an idle cluster confirmed `0.362` RTF and `349.6 ms` end-to-end TTFA.

### Co-Hosting Latency & Contention Profile

| Scenario | Measured Impact | Notes |
| :--- | :--- | :--- |
| **1. Voice Stack Idle (Resident in UMA)** | **`~0 ms`** added to primary LLM (`:8000`) | Primary LLM runs on `3.9 GHz` X925 P-cores (`5-9,15-19`, `Nice=0`), Voice Thinker on `2.8 GHz` A725 E-cores (`0-4,10-14`) with a dedicated RoCE port (`29641`), `0 B` swap, `~41 / ~27 GiB` `MemAvailable`. Tradeoff is RAM capacity only (`4.19M` vs `8.39M` primary KV). |
| **2. Simultaneous Active Inference (`:8000` + `:8020`)** | **`+91–379 ms` p50 (`1.2–1.8×`)** on Thinker VoiceBench turns; TTS `0.36 → 0.80 RTF` | Both TP2 models share GB10's `273 GB/s` LPDDR5X bus per node (`OpenBookQA` `476 → 855 ms`, `MMSU` `510 → 749 ms`, `SD-QA` `525 → 617 ms`, `parallel_tools` `939 → 2,149 ms`). Bus sharing is symmetric during the brief `~0.5–1.5 s` voice decode bursts, returning to full speed immediately between turns. |
| **3. Voice Escalation (`ask_deep_model` → `:8000`)** | **`~0.7–1.4 s`** Thinker wrapper latency | Two short Thinker hops on top of `:8000` generation (emitting the tool call + speaking the first summary clause), masked UX-wise by an immediate spoken cue while the primary LLM runs. |

---

## Upstream Contributions & PR Ledger

<p align="center">
  <img src="assets/upstream-pr-status.svg" alt="Upstream Hyperflare Voice PR Ledger as of 2026-12-20" width="100%" />
</p>

Verified upstream PR statuses as of **2026-12-25**:

| Upstream PR | Status | What It Contributes |
| :--- | :---: | :--- |
| [`NVIDIA/hyperflare-inference#1140`](https://github.com/NVIDIA/hyperflare-inference/pull/1140) | **Merged** *(2026-12-17)* | Native autoregressive streaming TTS, voice cloning, `/v1/audio/speech`, and `/v1/audio/voices` |
| [`NVIDIA/hyperflare-inference#1190`](https://github.com/NVIDIA/hyperflare-inference/pull/1190) | **Ready To Merge** | Allow `PromptRawText` on speech-only cores & size `audio_input` `max_body_bytes` (`0` blockers) |
| [`local-inference-lab/hyperflare-blackwell-recipes#503`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/503) | **Open (In Review)** | Native `Qwen/Qwen3-TTS-12Hz-1.7B-Base` streaming voice-cloning recipe |
| [`NVIDIA/hyperflare-inference#1191`](https://github.com/NVIDIA/hyperflare-inference/pull/1191) | **Closed (Upstream Prereq Closed)** | FishOmni Slaney log-mel frontend and chunked Conv2d token geometry (prerequisite `#1144` closed upstream) |
| [`local-inference-lab/hyperflare-blackwell-recipes#504`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/504) | **Closed (Upstream Prereq Closed)** | FishOmni (`fishaudio/realtime1-mini-thinker`) TP1/TP2 recipe (prerequisite `#448` closed upstream; MXFP8 delta preserved in `patches/0001-fish-omni-mxfp8.patch`) |

---

## Repository Layout

- `assets/` — Dark-mode architecture, benchmark, and upstream PR ledger SVGs.
- `docs/BUILD.md` — FHS layout, node placement, startup ordering, isolated `fla-core` ATD acceleration, and deployment guide.
- `gateway/` — Production Realtime WebSocket gateway (`server.py`), ATD HTTP sidecar (`atd_server.py`), MCP/tool registry (`tools.py`), and sanitized config examples (`gateway.env.example`, `tools.toml.example`).
- `patches/0001-fish-omni-mxfp8.patch` — BF16→MXFP8 W8A8 weight loading + inline BF16 audio encoder delta (`decoder.py`, `moe.py`, `weights.py`, parent of `df97b25d5506b4cae96a99424999a7bbb35fb211`).
- `systemd/` — Sanitized systemd unit templates (`__RENDEZVOUS__` placeholder; no live credentials, keys, or cluster IPs).
- `eval/` — Reproducible 4-suite evaluation harness (`run_all.py`, `voice_gate.py`, `atd_eval.py`, `tts_eval.py`, `voicebench_eval.py`).
- `results/` — Committed JSON receipts for both `baseline/` (pre-fix loaded) and `verified/` (post-fix 4/4 PASS).
- `scripts/check-privacy.sh` & `.githooks/pre-commit` — Two-layer structural privacy & secret scanner.

---

## Quick Verification

See [`docs/BUILD.md`](docs/BUILD.md) for full cluster deployment steps. To run the 4-suite harness against an idle cluster:

```bash
set -a
source /etc/flare-voice/gateway.env
set +a
export FLARE_THINKER_URL=http://<NODE1_IP>:8020
export FLARE_TTS_URL=http://127.0.0.1:8021
export FLARE_VOICE_ATD_URL=http://127.0.0.1:8022
export FLARE_GATEWAY_HTTP=http://127.0.0.1:8765
export FLARE_GATEWAY_WS=ws://127.0.0.1:8765/v1/realtime
export ATD_MODEL_DIR=/var/cache/flare-voice/models/fishaudio--realtime1-mini-atd

/opt/flare-voice/.venv/bin/python eval/run_all.py \
  --out-dir results/latest \
  --voicebench-limit 100 \
  --workers 2
```

Before committing any local changes, always run:

```bash
./scripts/check-privacy.sh --all
```
