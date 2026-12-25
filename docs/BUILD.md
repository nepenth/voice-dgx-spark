# Build, Deployment & Tuning Guide (`voice-dgx-spark`)

> **Environment:** `SM121 / RoCEv2 TP2` — Tested on 2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121, 256 GiB UMA total) over dual-rail 200GbE ConnectX-7 RoCEv2.

## 1. FHS Layout & System User

All services run under a dedicated `nologin` system user (`flare:flare`) using standard FHS paths (never under `/home/<user>`):

| Path | Purpose |
| :--- | :--- |
| `/opt/flare/bin/flare-voice-thinker` | Hyperflare runtime binary for Fish Thinker TP2 (`:8020`) |
| `/opt/flare/bin/flare-voice-tts` | Hyperflare runtime binary for Qwen3-TTS (`:8021`) |
| `/opt/flare-voice/` | Python gateway (`flare_voice/gateway/`), `atd_server.py`, `.venv/`, isolated `atd_deps/` |
| `/var/cache/flare-voice/cores/` | Exported local NVMe Hyperflare cores (zero NFS at runtime) |
| `/var/cache/flare-voice/models/` | Local `fishaudio/realtime1-mini-atd` weights |
| `/var/cache/flare-voice/triton/` | Cached Triton kernels for `fla-core` ATD Gated DeltaNet layers |
| `/var/lib/flare-voice/` | Registered reference voices (`voices/`, `voice-store/`) and runtime state |
| `/etc/flare-voice/` | Root/service-owned `gateway.env`, `tools.toml`, publisher keys, trust store (`0640 root:flare`) |

## 2. Node Placement & Startup Ordering

Start the co-hosted primary LLM (`:8000`) **first** so it claims its KV pool before voice services initialize. When managing primary-LLM cutovers with [`nepenth/llm-switch`](https://github.com/nepenth/llm-switch), configure these keys in `/etc/llm-switch/llm-switch.env`:

```bash
LLM_SWITCH_COHOSTED_HEAD_SERVICES="flare-voice-thinker-r0.service"
LLM_SWITCH_COHOSTED_WORKER_SERVICES="flare-voice-thinker-r1.service flare-voice-tts.service flare-voice-atd.service flare-voice-gateway.service"
```

`llm-switch switch` pauses these units before starting the primary LLM and resumes them once `:8000` is ready. Full-UMA primary profiles (e.g. Mistral 5 Flash) set `COHOSTED_SERVICES=0` so the voice stack remains cleanly stopped.

Manual startup order:

1. **Primary LLM** (`:8000`, Node 1 + Node 2) — pinned to Cortex-X925 P-cores (`5-9,15-19`, `Nice=0`).
2. **`flare-voice-thinker-r0`** (Node 1 `:8020`) + **`flare-voice-thinker-r1`** (Node 2) — MXFP8 W8A8 TP2 over RoCEv2 port `29641`, pinned to Cortex-A725 cores (`0-4,10-14`), `--memory-limit -4G --kv-cache-limit 262144` (`41` prefix-cache snapshots, `~1.4 GiB` KV/rank).
3. **`flare-voice-tts`** (Node 2 `:8021`) — [`nepenth/zonos3-small-dgx-spark`](https://github.com/nepenth/zonos3-small-dgx-spark) native Hyperflare Recipe v3.1 (`44.1 kHz` streaming PCM) or `qwen3-tts-1.7b-base` (`Q8_0`, `24 kHz`), pinned to `0-4,10-14`.
4. **`flare-voice-atd`** (Node 1 `:8022`) — `fishaudio/realtime1-mini-atd`, `fla-core` + SM121 `causal_conv1d` isolated in `/opt/flare-voice/atd_deps`, pinned to single X925 core `19` with `Nice=5` and `OMP_NUM_THREADS=1`.
5. **`flare-voice-gateway`** (Node 2 `:8765`) — OpenAI-compatible `/v1/realtime` WebSocket server, `--ws websockets-sansio`, `FLARE_VOICE_PREBUFFER_MS=90`, pinned to `4,14`.

## 3. Applying the Fish Thinker MXFP8 Patch

`patches/0001-fish-omni-mxfp8.patch` adds direct BF16→MXFP8 W8A8 weight loading (`decoder.py`, `moe.py`, `weights.py`) while keeping the inline audio encoder in BF16. Verify cleanly against the parent of upstream commit `df97b25d5506b4cae96a99424999a7bbb35fb211`:

```bash
git apply --check /path/to/voice-dgx-spark/patches/0001-fish-omni-mxfp8.patch
```

## 4. Accelerating Fish ATD (`270 ms → 65.1 ms` p95)

`fishaudio/realtime1-mini-atd` is a 4.8B BF16 hybrid model (32-layer causal audio encoder + 24 Gated DeltaNet + 8 GQA layers). Without Flash Linear Attention, `transformers` falls back to a 64-step eager Python loop across all 24 GDN layers (`169 ms` idle / `270 ms` loaded).

Install pure-Triton `fla-core` + `einops` into an isolated target directory so your primary Hyperflare export virtualenv stays completely untouched:

```bash
sudo mkdir -p /opt/flare-voice/atd_deps /var/cache/flare-voice/triton
uv pip install --target /opt/flare-voice/atd_deps \
  --python /opt/flare/.venv/bin/python \
  --no-deps fla-core einops
sudo chown -R flare:flare /opt/flare-voice/atd_deps /var/cache/flare-voice/triton
```

Key runtime optimizations in `systemd/flare-voice-atd.service` and `gateway/atd_server.py`:
- **`PYTHONPATH=/opt/flare-voice/atd_deps` + `TRITON_CACHE_DIR=/var/cache/flare-voice/triton`**: Automatically activates SM121 Triton `fla` kernels on all 24 GDN layers (`26/26` exact token parity against `examples/reference_chunks_preroll4.jsonl`).
- **Single Cortex-X925 core (`taskset -c 19`) + `Nice=5` + `OMP_NUM_THREADS=1`**: GB10 cores `0-4,10-14` are `2.8 GHz` Cortex-A725 E-cores (where Python CUDA-launch overhead stalls ATD at `142 ms`), while cores `5-9,15-19` are `3.9 GHz` Cortex-X925 P-cores (`64.8 ms` p50). Setting `Nice=5` guarantees the co-hosted primary LLM (`Nice=0`) retains strict CPU scheduling priority.
- **Startup & Reset Preroll Pre-warming**: `atd_server.py` calls `_engine.run_preroll_head()` at startup and on `/v1/atd/reset` so the 3 zero-audio preroll chunks do not stall chunk 0 (`857.7 ms → ~131 ms`).

## 5. Gateway TTS Guardrails (`gateway/server.py`)

`Qwen3-TTS-12Hz-1.7B-Base` uses autoregressive 12.5 Hz codec decoding with `sampling_defaults` (`T=0.9, top_k=50, repetition_penalty=1.05`). When a client omits `seed`, `/v1/audio/speech` defaults to `seed=0`, which can deterministically miss `codec_eos_id` on certain clauses and emit dead silence until `max_model_len=512` (`39.84 s`).

`_fetch_clause()` in `gateway/server.py` prevents runaway silence stalls in three layers:
1. **Per-clause randomized non-zero `seed`** (`random.randint(1, 2_147_483_647)`).
2. **Proportional `max_tokens` ceiling** (`max(48, min(320, int(len(spoken) * 1.8) + 40))` at 12.5 Hz).
3. **Streaming trailing-silence cutoff**: Once voiced audio (`RMS >= 250`) has been heard, if `>= 8` consecutive `80 ms` frames (`0.64 s`) drop below `RMS < 25`, the gateway keeps `2` natural decay frames (`0.16 s`), drops the dead-silence tail, and immediately closes the TTS HTTP stream.

## 6. Deploying Systemd Templates

1. Copy `systemd/*.service` to `/etc/systemd/system/` on the corresponding node.
2. Replace `__RENDEZVOUS__` with your private cluster RoCEv2 IP (e.g., `192.168.100.10`).
3. Create `/etc/flare-voice/gateway.env` and optional `/etc/flare-voice/tools.toml` from `gateway/*.example` (`chmod 0640`, `chown root:flare`).
4. Reload and start in order:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now flare-voice-thinker-r0   # Node 1
   sudo systemctl enable --now flare-voice-thinker-r1 flare-voice-tts flare-voice-atd flare-voice-gateway   # Node 2
   ```

## 7. Running the 4-Suite Evaluation Harness

Run when the cluster is idle before treating results as a release gate:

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
  --out-dir results/verified \
  --voicebench-limit 100 \
  --workers 2
```
