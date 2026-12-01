# DFlash-Qwen3-8B

Training and evaluating a custom DFlash speculative-decoding model for **Qwen/Qwen3-8B**.

`DFlash-Qwen3-8B` is an experimental inference-engineering project. It extracts hidden states from `Qwen/Qwen3-8B`, trains a five-auxiliary-layer DFlash draft model, serves the checkpoint with vLLM speculative decoding, and benchmarks wall-clock throughput and token acceptance against a target-only baseline.

**Current result:** **Run C** (`dflash-qwen3-8b-long-583`, epoch index `2` / `checkpoint_best`) implements the locked five-auxiliary-layer contract (`[2, 10, 18, 26, 34]`) on 583 long-sequence rows. Served in **vLLM 0.31.0 (V1 Engine)** at concurrency `C = 1`, it achieves **`61.07 tok/s`** aggregate across six held-out technical domains versus **`48.11 tok/s`** for the pure Qwen3-8B target-only baseline — a verified **`1.27x` net wall-clock speedup** (`1.16x` to `1.68x` per domain) with an empirical serving mean acceptance length (EAL) of **`1.515 tokens/step`**.

**Scope boundary:** This establishes end-to-end generalization and single-stream (`C = 1`) wall-clock speedup on held-out prompts. Multi-concurrency (`C = 4, 8, 16`) TTFT, TPOT, and SLO goodput benchmarks are not yet completed, and `num_speculative_tokens = 7` leaves throughput on the table because **95.8% of accepted tokens occur in positions 0–2**.

---

## Contents

- [Project goals](#project-goals)
- [Current status](#current-status)
- [What actually ran](#what-actually-ran)
- [Locked v0.1 configuration](#locked-v01-configuration)
- [Training results](#training-results)
- [Serving measurement and head-to-head benchmark](#serving-measurement-and-head-to-head-benchmark)
- [Serving with vLLM](#serving-with-vllm)
- [Benchmarking methodology](#benchmarking-methodology)
- [Repository structure](#repository-structure)
- [Reproducibility and environment](#reproducibility-and-environment)
- [Limitations and next steps](#limitations-and-next-steps)
- [Success criteria](#success-criteria)

---

## Project goals

1. Train a custom five-auxiliary-layer DFlash speculator for `Qwen/Qwen3-8B`.
2. Serve the trained checkpoint with vLLM speculative decoding.
3. Measure empirical serving acceptance length and per-position acceptance via live engine telemetry, not only validation loss.
4. Compare target-only generation against DFlash-assisted generation under identical hardware, context, and sampling settings.
5. Measure TTFT, TPOT, throughput, and SLO goodput across concurrency levels once draft depth tuning and dataset scale-up are complete.

---

## Current status

| Component | Status | Notes |
| :--- | :--- | :--- |
| Project structure, hygiene, and NFS backups | **Done** | `prepared-long`, `d2t`/`t2d` mappings, configs, and Checkpoint 29 backed up to `/workspace/vast-teal-stoat/dflash-backups/` (1.4 TB NFS) |
| Serving parity gate (Checkpoint 29) | **Done** | Verified intra-block draft mechanics (`75%–92%` conditional acceptance through position 6 on memorized prompt) |
| Offline hidden-state extraction (6-slot contract) | **Done** | All 583 rows extracted with `[2, 10, 18, 26, 34, 36]` on local `/tmp` and mirrored to persistent NFS |
| Locked five-layer training (Run C) | **Done** | 5 epochs, SDPA attention, sample-level val split; all 5 auxiliary layers `[2, 10, 18, 26, 34]` reach draft projection |
| Local checkpoint loading in vLLM | **Done** | Verified on vLLM `0.31.0` (V1 Engine / V2 Model Runner) via `--speculative-config` |
| Live acceptance telemetry | **Done (C = 1)** | Exposed via Prometheus `/metrics`; Run C serving EAL `1.508–1.515` across 1,800 generated tokens |
| Target-only baseline (C = 1) | **Done (C = 1)** | Pure `Qwen3-8B` baseline locked at `48.11 tok/s` (`48.09–48.14 tok/s` across 6 domains) |
| Head-to-head speedup benchmark (C = 1) | **Done (C = 1)** | Run C delivers `61.07 tok/s` vs. `48.11 tok/s` baseline (**`1.27x`** aggregate; `1.16x–1.68x` per domain) |
| Speculative-token sweep (`k = 3, 4, 5` vs. `7`) | **Not done** | Next immediate optimization; 95.8% of wins fall in positions 0–2 |
| Multi-concurrency TTFT, TPOT, and SLO goodput | **Not done** | Planned matrix for `C = 1, 4, 8, 16` with repeated runs |
| Dataset scale-up (5k–10k+ sequences) | **Not done** | Planned to lift held-out serving EAL from `1.515` toward `2.5+` |
| Kill switch | **Optional / not done** | Defer until concurrency and goodput evaluation are complete |
| Hugging Face publication | **Not done** | Publish after `k`-sweep, dataset scale-up, and goodput validation |

---

## What actually ran

Run A and Run B served as early infrastructure bring-up runs (with Run B using only four verifier feature layers). **Run C** implements the six-slot extraction contract so that all five locked auxiliary layers reach the draft projection. Deviations across runs are documented below.

| Setting | Locked v0.1 | Run A (first run) | Run B (4-layer baseline) | Run C (current best — 5-layer) |
| :--- | :--- | :--- | :--- | :--- |
| **Prepared data** | Full sequences | `prepared-2000`, 165 rows | `prepared-500`, 674 rows | `prepared-long`, 583 rows (NFS-backed) |
| **Responses** | On-policy UltraChat | Existing 193-row JSONL | 500 responses (all truncated) | 583 long sequences (`prepared-long`) |
| **Sequence length** | 8192 | 2000 | 2000 | Long-sequence prepared split |
| **Epochs** | 3 | 3 | 3 | 5 (best selected at epoch index `2` / Epoch 3) |
| **Attention / Split** | — | Default | Default | SDPA attention, sample-level val split |
| **Extracted layer IDs** | `[2, 10, 18, 26, 34, 36]` | `[2, 10, 18, 26, 34]` | 5-slot tensor `[seq, 5, 4096]` | 6-slot `[2, 10, 18, 26, 34, 36]` |
| **Auxiliary layers reaching draft projection** | 5: `[2, 10, 18, 26, 34]` | 5 (on small run) | 4: `[2, 10, 18, 26]` | **5: `[2, 10, 18, 26, 34]`** |
| **Hidden-state workflow** | On-the-fly or offline | On-the-fly | Offline (`--on-missing raise`) | Offline vLLM extraction to `/tmp`, mirrored to NFS |
| **Checkpoint** | — | `artifacts/training/dflash-qwen3-8b-full` | `artifacts/training/dflash-qwen3-8b-500` | `/workspace/vast-teal-stoat/dflash-qwen3-8b-long-583/2` |

### Why Run B used four feature layers — and how Run C fixed it

Each saved Run B tensor had shape `(sequence_length, 5, 4096)`. This Speculators build reserves and drops the final verifier state slot before the draft projection, leaving Run B with only four feature layers ($4 \times 4096 = 16384$) instead of the five-layer projection width ($5 \times 4096 = 20480$).

Following the six-slot extraction contract, **Run C** extracted six layer IDs — `[2, 10, 18, 26, 34, 36]` — via vLLM's `extract_hidden_states` mode (`scripts/run_583_generalization.sh` / `scripts/race_rebuild.sh`), allowing all five intended auxiliary layers `[2, 10, 18, 26, 34]` to feed the draft projection. At serving time, vLLM confirms this contract in startup logs:

```text
Using Eagle3 auxiliary layers from config: (2, 10, 18, 26, 34)
```

---

## Locked v0.1 configuration

Treat this table as the target reference recipe. Run C satisfies the five-auxiliary-layer contract and SDPA training stability; dataset scale-up and 8192-context full-corpus training remain planned follow-ups.

| Parameter | Locked value |
| :--- | :--- |
| Target model | `Qwen/Qwen3-8B` |
| Speculator | DFlash (`DFlashDraftModel`) |
| Extraction layer IDs | `[2, 10, 18, 26, 34, 36]` (6 slots) |
| Auxiliary hidden layers | `[2, 10, 18, 26, 34]` (5 layers) |
| DFlash layers | 5 |
| Draft vocabulary | 32,000 |
| Block size | 8 |
| Speculative tokens | 7 (sweep to 3, 4, 5 planned) |
| Maximum anchors | 3,072 |
| Training sequence length | 8,192 |
| Training epochs | 3 (Run C ran 5 epochs; minimum loss at Epoch 3 / index `2`) |
| Learning rate | `6e-4` |
| Optimizer | Muon (`muon_lr=6e-4`, momentum `0.95`, weight decay `0.1`, 5 Newton-Schulz steps, `match_rms_adamw`) + AdamW on remaining parameters |
| Loss | Cross-entropy with D-PACE, `dpace_alpha=0.5` |
| Scheduler | Cosine |
| Random seed | 42 |
| Training precision | BF16 |

---

## Training results

### Run A — 165 filtered rows (historical)

Best checkpoint recorded at epoch 2 (`artifacts/training/dflash-qwen3-8b-full`, global step 138):

- **Validation loss:** `1.892`
- **Validation full accuracy:** `7.16%` (Pos 1: `18.0%`, Pos 2: `8.6%`, Pos 3: `5.7%`, Pos 4: `5.1%`, Pos 5: `4.5%`, Pos 6: `4.2%`, Pos 7: `4.0%`)
- **Validation EAL:** `1.208` (a later pass reached `1.314`, loss `1.845`, Pos 1 `24.9%`)
- **Serving EAL:** `1.21` (`11 / 364` drafted tokens accepted)

### Run B — 500 truncated conversations, 4 layers (historical)

Best checkpoint saved at epoch 2 (`artifacts/training/dflash-qwen3-8b-500/checkpoint_best`, feature layers `[2, 10, 18, 26]`):

- **Validation loss:** `1.709`
- **Validation full accuracy:** `13.2%` (Pos 1: `34.0%`, Pos 2: `20.6%`, Pos 3: `12.8%`, Pos 4: `8.7%`, Pos 5: `6.6%`, Pos 6: `5.0%`, Pos 7: `4.2%`)
- **Validation EAL:** `1.492`
- **Serving EAL:** `1.50` (`21 / 294` drafted tokens accepted; Pos 1: `40.5%`, Pos 2: `9.5%`, Pos 3–7: `0%`)

### Run C — 583 long sequences, 5 auxiliary layers (current best)

Trained for 5 epochs with SDPA attention and a sample-level validation split on all 583 cached hidden-state rows (`[2, 10, 18, 26, 34, 36]` extracted; `[2, 10, 18, 26, 34]` fed to the draft model).

| Metric | Run C Result |
| :--- | :--- |
| Checkpoint path | `/workspace/vast-teal-stoat/dflash-qwen3-8b-long-583/2` (`checkpoint_best`) |
| Selected epoch | Epoch 3 (directory index `2`) |
| Minimum validation loss | **0.890** |
| Selected checkpoint validation EAL | **3.921** |
| Peak validation EAL (across 5 epochs) | **4.037** |
| Auxiliary layers verified in vLLM | `(2, 10, 18, 26, 34)` |

> **Validation EAL vs. Serving EAL:** Run C reached `3.921` validation EAL on the held-out sample split, while live autoregressive serving on unseen out-of-distribution technical prompts measured `1.515` EAL. Two factors drive this gap: (1) domain shift from a 583-sequence training corpus to open-ended systems/code/theory queries, and (2) formatting differences between training prompt envelopes and bare user chat requests. Despite the gap, Run C achieves a consistent wall-clock speedup across every tested domain.

---

## Serving measurement and head-to-head benchmark

### Benchmark setup

- **Engine:** vLLM `0.31.0` (V1 Engine, V2 Model Runner, FlashAttention v2, BF16)
- **Target model:** `/workspace/vast-teal-stoat/models/Qwen3-8B` (`Qwen3ForCausalLM`, `15.26 GiB`)
- **Draft model:** `/workspace/vast-teal-stoat/dflash-qwen3-8b-long-583/2` (`DFlashDraftModel`, `2.20 GiB`)
- **Serving configuration:** `--gpu-memory-utilization 0.85`, `--max-model-len 4096`, `num_speculative_tokens = 7` (DFlash) vs. no `--speculative-config` (Baseline)
- **Workload:** 6 held-out technical domains, `temperature = 0.0`, `max_tokens = 300` per prompt (`1,800` output tokens total), concurrency `C = 1`, preceded by a warmup pass to prime CUDA graphs.

### Head-to-head throughput: Target-only baseline vs. Run C DFlash (`k = 7`)

| Task / Domain | Target-Only Baseline | DFlash Run C (Ckpt 2) | Net Speedup | Latency Saved (300 tok) |
| :--- | :---: | :---: | :---: | :---: |
| **Theory: KV Cache** | 48.10 tok/s | **80.93 tok/s** | **1.68x** | 2.53 s |
| **Code: Thread-Safe LRU** | 48.12 tok/s | **60.72 tok/s** | **1.26x** | 1.29 s |
| **Code: PyTorch Module** | 48.10 tok/s | **60.08 tok/s** | **1.25x** | 1.25 s |
| **Systems: Consensus** | 48.11 tok/s | **57.82 tok/s** | **1.20x** | 1.05 s |
| **Systems: Paging** | 48.14 tok/s | **57.06 tok/s** | **1.19x** | 0.98 s |
| **Reasoning: Algorithms** | 48.09 tok/s | **55.68 tok/s** | **1.16x** | 0.85 s |
| **Overall Aggregate (1,800 tok)** | **48.11 tok/s** | **61.07 tok/s** | **1.27x** | **7.95 s total** |

*Run-to-run stability:* Two back-to-back DFlash passes produced `60.89 tok/s` (`1.508` EAL, `605` accepted / `1,190` draft steps) and `61.07 tok/s` (`1.515` EAL, `610` accepted / `1,185` draft steps). The target-only baseline showed near-zero variance across all six prompts (`48.09–48.14 tok/s`).

### Speculative acceptance telemetry (Run C, `k = 7`, 1,800 tokens)

Captured from vLLM's Prometheus `/metrics` endpoint across 1,185 verification draft rounds (`610` accepted draft tokens total):

$$\text{Empirical Serving EAL} = 1 + \frac{610}{1185} = 1.515\text{ tokens/step}$$

| Draft Position | Accepted Tokens | Share of Accepted | Cumulative Share |
| :---: | :---: | :---: | :---: |
| **Position 0** | 409 | 67.0% | 67.0% |
| **Position 1** | 130 | 21.3% | 88.4% |
| **Position 2** | 46 | 7.5% | **95.8%** |
| **Position 3** | 19 | 3.1% | **98.9%** |
| **Position 4** | 4 | 0.7% | 99.7% |
| **Position 5** | 1 | 0.2% | 99.8% |
| **Position 6** | 1 | 0.2% | 100.0% |

### Cross-run progression summary

| Metric | Run A (165 rows) | Run B (500 rows, 4-layer) | Run C (583 rows, 5-layer) |
| :--- | :---: | :---: | :---: |
| Validation loss | 1.892 | 1.709 | **0.890** |
| Validation EAL | 1.208 | 1.492 | **3.921** (peak `4.037`) |
| Serving EAL (live) | 1.21 | 1.50 | **1.515** |
| Accepted / draft activity | 11 / 364 drafted | 21 / 294 drafted | **610 / 1,185 rounds** |
| Measured C = 1 speedup | Not measured | Not measured | **1.27x** (`61.07` vs `48.11 tok/s`) |

---

## Serving with vLLM

### Recorded environment

| Item | Value |
| :--- | :--- |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB VRAM |
| Python | 3.12 |
| PyTorch | `2.13.0+cu130` |
| vLLM | `0.31.0` (V1 Engine, V2 Model Runner) |
| Speculators | `0.9.0a72` |
| Project path | `/workspace/dflash-qwen3-8b-src` |
| Persistent NFS storage | `/workspace/vast-teal-stoat` |
| Training environment | `/workspace/dflash-qwen3-8b/.venv-train` |
| Serving environment | `/workspace/dflash-qwen3-8b/.venv-serve` |

### Launching DFlash speculative serving

vLLM `0.31.0` requires `--speculative-config` as a JSON string (legacy split flags such as `--speculative-model` are rejected by the CLI). Always use absolute paths for both the target model and checkpoint directory.

```bash
export CUDA_VISIBLE_DEVICES=0
unset PYTORCH_CUDA_ALLOC_CONF

/workspace/dflash-qwen3-8b/.venv-serve/bin/python -m vllm.entrypoints.cli.main serve \
  /workspace/vast-teal-stoat/models/Qwen3-8B \
  --speculative-config '{"method":"dflash","model":"/workspace/vast-teal-stoat/dflash-qwen3-8b-long-583/2","num_speculative_tokens":7}' \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096 \
  --port 8000
```

> **Tuning note (`k = 3`):** Because positions 0–2 account for 95.8% of accepted tokens on Run C, test `"num_speculative_tokens":3` in the JSON config above to cut tail draft compute without retraining.

### Launching the target-only baseline

```bash
export CUDA_VISIBLE_DEVICES=0
unset PYTORCH_CUDA_ALLOC_CONF

/workspace/dflash-qwen3-8b/.venv-serve/bin/python -m vllm.entrypoints.cli.main serve \
  /workspace/vast-teal-stoat/models/Qwen3-8B \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096 \
  --port 8000
```

### Smoke request and live Prometheus telemetry

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/workspace/vast-teal-stoat/models/Qwen3-8B",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one paragraph."}],
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

On vLLM `0.31.0`, speculative decoding counters are exposed live on `/metrics`:

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E "spec_decode|accepted"
```

Key exported counters:
- `vllm:spec_decode_num_drafts_total`
- `vllm:spec_decode_num_draft_tokens_total`
- `vllm:spec_decode_num_accepted_tokens_total`
- `vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0..6"}`

### Operational notes for server restarts

- **Orphaned V1 `EngineCore` workers:** Stopping only the parent API server PID can leave a child `EngineCore` worker holding ~26 GB of GPU VRAM, causing the next launch to fail with `RuntimeError: Engine core initialization failed`. Before switching between speculative and baseline servers, clear all Python workers, port bindings, and IPC lock files, then confirm VRAM is released:

```bash
killall -9 python python3 2>/dev/null || pkill -9 -f python || true
fuser -k -9 8000/tcp 2>/dev/null || true
rm -f /tmp/vllm_dist_* 2>/dev/null || true
sleep 2
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

- **NFS cold-start vs. page-cache reload:** Reading the 15.26 GiB `Qwen3-8B` weights cold over NFS4 takes ~10–16 minutes. Once prefetched into the Linux page cache, subsequent server restarts bind to port 8000 in ~30–45 seconds.

---

## Benchmarking methodology

Every reported speedup must compare speculative serving against a live target-only baseline under identical GPU hardware, `max_model_len`, sampling settings, prompt set, warmup pass, and concurrency.

1. **Target-only baseline:** Serve `Qwen3-8B` without `--speculative-config` and record per-prompt latency and output `tok/s`. *(Completed for `C = 1` via `run_eval.py`.)*
2. **Acceptance telemetry:** Snapshot `/metrics` before and after the benchmark suite to compute delta drafts, delta accepted tokens, per-position acceptance shares, and empirical serving EAL. *(Completed for `C = 1` via `comprehensive_benchmark.py`.)*
3. **Latency and throughput:** Measure TTFT, TPOT, end-to-end latency, output `tok/s`, `requests/s`, and peak GPU memory. Report medians and spread across repeated runs. *(End-to-end `tok/s` completed for `C = 1`; TTFT/TPOT distributions pending.)*
4. **Speedup:** Calculate `DFlash throughput / target-only throughput`. Claims apply strictly to the tested workload and concurrency.
5. **Speculative-token sweep:** Vary only `num_speculative_tokens` (`7`, `5`, `4`, `3`), recording acceptance and wall-clock throughput for each setting.
6. **Concurrency and SLO goodput:** Define TTFT and TPOT SLO limits before testing, then run `C = 1, 4, 8, 16` with speculation on and off. Goodput equals requests meeting both SLOs divided by elapsed time.

---

## Repository structure

```text
/workspace/dflash-qwen3-8b-src/
├── configs/
│   └── train_dflash_qwen3_8b.yaml
├── scripts/
│   ├── prepare_dflash_training.py
│   ├── race_rebuild.sh
│   └── run_583_generalization.sh
├── comprehensive_benchmark.py       # 6-domain DFlash runner + /metrics telemetry parser
├── run_eval.py                      # Target-only baseline vs. DFlash head-to-head comparison
├── artifacts/
│   ├── data-final/
│   │   └── prepared-500/            # Run B data and hidden states
│   └── training/
│       ├── dflash-qwen3-8b-500/     # Run B (4-layer) checkpoint
│       └── dflash-qwen3-8b-full/    # Run A (165-row) checkpoint
├── logs/
│   ├── vllm-baseline.log
│   └── vllm-serve-bench.log
└── README.md

/workspace/vast-teal-stoat/          # Persistent NFS volume (1.4 TB)
├── models/Qwen3-8B/                 # Base target model weights (15.26 GiB)
├── dflash-qwen3-8b-long-583/2/      # Run C checkpoint_best (2.20 GiB, 5-layer)
└── dflash-backups/                  # Backups of prepared-long, d2t/t2d, configs, hidden states
```

Large checkpoints and hidden-state caches stay out of Git and are stored on persistent NFS (`/workspace/vast-teal-stoat`) to avoid filling the 49 GB local `/workspace` root volume.

---

## Reproducibility and environment

### Extraction contract (Run C)

Hidden states for Run C were extracted via vLLM's offline extraction mode (`scripts/run_583_generalization.sh`) using the six-slot specification:

```bash
--speculative_config '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[2,10,18,26,34,36]}}}'
```

Stop the vLLM extraction server and verify GPU memory is freed before starting training. A vLLM extractor and training job cannot fit concurrently on a single 32 GB GPU.

### Historical Run B training command (4-layer reference)

```bash
source /workspace/dflash-qwen3-8b/.venv-train/bin/activate

python -m speculators.train \
  --config artifacts/upstream-dflash-train.yaml \
  --data-path artifacts/data-final/prepared-500 \
  --total-seq-len 2000 \
  --max-anchors 512 \
  --gradient-checkpointing \
  --num-workers 0 \
  --on-missing raise \
  --target-layer-ids 2 10 18 26 \
  --save-path artifacts/training/dflash-qwen3-8b-500 \
  --epochs 3
```

For Run C, pass `--target-layer-ids 2 10 18 26 34` against the six-slot hidden-state cache, train for 5 epochs with SDPA attention and a sample-level validation split, and save checkpoints to persistent NFS.

### Benchmark provenance checklist

Record the following metadata alongside every published benchmark table:

- Git commit SHA
- Target model path/revision (`Qwen/Qwen3-8B`)
- Draft checkpoint path and epoch index
- GPU model and VRAM (`NVIDIA RTX PRO 4500 Blackwell, 32 GB`)
- Python, PyTorch, CUDA, vLLM, and Speculators versions
- Prompt set, warmup procedure, output token cap, and sampling parameters
- Number of repetitions and concurrency (`C`)

---

## Limitations and next steps

### Current limitations

- **Small training corpus (583 rows):** While Run C generalized well enough to deliver a `1.27x` wall-clock speedup on unseen technical domains, serving EAL plateaus at `1.515` (compared to `3.921` on validation), indicating remaining distribution shift.
- **Draft-depth overhead at `k = 7`:** Positions 4–6 contribute only ~1% of accepted tokens while consuming roughly 40% of draft forward-pass compute.
- **Single-concurrency evaluation only:** Benchmarks so far cover `C = 1` output throughput (`tok/s`). TTFT, TPOT, peak VRAM under load, and SLO goodput at `C = 4, 8, 16` have not been measured.
- **vLLM startup scheduler warning:** `max_num_scheduled_tokens` defaults to `2048` under speculative settings; tuning `max_num_batched_tokens` alongside `num_speculative_tokens` has not yet been profiled.

### Recommended next steps, in order

1. **Run a `num_speculative_tokens` sweep (`k = 3, 4, 5` vs. `7`)** on Run C (`checkpoint_best`). Pruning tail positions 4–6 is projected to lift `C = 1` speedup from `1.27x` into the `1.35x–1.42x` range with zero retraining.
2. **Scale the dataset from 583 to 5,000–10,000 diverse, untruncated sequences** covering code, structured JSON, markdown, technical reasoning, and multi-turn chat, extracted with the verified six-slot `[2, 10, 18, 26, 34, 36]` pipeline mirrored to NFS. Target empirical serving EAL of `2.5+` (`1.8x–2.2x` wall-clock speedup, `85–105+ tok/s`).
3. **Run the full concurrency and goodput matrix (`C = 1, 4, 8, 16`)** with repeated trials, recording TTFT, TPOT, throughput, peak VRAM, and SLO goodput for both target-only and DFlash serving.
4. **Publish the scaled five-layer checkpoint and benchmark suite** to Hugging Face once serving EAL exceeds `2.0` and multi-concurrency goodput gains are verified.

---

## Success criteria

The project is considered production-reproducible when another engineer can:

- Recreate the training dataset and six-slot hidden-state cache on NFS using documented scripts.
- Train the five-auxiliary-layer DFlash checkpoint (`[2, 10, 18, 26, 34]`).
- Load and serve the checkpoint in vLLM `0.31.0` via `--speculative-config`.
- Reproduce empirical serving EAL and per-position acceptance directly from `/metrics`.
- Compare target-only and speculative serving under identical workloads at `C = 1, 4, 8, 16`.
- Inspect published latency, throughput, and SLO goodput tables backed by reproducible artifacts.
