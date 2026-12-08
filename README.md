# DFlash-Qwen3-8B

Training and evaluating a custom DFlash speculative-decoding model for **Qwen/Qwen3-8B**.

DFlash-Qwen3-8B is an experimental inference-engineering project. It extracts hidden states from Qwen/Qwen3-8B, trains a five-auxiliary-layer DFlash draft model, serves the checkpoint with vLLM speculative decoding, and benchmarks wall-clock throughput and token acceptance against a target-only baseline.

**Current result**: Run C (`dflash-qwen3-8b-long-583`, epoch index 2 / `checkpoint_best`) implements the locked five-auxiliary-layer contract (`[2, 10, 18, 26, 34]`) on 583 long-sequence rows. Served in vLLM 0.31.0 (V1 Engine) at concurrency \(C = 1\), it achieves **61.07 tok/s** aggregate across six held-out technical domains versus **48.11 tok/s** for the pure Qwen3-8B target-only baseline — a verified **1.27×** net wall-clock speedup (1.16× to 1.68× per domain) with an empirical serving mean acceptance length (EAL) of **1.515** tokens/step.

**Scope boundary**: This establishes end-to-end generalization and single-stream (\(C = 1\)) wall-clock speedup on held-out prompts. Multi-concurrency (\(C = 4, 8, 16\)) TTFT, TPOT, and SLO goodput benchmarks are not yet completed, and `num_speculative_tokens = 7` leaves throughput on the table because 95.8% of accepted tokens occur in positions 0–2.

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
- [Appendix: D-PACE and Muon](#appendix-d-pace-and-muon)

## Project goals

- Train a custom five-auxiliary-layer DFlash speculator for Qwen/Qwen3-8B.
- Serve the trained checkpoint with vLLM speculative decoding.
- Measure empirical serving acceptance length and per-position acceptance via live engine telemetry, not only validation loss.
- Compare target-only generation against DFlash-assisted generation under identical hardware, context, and sampling settings.
- Measure TTFT, TPOT, throughput, and SLO goodput across concurrency levels once draft depth tuning and dataset scale-up are complete.

## Current status

| Component | Status | Notes |
|-----------|--------|-------|
| Project structure, hygiene, and NFS backups | Done | `prepared-long`, d2t/t2d mappings, configs, and Checkpoint 29 backed up to `/workspace/vast-teal-stoat/dflash-backups/` (1.4 TB NFS) |
| Serving parity gate (Checkpoint 29) | Done | Verified intra-block draft mechanics (75%–92% conditional acceptance through position 6 on memorized prompt) |
| Offline hidden-state extraction (6-slot contract) | Done | All 583 rows extracted with `[2, 10, 18, 26, 34, 36]` on local `/tmp` and mirrored to persistent NFS |
| Locked five-layer training (Run C) | Done | 5 epochs, SDPA attention, sample-level val split; all 5 auxiliary layers `[2, 10, 18, 26, 34]` reach draft projection |
| Local checkpoint loading in vLLM | Done | Verified on vLLM 0.31.0 (V1 Engine / V2 Model Runner) via `--speculative-config` |
| Live acceptance telemetry | Done (\(C = 1\)) | Exposed via Prometheus `/metrics`; Run C serving EAL 1.508–1.515 across 1,800 generated tokens |
| Target-only baseline (\(C = 1\)) | Done (\(C = 1\)) | Pure Qwen3-8B baseline locked at 48.11 tok/s (48.09–48.14 tok/s across 6 domains) |
| Head-to-head speedup benchmark (\(C = 1\)) | Done (\(C = 1\)) | Run C delivers 61.07 tok/s vs. 48.11 tok/s baseline (1.27× aggregate; 1.16×–1.68× per domain) |
| Speculative-token sweep (\(k = 3, 4, 5\) vs. 7) | Not done | Next immediate optimization; 95.8% of wins fall in positions 0–2 |
| Multi-concurrency TTFT, TPOT, and SLO goodput | Not done | Planned matrix for \(C = 1, 4, 8, 16\) with repeated runs |
| Dataset scale-up (5k–10k+ sequences) | Not done | Planned to lift held-out serving EAL from 1.515 toward 2.5+ |
| Kill switch | Optional / not done | Defer until concurrency and goodput evaluation are complete |
| Hugging Face publication | Not done | Publish after k-sweep, dataset scale-up, and goodput validation |

## What actually ran

Run A and Run B served as early infrastructure bring-up runs (with Run B using only four verifier feature layers). Run C implements the six-slot extraction contract so that all five locked auxiliary layers reach the draft projection.

| Setting | Locked v0.1 | Run A (first run) | Run B (4-layer baseline) | Run C (current best — 5-layer) |
|---------|-------------|-------------------|---------------------------|--------------------------------|
| Prepared data | Full sequences | `prepared-2000`, 165 rows | `prepared-500`, 674 rows | `prepared-long`, 583 rows (NFS-backed) |
| Responses | On-policy UltraChat | Existing 193-row JSONL | 500 responses (all truncated) | 583 long sequences (`prepared-long`) |
| Sequence length | 8192 | 2000 | 2000 | Long-sequence prepared split |
| Epochs | 3 | 3 | 3 | 5 (best selected at epoch index 2 / Epoch 3) |
| Attention / Split | — | Default | Default | SDPA attention, sample-level val split |
| Extracted layer IDs | `[2, 10, 18, 26, 34, 36]` | `[2, 10, 18, 26, 34]` | 5-slot tensor `[seq, 5, 4096]` | 6-slot `[2, 10, 18, 26, 34, 36]` |
| Auxiliary layers reaching draft projection | 5: `[2, 10, 18, 26, 34]` | 5 (on small run) | 4: `[2, 10, 18, 26]` | 5: `[2, 10, 18, 26, 34]` |
| Hidden-state workflow | On-the-fly or offline | On-the-fly | Offline (`--on-missing raise`) | Offline vLLM extraction to `/tmp`, mirrored to NFS |
| Checkpoint | — | `artifacts/training/dflash-qwen3-8b-full` | `artifacts/training/dflash-qwen3-8b-500` | `/workspace/vast-teal-stoat/dflash-qwen3-8b-long-583/2` |

### Why Run B used four feature layers — and how Run C fixed it

Each saved Run B tensor had shape `(sequence_length, 5, 4096)`. This Speculators build reserves and drops the final verifier state slot before the draft projection, leaving Run B with only four feature layers (\(4 \times 4096 = 16384\)) instead of the five-layer projection width (\(5 \times 4096 = 20480\)).

Following the six-slot extraction contract, Run C extracted six layer IDs — `[2, 10, 18, 26, 34, 36]` — via vLLM's `extract_hidden_states` mode, allowing all five intended auxiliary layers `[2, 10, 18, 26, 34]` to feed the draft projection. At serving time, vLLM confirms this contract in startup logs:
