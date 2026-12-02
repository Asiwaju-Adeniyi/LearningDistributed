# GPT-1 from Scratch

Paper: **Improving Language Understanding by Generative Pre-Training**
Radford, Narasimhan, Salimans, Sutskever (2018)
https://arxiv.org/abs/1801.06146

## Notes

### Architecture

### Tokenizer

### Data

### Pretraining

### Generation

## Implementation Checklist

- [ ] BPE tokenizer
- [ ] TinyStories data pipeline
- [ ] Token embeddings
- [ ] Learned position embeddings
- [ ] Layer normalization
- [ ] Causal self-attention
- [ ] Feed-forward block
- [ ] Decoder block
- [ ] Full GPT-1 model
- [ ] Tied input/output embeddings
- [ ] Training loop
- [ ] Validation loss / perplexity
- [ ] Sampling
- [ ] Checkpoint save/resume

## Profiling

GPT-1 116M on TinyStories tokens, FP32, `T=512` unless noted. Steady runs use one warmup step, one profiled step, and three timed steps; the cold baseline profiles the first step. Peak memory is PyTorch allocated memory; Adam state is 0.929 GB. Full sweep: [`profiler_logs/b200/comparison.html`](profiler_logs/b200/comparison.html).

| Run | Step (ms) | Tokens/s | Peak alloc (GB) | Notes |
|---|---:|---:|---:|---|
| Cold baseline, `B=1` | 42.73 | 11,982 | 2.441 | First step; Adam not resident during forward |
| Steady, `B=1` | 38.76 | 13,209 | 2.732 | Realistic training footprint |
| `B=8` | 82.37 | 49,725 | 11.751 | |
| `B=16` | 151.29 | 54,149 | 22.003 | Throughput flattening |
| `B=1, T=2048` | 62.62 | 32,705 | 10.762 | 4.25 MB/token |
| `B=1`, checkpointing | 63.01 | 8,125 | 2.421 | +63% step time |
| `B=8`, checkpointing | 106.41 | 38,494 | 4.240 | +29% step time |
| `B=1, T=2048`, checkpointing | 83.72 | 24,462 | 3.122 | +34% step time |

### Findings

- At `T=512`, raising batch size from 1 to 16 raises throughput 4.1x (13,209 -> 54,149 tok/s) while peak allocated memory grows 8.1x (2.732 -> 22.003 GB). Batch 1 underutilizes the B200.
- Dynamic activation memory is about 2.2 MB/token at `T=512` for every batch size from 1 to 16 (spread 4%). It scales with tokens per step, not with the number of micro-batches.
- At `B=1`, going from `T=512` to `T=2048` raises activation memory per token 1.9x (2.29 -> 4.25 MB/token) and peak allocated memory 3.9x. The attention score/softmax buffers introduce the super-linear term.
- Activation checkpointing cuts peak allocated memory 71% at `B=1, T=2048` and 64% at `B=8, T=512`, for a 34% and 29% step-time cost respectively. At `B=1, T=512` the saving is only 11% for a 63% cost, so it is not worthwhile at small batch.
- The cold baseline peaks at 2.441 GB, below the steady state's 2.732 GB, because Adam state is allocated after backward and is not resident during the first forward pass. Use the steady runs for capacity planning.

CPU baseline for reference: 2,229.03 ms/step, 229.70 tok/s, 2.15 GiB timeline peak, 2.54 GiB RSS. CPU figures are in GiB; B200 figures above are decimal GB.

### Caveats

- The PyTorch profiler's `activation` category is unreliable on B200; it reports about 50 KB while phase probes show roughly 1.1 GB of dynamic memory at `B=1, T=512`. The table uses the probe value.
- Short-sequence timings are noisy because the GPU clocks are still ramping.
- These are one-step measurements on a fixed token fixture, not a convergence run.

### Reproduce

    # CPU baseline
    python profile_step.py --device cpu --variant baseline

    # B200 sweep, for example:
    modal run profile_step.py --variant seq512_b8 --batch-size 8
    modal run profile_step.py --variant seq512_b8_ckpt --batch-size 8 --checkpointing

    # Rebuild the dashboard
    python profiling/compare.py --logs-dir profiler_logs/b200

## Experiments

| Run | Config | Steps | Val loss | Notes |
|---|---|---|---|---|
| — | — | — | — | — |

## Open Questions

- 
