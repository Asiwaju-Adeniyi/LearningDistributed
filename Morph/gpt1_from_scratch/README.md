# GPT-1 from Scratch

Paper: **Improving Language Understanding by Generative Pre-Training**
Radford, Narasimhan, Salimans, Sutskever (2018)
https://arxiv.org/abs/1801.06146

## Notes

### Architecture

### Tokenizer

### Data

### Pretraining

`torchrun` starts one process per GPU. `distributed.py` initializes NCCL and selects `LOCAL_RANK`; `DistributedSampler` gives each rank a disjoint shard and reshuffles it every epoch. DDP all-reduces gradients during the final micro-batch backward, while earlier micro-batches use `no_sync` to avoid redundant communication. Rank 0 logs, validates, samples, and writes checkpoints; barriers keep the other ranks from starting the next step early. DDP replicates the model, gradients, and Adam state on every GPU; only the data is sharded.

`--zero1` replaces DDP with a true ZeRO-1 engine (`zero1.py`). Parameters and gradients stay replicated, but Adam's `exp_avg` and `exp_avg_sq` are flattened into one buffer and partitioned across ranks. Each step reduce-scatters gradients, applies Adam to the owned slice, then all-gathers the updated parameters. Communication volume matches DDP's all-reduce, while optimizer memory drops from `2Ψ` to `2Ψ/N`: at 8 GPUs the 116M-parameter model saves about 0.81 GB of Adam state per GPU. The engine is FP32-only. ZeRO-1 checkpoints store the consolidated optimizer state and can resume at a different world size; resuming across DDP and ZeRO-1 transfers weights only and restarts Adam moments. `zero1_parity.py` compares the two paths on identical inputs.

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

GPT-1 116M on TinyStories (40k BPE, 462M train tokens), FP32, `T=512`, on Modal B200s. The full run uses the paper optimizer: Adam, lr `2.5e-4`, 2,000-step warmup, cosine decay, grad clip `1.0`, weight decay `0.01`. Per-GPU batch 8 with no gradient accumulation gives a global batch of 64 sequences (32,768 tokens).

| Run | GPUs | Global batch | Steps | Final val loss | Steady step | Steady tokens/s | Peak alloc/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Throughput check | 1 | 8 | 100 | 5.299* | 82.99 ms | 49,358 | 11.75 GB |
| Full epoch | 8 | 64 | 14,108 | 4.454 | 88.70 ms | 369,411 | 12.22 GB |

The full epoch ran at 369,411 tok/s, 7.48× the separate one-GPU reference (93.5% of linear); DDP adds 6.9% to step time. End-to-end throughput including validation and checkpointing is 359,985 tok/s, and the training loop took 21.4 minutes. Best validation loss was 4.438 (final perplexity 85.99). The checkpoint is `weights/full/gpt1_step_0014108.pt` in the `gpt1-training` Modal volume.

### Distributed scaling

Short 50–100 step benchmarks on the same data, `B=8`, `A=1`, no activation checkpointing. The matched one-GPU baseline is the sweep's `B=8` run; the full epoch used its own reference run.

| GPUs | Global batch | Steady step | Steady tokens/s | Speedup | Linear | Peak alloc/GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 84.86 ms | 48,270 | 1.00× | 100% | 11.75 GB |
| 2 | 16 | 87.44 ms | 93,691 | 1.94× | 97.0% | 12.22 GB |
| 4 | 32 | 88.71 ms | 184,697 | 3.83× | 95.7% | 12.22 GB |
| 8 | 64 | 89.48 ms | 366,187 | 7.59× | 94.8% | 12.22 GB |

At a fixed global batch of 64, accumulation trades speed for memory: `B=8/A=1` reaches 366,187 tok/s at 12.22 GB/GPU, `B=4/A=2` 332,802 tok/s at 7.50 GB, `B=2/A=4` 227,979 tok/s at 4.95 GB, and `B=1/A=8` 126,907 tok/s at 3.66 GB. One GPU doing the same 64-sequence optimizer math (`B=8/A=8`) reaches 50,095 tok/s, so the node is 7.31× faster at equal global batch. The full 465 MB gradient all-reduce and the micro-batch sweep are visualized in [`profiler_logs/ddp/explainer.html`](profiler_logs/ddp/explainer.html); regenerate it with `python profiling/explain_ddp.py`.

### ZeRO-1

20-step runs on the same `B200:8` allocation, `B=8`, `A=1`, global batch 64, with checkpointing disabled so peak memory measures training only. DDP and ZeRO-1 start from the same seed and model initialization.

| Run | Final loss | Peak alloc/GPU | Peak reserved/GPU | Steady step | Steady tokens/s |
|---|---:|---:|---:|---:|---:|
| DDP | 7.8986 | 12.22 GB | 12.77 GB | 87.58 ms | 374,144 |
| ZeRO-1 | 7.8986 | 11.42 GB | 11.75 GB | 81.90 ms | 400,095 |

The two loss trajectories agree to 2.4e-7 max absolute difference across all 20 steps, and the optimizer shard is exactly 14,521,152 parameters (`116,169,216 / 8`). ZeRO-1 lowers peak allocated memory by 0.80 GB/GPU and peak reserved memory by 1.03 GB/GPU, matching the 0.81 GB of Adam moments that move off each GPU. Steady-state throughput was 6.9% higher for ZeRO-1 in this back-to-back run; total wall time is not comparable because the first run paid the one-time CUDA initialization. A separate 2×B200 NCCL parity check reports a 4.8e-7 max loss difference, 1.0e-7 relative gradient-norm difference, and 5.2e-6 relative parameter L2 difference over 5 steps. Raw results: [`profiler_logs/zero1/zero1_benchmark.json`](profiler_logs/zero1/zero1_benchmark.json) and [`profiler_logs/zero1/zero1_parity.json`](profiler_logs/zero1/zero1_parity.json).

\*The single-GPU row uses a 100-step schedule with a 10-step warmup, so its loss is not comparable to the full epoch.

Validation uses a fixed sample of 20 batches × 16 sequences, not the full 4.6M-token validation split. This is one epoch on TinyStories, about 4 tokens per parameter, not a reproduction of the paper's 100-epoch BooksCorpus schedule.

    # Prepare TinyStories once
    modal run modal_train.py --mode prepare

    # Full 8× B200 epoch on DDP
    modal run modal_train.py --mode full

    # Same run with ZeRO-1 (same flags)
    modal run modal_train.py --mode zero1full

    # Continue the DDP checkpoint under ZeRO-1 (weights only; Adam restarts)
    modal run modal_train.py --mode zero1full --epochs 2 \
      --resume /training/weights/full/gpt1_step_0014108.pt

    # 20-step DDP-vs-ZeRO-1 benchmark: loss, memory, tokens/s
    modal run modal_train.py --mode zero1bench

    # 2× B200 NCCL parity check for the ZeRO-1 engine
    modal run modal_train.py --mode zero1parity

    # Fetch the summary and final checkpoint
    modal volume get gpt1-training weights/full/run_summary.json .
    modal volume get gpt1-training weights/full/gpt1_step_0014108.pt .

## Open Questions

- 
