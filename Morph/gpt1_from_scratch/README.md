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

`--zero2` replaces DDP with a true bucketed ZeRO-2 engine (`zero2.py`). Parameters stay replicated, but each parameter's gradient is accumulated directly into a lazily allocated ~32 MiB reverse-order bucket; when the last parameter in a bucket produces its gradient, the bucket is reduce-scattered asynchronously on a second CUDA stream, rank `r` keeps the `r`-th chunk, and the buffer is released. Only the owned `1/N` gradient shard and the owned `1/N` Adam shard stay resident. The tied 30.72M-parameter token embedding forms its own 123 MB bucket. Communication volume matches DDP, but the collectives are smaller and overlap with backward. At 8 GPUs ZeRO-2 keeps about 174 MB of gradient + Adam state per GPU, versus 639 MB for the ZeRO-1 engine (full gradients + reduce-scatter buffer + Adam shard) and 1.39 GB for DDP. ZeRO-2 checkpoints store consolidated moments in natural parameter order, so they can resume at a different world size or bucket size; resuming across DDP/ZeRO-1/ZeRO-2 transfers weights only. `zero2_parity.py` compares all three paths on identical inputs.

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
| Full epoch (DDP) | 8 | 64 | 14,108 | 4.454 | 88.70 ms | 369,411 | 12.22 GB |
| Full epoch (ZeRO-1) | 8 | 64 | 14,108 | 4.453 | 82.48 ms | 397,291 | 11.42 GB |
| Full epoch (ZeRO-2) | 8 | 64 | 14,108 | 4.491 | 84.59 ms | 387,390 | 10.95 GB |

\*The single-GPU row uses a 100-step schedule with a 10-step warmup, so its loss is not comparable to the full epoch.

The DDP full epoch ran at 369,411 tok/s, 7.48× the separate one-GPU reference (93.5% of linear); DDP adds 6.9% to step time. End-to-end throughput including validation and checkpointing is 359,985 tok/s, and the training loop took 21.4 minutes. Best validation loss was 4.438 (final perplexity 85.99). The checkpoint is `weights/full/gpt1_step_0014108.pt` in the `gpt1-training` Modal volume.

The same epoch under ZeRO-1 ran at 397,291 tok/s steady (7.5% faster) and finished in 20.0 minutes, with peak allocation down to 11.42 GB/GPU. Best validation loss was 4.437 and final 4.453 (perplexity 85.91), within 0.001 of DDP at the endpoint. Mid-run validation checkpoints differ by up to 0.068 because the two runs reduce gradients in a different order and training amplifies tiny floating-point differences; the trajectories reconverge as the learning rate anneals. The checkpoint is `weights/full_zero1/gpt1_step_0014108.pt`; see [`profiler_logs/zero1/explainer.html`](profiler_logs/zero1/explainer.html) for the full comparison.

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

**Full epoch.** The 14,108-step run starting from the same seed matched DDP's quality while keeping the memory and throughput gains: final validation loss 4.4533 vs 4.4543 (perplexity 85.91 vs 85.99), best 4.4368 vs 4.4385. Peak allocated memory was 11.417 GB vs 12.216 GB/GPU (0.80 GB saved); peak reserved was 15.678 GB vs 16.704 GB. Steady step time was 82.48 ms vs 88.70 ms, or 397,291 tok/s vs 369,411 tok/s. Validation loss every 1,000 steps tells the honest version of the parity story: the 20-step and 2×GPU checks are bitwise-tight, but over a full epoch the two runs drift apart in the middle (max gap 0.068 at step 2,000, 0.042 at step 7,000) and reconverge to a 0.001 endpoint difference. That is expected: reduce-scatter and all-reduce sum in different orders, and a long training run amplifies 1e-7 differences into visibly different individual checkpoints even when the optimization is statistically the same. The full results, including validation curves and memory breakdowns, are in [`profiler_logs/zero1/explainer.html`](profiler_logs/zero1/explainer.html); the run summary is [`profiler_logs/zero1/full/run_summary.json`](profiler_logs/zero1/full/run_summary.json).

### ZeRO-2

`--zero2` is a true bucketed ZeRO-2 engine (`zero2.py`), not `ZeroRedundancyOptimizer`. Parameters remain replicated; gradients are accumulated into ~32 MiB reverse-order buckets and reduce-scattered as soon as each bucket is complete. Rank `r` keeps the `r`-th chunk of every bucket, the optimizer shard is the concatenation of those chunks, and the bucket buffer is freed. A bounded pending queue (two buckets) keeps transient scratch small. The tied token embedding is isolated in its own 123 MB bucket; its early output-projection gradient waits in autograd scratch until the embedding gradient arrives.

20-step three-way run on the same `B200:8` allocation, `B=8`, `A=1`, global batch 64, checkpointing disabled. All three engines start from the same seed and model initialization.

| Run | Final loss | Peak alloc/GPU | Peak reserved/GPU | Steady step | Steady tokens/s |
|---|---:|---:|---:|---:|---:|
| DDP | 7.8986 | 12.22 GB | 12.77 GB | 89.22 ms | 367,289 |
| ZeRO-1 | 7.8986 | 11.42 GB | 11.75 GB | 82.10 ms | 399,118 |
| ZeRO-2 | 7.8986 | 10.95 GB | 11.28 GB | 85.07 ms | 385,172 |

The DDP and ZeRO-1 rows are from the three-way re-run; their timings differ from the earlier two-way table by about 2%, while memory and loss are unchanged. All three loss trajectories agree to 3.6e-7 max absolute difference across the 20 steps. The optimizer shard is exactly 14,521,152 parameters (`116,169,216 / 8`), and the 13 buckets sum to exactly 116,169,216 elements with zero padding. ZeRO-2 lowers peak allocated memory by 1.26 GB/GPU vs DDP and 0.47 GB vs ZeRO-1. Of that 0.47 GB, 0.41 GB is the replicated 7/8 of the gradient buffer and 0.06 GB is the separate 58 MB reduce-scatter buffer the ZeRO-1 engine keeps; the textbook 0.41 GB understates the engine-level saving. The 20-step step time is 3.6% higher than ZeRO-1 but 4.9% lower than DDP. A separate 2×B200 NCCL parity check reports a 4.8e-7 max loss difference, 1.0e-7 relative gradient-norm difference, and 5.2e-6 relative parameter L2 difference vs DDP; ZeRO-1 vs ZeRO-2 is bitwise identical on the same check. Raw results: [`profiler_logs/zero2/zero2_benchmark.json`](profiler_logs/zero2/zero2_benchmark.json) and [`profiler_logs/zero2/zero2_parity.json`](profiler_logs/zero2/zero2_parity.json).

**Full epoch.** The 14,108-step run finished in 20.45 minutes at 387,390 tok/s steady (84.59 ms/step), with peak allocated memory 10.952 GB and peak reserved 15.213 GB. That is 0.47 GB less allocated memory than ZeRO-1 and 1.26 GB less than DDP, for a 2.6% steady step-time cost vs ZeRO-1 (and 4.9% faster than DDP). The endpoint is 4.4913 validation loss (perplexity 89.24) vs 4.4543 for DDP and 4.4533 for ZeRO-1; best is 4.4424 vs 4.4385 and 4.4368. The best checkpoint is within 0.004, but the endpoint is 0.037 higher (0.8%). The full validation curves show ZeRO-2's largest mid-run gap to DDP is 0.085 at step 2,000, comparable to the 0.068 DDP-vs-ZeRO-1 spread; the endpoint gap is larger than ZeRO-1's 0.001, so the honest summary is the same optimization with a different reduction-order trajectory, not bitwise agreement at 14k steps. The full results, including bucket anatomy, validation curves, and memory breakdowns, are in [`profiler_logs/zero2/explainer.html`](profiler_logs/zero2/explainer.html); the run summary is [`profiler_logs/zero2/full/run_summary.json`](profiler_logs/zero2/full/run_summary.json).

**Checkpointing.** Save is collective: every rank contributes its shard, rank 0 scatters each bucket's chunk back into natural parameter order and writes one consolidated `zero2State` (1.39 GB with weights). Load is local and bucket-layout independent, so a checkpoint saved on 8 GPUs can resume on 2, 4, or 1 with a different `--zero2-bucket-bytes`. Resuming across DDP/ZeRO-1/ZeRO-2 transfers weights only and restarts Adam. The 8×B200 save path, 2→1 and 1→2 world-size changes, and `A=4` accumulation were all exercised.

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

    # Rebuild the ZeRO-1 explainer
    python profiling/explain_zero1.py

    # Same run with ZeRO-2 (same flags)
    modal run modal_train.py --mode zero2full

    # Continue a checkpoint under ZeRO-2 (weights only; Adam restarts)
    modal run modal_train.py --mode zero2full --epochs 2 \
      --resume /training/weights/full_zero1/gpt1_step_0014108.pt

    # 20-step DDP vs ZeRO-1 vs ZeRO-2 benchmark: loss, memory, tokens/s
    modal run modal_train.py --mode zero2bench

    # 2× B200 NCCL parity check for all three engines
    modal run modal_train.py --mode zero2parity

    # Rebuild the ZeRO-2 explainer
    python profiling/explain_zero2.py

    # Fetch the summaries and final checkpoints
    modal volume get gpt1-training weights/full/run_summary.json .
    modal volume get gpt1-training weights/full/gpt1_step_0014108.pt .
    modal volume get gpt1-training weights/full_zero1/run_summary.json .
    modal volume get gpt1-training weights/full_zero1/gpt1_step_0014108.pt .
    modal volume get gpt1-training weights/full_zero2/run_summary.json .
    modal volume get gpt1-training weights/full_zero2/gpt1_step_0014108.pt .

## Open Questions

- 
