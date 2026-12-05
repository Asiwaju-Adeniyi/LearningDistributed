#!/usr/bin/env python3
"""Profile one ZeRO-3 optimizer step on the full GPT-1 benchmark workload."""

import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import getConfig
from distributed import setupDistributed
from model import buildGpt1
from zero3 import Zero3Engine


def runStep(model, engine, inputs, labels, accumulationSteps=1):
    engine.zeroGrad()
    for microStep in range(accumulationSteps):
        engine.beginMicroStep(microStep)
        _, loss = model(inputs, labels)
        (loss / accumulationSteps).backward()
    engine.reduceGradients()
    engine.clipGradNorm(1.0)
    engine.step()


def main():
    device, rank, worldSize = setupDistributed()
    config = getConfig("gpt1")
    torch.manual_seed(config["seed"])
    model = buildGpt1(config, config["vocabSize"]).to(device)
    model.train()
    engine = Zero3Engine(
        model,
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
        eps=config["eps"],
        weightDecay=config["weightDecay"],
        distributed=worldSize > 1,
        accumulationSteps=1,
    )

    batchSize = 8
    seqLen = config["contextLen"]
    inputs = torch.randint(
        0,
        config["vocabSize"],
        (batchSize, seqLen),
        device=device,
    )
    labels = inputs.clone()

    for _ in range(3):
        runStep(model, engine, inputs, labels)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        runStep(model, engine, inputs, labels)
    end.record()
    torch.cuda.synchronize()
    stepMs = start.elapsed_time(end) / 10

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
    ) as prof:
        for _ in range(3):
            runStep(model, engine, inputs, labels)
        torch.cuda.synchronize()

    events = prof.key_averages()
    totals = {"nccl": 0.0, "gemm": 0.0, "elementwise": 0.0, "other": 0.0}
    for event in events:
        cudaTime = getattr(event, "self_device_time_total", 0.0)
        key = event.key.lower()
        if "nccl" in key or "all_gather" in key or "reduce_scatter" in key:
            totals["nccl"] += cudaTime
        elif "gemm" in key or "linear" in key or "matmul" in key or "aten::mm" in key:
            totals["gemm"] += cudaTime
        elif "elementwise" in key or "copy" in key or "cat" in key:
            totals["elementwise"] += cudaTime
        else:
            totals["other"] += cudaTime

    print(f"rank {rank}/{worldSize} | steady step {stepMs:.3f} ms", flush=True)
    print(
        "CUDA time over 3 profiled steps (ms): "
        + ", ".join(f"{name} {value/1000:.2f}" for name, value in totals.items()),
        flush=True,
    )
    print(
        prof.key_averages().table(
            sort_by="self_cuda_time_total",
            row_limit=30,
        ),
        flush=True,
    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
