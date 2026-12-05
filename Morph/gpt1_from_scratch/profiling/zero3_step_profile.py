#!/usr/bin/env python3
"""Measure ZeRO-3 collective time on the full GPT-1 benchmark workload.

The engine calls ``zero3._allGatherFlat`` and ``zero3._reduceScatterFlat``
directly. Wrapping those module-level functions with CUDA events measures the
GPU time spent inside each collective without a full PyTorch profiler.
"""

import sys
from pathlib import Path

import torch
import torch.distributed as dist

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import zero3
from config import getConfig
from distributed import setupDistributed
from model import buildGpt1
from zero3 import Zero3Engine


RECORDS = {"gather": [], "scatter": []}


def _timed(original, category):
    def wrapper(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = original(*args, **kwargs)
        end.record()
        RECORDS[category].append((start, end, args[1] if category == "scatter" else args[1]))
        return output

    return wrapper


def installInstrumentation():
    zero3._allGatherFlat = _timed(zero3._allGatherFlat, "gather")
    zero3._reduceScatterFlat = _timed(zero3._reduceScatterFlat, "scatter")


def runStep(model, engine, inputs, labels):
    engine.zeroGrad()
    engine.beginMicroStep(0)
    _, loss = model(inputs, labels)
    loss.backward()
    engine.reduceGradients()
    engine.clipGradNorm(1.0)
    engine.step()


def summarize(name, recordsByStep):
    values = [value for step in recordsByStep for value in step]
    if not values:
        return f"{name}: none"
    values.sort()
    total = sum(values)
    count = len(values)
    p50 = values[count // 2]
    p95 = values[min(count - 1, int(count * 0.95))]
    return (
        f"{name}: {count} calls, {total:.2f} ms total, "
        f"{total/count*1000:.1f} us mean, {p50*1000:.1f} us p50, "
        f"{p95*1000:.1f} us p95"
    )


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
    installInstrumentation()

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

    stepTimes = []
    gatherByStep = []
    scatterByStep = []
    for _ in range(6):
        RECORDS["gather"].clear()
        RECORDS["scatter"].clear()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        runStep(model, engine, inputs, labels)
        end.record()
        torch.cuda.synchronize()
        stepTimes.append(start.elapsed_time(end))
        gatherByStep.append(
            [startEvent.elapsed_time(endEvent) for startEvent, endEvent, _ in RECORDS["gather"]]
        )
        scatterByStep.append(
            [startEvent.elapsed_time(endEvent) for startEvent, endEvent, _ in RECORDS["scatter"]]
        )

    steady = stepTimes[1:]
    if rank == 0:
        print(
            f"rank 0/{worldSize} | steps {', '.join(f'{value:.2f}' for value in stepTimes)} ms",
            flush=True,
        )
        print(f"steady mean {sum(steady)/len(steady):.2f} ms", flush=True)
        print(summarize("all-gather", gatherByStep), flush=True)
        print(summarize("reduce-scatter", scatterByStep), flush=True)
        gatherTotal = sum(sum(step) for step in gatherByStep) / len(gatherByStep)
        scatterTotal = sum(sum(step) for step in scatterByStep) / len(scatterByStep)
        print(
            f"per-step collective time: gather {gatherTotal:.2f} ms, "
            f"scatter {scatterTotal:.2f} ms, "
            f"total {gatherTotal + scatterTotal:.2f} ms of "
            f"{sum(steady)/len(steady):.2f} ms",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
