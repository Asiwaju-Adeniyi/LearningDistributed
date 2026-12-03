"""Measure NCCL all-reduce latency and bandwidth for DDP-sized gradients."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


DEFAULT_PARAMETER_COUNT = 116_169_216
MIB = 1024 * 1024


def parseArgs():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--parameter-count", type=int, default=DEFAULT_PARAMETER_COUNT)
    return parser.parse_args()


def main():
    args = parseArgs()

    localRank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(localRank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    worldSize = dist.get_world_size()

    gradientBytes = args.parameter_count * 4
    sizes = [1 * MIB, 8 * MIB, 32 * MIB, 128 * MIB, gradientBytes]
    sizes = sorted(set(sizes))

    results = []
    for sizeBytes in sizes:
        elementCount = sizeBytes // 4
        tensor = torch.ones(elementCount, dtype=torch.float32, device="cuda")

        for _ in range(args.warmup):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        dist.barrier()

        startEvent = torch.cuda.Event(enable_timing=True)
        endEvent = torch.cuda.Event(enable_timing=True)
        startEvent.record()
        for _ in range(args.iterations):
            dist.all_reduce(tensor)
        endEvent.record()
        torch.cuda.synchronize()

        meanMs = startEvent.elapsed_time(endEvent) / args.iterations
        algorithmGBps = sizeBytes / (meanMs / 1000.0) / 1e9
        busGBps = (
            2.0 * (worldSize - 1) / worldSize * sizeBytes / (meanMs / 1000.0) / 1e9
        )
        results.append(
            {
                "bytes": sizeBytes,
                "mib": sizeBytes / MIB,
                "meanMs": meanMs,
                "algorithmGBps": algorithmGBps,
                "busGBps": busGBps,
            }
        )

        del tensor
        torch.cuda.empty_cache()
        dist.barrier()

    payload = {
        "worldSize": worldSize,
        "device": torch.cuda.get_device_name(localRank),
        "iterations": args.iterations,
        "warmup": args.warmup,
        "gradientBytes": gradientBytes,
        "results": results,
    }

    if rank == 0:
        text = json.dumps(payload, indent=2)
        if args.output:
            outputPath = Path(args.output)
            outputPath.parent.mkdir(parents=True, exist_ok=True)
            outputPath.write_text(text + "\n")
        print(text)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
