"""Compare DDP and ZeRO-1 on identical inputs and seeds.

Run under torchrun:

    torchrun --standalone --nproc-per-node=1 zero1_parity.py --preset smoke
    torchrun --standalone --nproc-per-node=2 zero1_parity.py --preset smoke

The script builds the same model twice (once per mode), feeds the same
per-rank synthetic batch, runs the same number of optimizer steps, and
compares losses, gradient norms, and final parameters. This is the guard
against chunk/padding/tied-weight/averaging bugs in the ZeRO-1 engine.
"""

import argparse
import gc
import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import getConfig, listPresets
from distributed import cleanupDistributed, isMainProcess, setupDistributed
from model import buildGpt1, countParameters
from zero1 import Zero1Engine


def setSeed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def buildSyntheticBatch(config, rank, worldSize, microBatchSize, seqLen, device):
    # A private generator keeps batch generation out of the model/dropout RNG
    # stream, so both modes see exactly the same data and randomness.
    generator = torch.Generator(device="cpu").manual_seed(1234)
    tokens = torch.randint(
        0,
        config["vocabSize"],
        (worldSize * microBatchSize, seqLen + 1),
        generator=generator,
        dtype=torch.long,
    )
    rankTokens = tokens[
        rank * microBatchSize:(rank + 1) * microBatchSize
    ].to(device)
    inputs = rankTokens[:, :-1].contiguous()
    labels = rankTokens[:, 1:].contiguous()
    return inputs, labels


def runDdp(config, inputs, labels, device, worldSize, steps):
    setSeed(config["seed"])
    model = buildGpt1(config, config["vocabSize"]).to(device)
    model.train()

    if worldSize > 1:
        ddpOptions = {}
        if device.type == "cuda":
            ddpOptions = {
                "device_ids": [device.index],
                "output_device": device.index,
            }
        model = DDP(
            model,
            gradient_as_bucket_view=True,
            **ddpOptions,
        )

    optimizer = Adam(
        model.parameters(),
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
        eps=config["eps"],
        weight_decay=config["weightDecay"],
    )

    losses = []
    gradientNorms = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, labels)
        loss.backward()
        gradientNorm = clip_grad_norm_(
            model.parameters(),
            config["gradClip"],
        )
        optimizer.step()
        losses.append(loss.detach().item())
        gradientNorms.append(float(gradientNorm))

    parameters = torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    ).float().cpu()

    del optimizer, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return losses, gradientNorms, parameters


def runZero1(config, inputs, labels, device, worldSize, steps):
    setSeed(config["seed"])
    model = buildGpt1(config, config["vocabSize"]).to(device)
    model.train()

    engine = Zero1Engine(
        model,
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
        eps=config["eps"],
        weightDecay=config["weightDecay"],
        distributed=worldSize > 1,
    )

    losses = []
    gradientNorms = []
    for _ in range(steps):
        engine.zeroGrad()
        _, loss = model(inputs, labels)
        loss.backward()
        engine.reduceScatterGradients()
        gradientNorm = engine.clipGradNorm(config["gradClip"])
        engine.step()
        losses.append(loss.detach().item())
        gradientNorms.append(float(gradientNorm))

    parameters = torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    ).float().cpu()

    del engine, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return losses, gradientNorms, parameters


def maxDifference(left, right):
    leftTensor = torch.tensor(left, dtype=torch.float64)
    rightTensor = torch.tensor(right, dtype=torch.float64)
    return (leftTensor - rightTensor).abs().max().item()


def parseArgs():
    parser = argparse.ArgumentParser(
        description="Compare DDP and ZeRO-1 on identical GPT-1 inputs"
    )
    parser.add_argument("--preset", choices=listPresets(), default="smoke")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    return parser.parse_args()


def runParity(args):
    device, rank, worldSize = setupDistributed(args.device)
    config = getConfig(args.preset)

    seqLen = min(args.seq_len, config["contextLen"])
    if seqLen <= 0:
        raise ValueError("seqLen must be positive")
    if args.micro_batch_size <= 0:
        raise ValueError("microBatchSize must be positive")
    if args.steps <= 0:
        raise ValueError("steps must be positive")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    inputs, labels = buildSyntheticBatch(
        config,
        rank,
        max(worldSize, 1),
        args.micro_batch_size,
        seqLen,
        device,
    )

    parameterCount = countParameters(
        buildGpt1(config, config["vocabSize"])
    )
    if isMainProcess():
        print(f"Preset: {args.preset}")
        print(f"Device: {device} | rank {rank} of {worldSize}")
        print(f"Model parameters: {parameterCount:,}")
        print(
            f"Batch per rank: {args.micro_batch_size} x {seqLen} | "
            f"steps: {args.steps}"
        )

    ddpLosses, ddpNorms, ddpParameters = runDdp(
        config,
        inputs,
        labels,
        device,
        worldSize,
        args.steps,
    )
    zero1Losses, zero1Norms, zero1Parameters = runZero1(
        config,
        inputs,
        labels,
        device,
        worldSize,
        args.steps,
    )

    if ddpParameters.shape != zero1Parameters.shape:
        raise RuntimeError(
            "Parameter vector shapes differ: "
            f"{tuple(ddpParameters.shape)} vs {tuple(zero1Parameters.shape)}"
        )

    lossDifference = maxDifference(ddpLosses, zero1Losses)
    gradientNormDifference = maxDifference(ddpNorms, zero1Norms)
    gradientNormScale = max(
        [abs(value) for value in ddpNorms] + [1e-12]
    )
    gradientNormRelative = gradientNormDifference / gradientNormScale

    parameterDifferenceVector = ddpParameters - zero1Parameters
    parameterDifference = parameterDifferenceVector.abs().max().item()
    parameterScale = ddpParameters.abs().max().item()
    parameterRelativeL2 = (
        torch.linalg.vector_norm(parameterDifferenceVector)
        / max(torch.linalg.vector_norm(ddpParameters).item(), 1e-12)
    ).item()

    # Reduction order differs between DDP's per-parameter buckets and ZeRO-1's
    # flat buffer, so compare overall trajectory rather than bitwise equality.
    passed = (
        lossDifference <= args.tolerance
        and gradientNormRelative <= args.tolerance
        and parameterRelativeL2 <= args.tolerance
    )

    result = {
        "preset": args.preset,
        "worldSize": worldSize,
        "device": str(device),
        "steps": args.steps,
        "microBatchSize": args.micro_batch_size,
        "seqLen": seqLen,
        "parameters": parameterCount,
        "ddpLosses": ddpLosses,
        "zero1Losses": zero1Losses,
        "ddpGradientNorms": ddpNorms,
        "zero1GradientNorms": zero1Norms,
        "maxLossDifference": lossDifference,
        "maxGradientNormDifference": gradientNormDifference,
        "gradientNormRelativeDifference": gradientNormRelative,
        "maxParameterDifference": parameterDifference,
        "parameterScale": parameterScale,
        "parameterRelativeL2Difference": parameterRelativeL2,
        "tolerance": args.tolerance,
        "passed": passed,
    }

    if isMainProcess():
        print(
            f"Max loss difference: {lossDifference:.3e} | "
            f"grad-norm relative difference: {gradientNormRelative:.3e} | "
            f"parameter relative L2 difference: {parameterRelativeL2:.3e} "
            f"(max abs {parameterDifference:.3e}, scale {parameterScale:.3e})"
        )
        print("PASS" if passed else "FAIL")
        if args.output:
            outputPath = Path(args.output)
            outputPath.parent.mkdir(parents=True, exist_ok=True)
            temporaryPath = Path(str(outputPath) + ".tmp")
            temporaryPath.write_text(json.dumps(result, indent=2) + "\n")
            temporaryPath.replace(outputPath)
            print(f"Wrote {outputPath}")
        print(json.dumps(result, indent=2))

    cleanupDistributed()
    if not passed:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    runParity(parseArgs())
