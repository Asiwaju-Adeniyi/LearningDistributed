"""Compare DDP, ZeRO-1, and ZeRO-2 on identical inputs and seeds.

Run under torchrun:

    torchrun --standalone --nproc-per-node=1 zero2_parity.py --preset smoke --device cpu
    torchrun --standalone --nproc-per-node=2 zero2_parity.py --preset smoke --device cpu

The script builds the same model once per mode, feeds the same per-rank
synthetic batch, runs the same number of optimizer steps, and compares losses,
gradient norms, and final parameters. It is the guard against bucket layout,
padding, tied-weight hook timing, and accumulation bugs in the ZeRO-2 engine.
"""

import argparse
import gc
import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.optim import Adam

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import getConfig, listPresets
from distributed import cleanupDistributed, isMainProcess, setupDistributed
from model import buildGpt1, countParameters
from zero1 import Zero1Engine
from zero1_parity import (
    buildSyntheticBatch,
    maxDifference,
    runDdp,
    runZero1,
    setSeed,
)
from zero2 import Zero2Engine


def runZero2(
    config,
    inputs,
    labels,
    device,
    worldSize,
    steps,
    accumulationSteps=1,
    bucketSizeBytes=1024 * 1024,
):
    setSeed(config["seed"])
    model = buildGpt1(config, config["vocabSize"]).to(device)
    model.train()

    engine = Zero2Engine(
        model,
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
        eps=config["eps"],
        weightDecay=config["weightDecay"],
        distributed=worldSize > 1,
        bucketSizeBytes=bucketSizeBytes,
        accumulationSteps=accumulationSteps,
    )

    losses = []
    gradientNorms = []
    for _ in range(steps):
        engine.zeroGrad()
        stepLoss = 0.0
        for microStep in range(accumulationSteps):
            engine.beginMicroStep(microStep)
            _, loss = model(inputs, labels)
            (loss / accumulationSteps).backward()
            stepLoss += loss.detach().item()
        engine.reduceScatterGradients()
        gradientNorm = engine.clipGradNorm(config["gradClip"])
        engine.step()
        losses.append(stepLoss / accumulationSteps)
        gradientNorms.append(float(gradientNorm))

    parameters = torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    ).float().cpu()

    del engine, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return losses, gradientNorms, parameters


def runPlainAccum(
    config,
    inputs,
    labels,
    device,
    steps,
    accumulationSteps,
):
    """Plain Adam reference with gradient accumulation and no data parallelism."""
    from torch.nn.utils import clip_grad_norm_

    setSeed(config["seed"])
    model = buildGpt1(config, config["vocabSize"]).to(device)
    model.train()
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
        stepLoss = 0.0
        for _ in range(accumulationSteps):
            _, loss = model(inputs, labels)
            (loss / accumulationSteps).backward()
            stepLoss += loss.detach().item()
        gradientNorm = clip_grad_norm_(model.parameters(), config["gradClip"])
        optimizer.step()
        losses.append(stepLoss / accumulationSteps)
        gradientNorms.append(float(gradientNorm))

    parameters = torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    ).float().cpu()

    del optimizer, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return losses, gradientNorms, parameters


def relativeParameterDifference(left, right):
    difference = left - right
    return (
        torch.linalg.vector_norm(difference)
        / max(torch.linalg.vector_norm(left).item(), 1e-12)
    ).item()


def parseArgs():
    parser = argparse.ArgumentParser(
        description="Compare DDP, ZeRO-1, and ZeRO-2 on identical GPT-1 inputs"
    )
    parser.add_argument("--preset", choices=listPresets(), default="smoke")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--bucket-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--skip-zero1",
        action="store_true",
        help="Skip the ZeRO-1 run (useful for accumulation checks).",
    )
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
    if args.accumulation_steps <= 0:
        raise ValueError("accumulationSteps must be positive")
    if args.bucket_bytes <= 0:
        raise ValueError("bucketBytes must be positive")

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
            f"steps: {args.steps} | accumulation: {args.accumulation_steps} | "
            f"bucket bytes: {args.bucket_bytes:,}"
        )

    # With A > 1 the DDP/ZeRO-1 reference runs do not model accumulation, so
    # compare against a plain single-process Adam reference instead. On one
    # rank that reference is exactly the same arithmetic.
    if args.accumulation_steps > 1:
        if worldSize > 1:
            raise ValueError(
                "The accumulation parity check is single-process only; "
                "the plain reference does not implement data parallelism."
            )
        referenceLosses, referenceNorms, referenceParameters = runPlainAccum(
            config,
            inputs,
            labels,
            device,
            args.steps,
            args.accumulation_steps,
        )
        referenceName = "plainAccum"
        ddpLosses = ddpNorms = ddpParameters = None
        zero1Losses = zero1Norms = zero1Parameters = None
    else:
        ddpLosses, ddpNorms, ddpParameters = runDdp(
            config,
            inputs,
            labels,
            device,
            worldSize,
            args.steps,
        )
        if args.skip_zero1:
            zero1Losses = zero1Norms = zero1Parameters = None
        else:
            zero1Losses, zero1Norms, zero1Parameters = runZero1(
                config,
                inputs,
                labels,
                device,
                worldSize,
                args.steps,
            )
        referenceLosses = ddpLosses
        referenceNorms = ddpNorms
        referenceParameters = ddpParameters
        referenceName = "ddp"

    zero2Losses, zero2Norms, zero2Parameters = runZero2(
        config,
        inputs,
        labels,
        device,
        worldSize,
        args.steps,
        accumulationSteps=args.accumulation_steps,
        bucketSizeBytes=args.bucket_bytes,
    )

    if referenceParameters.shape != zero2Parameters.shape:
        raise RuntimeError(
            "Parameter vector shapes differ: "
            f"{tuple(referenceParameters.shape)} vs "
            f"{tuple(zero2Parameters.shape)}"
        )

    lossDifference = maxDifference(referenceLosses, zero2Losses)
    gradientNormDifference = maxDifference(referenceNorms, zero2Norms)
    gradientNormScale = max(
        [abs(value) for value in referenceNorms] + [1e-12]
    )
    gradientNormRelative = gradientNormDifference / gradientNormScale
    parameterRelativeL2 = relativeParameterDifference(
        referenceParameters,
        zero2Parameters,
    )
    parameterDifference = (
        referenceParameters - zero2Parameters
    ).abs().max().item()

    zero1LossDifference = None
    zero1GradientNormRelative = None
    zero1ParameterRelativeL2 = None
    if zero1Parameters is not None:
        zero1LossDifference = maxDifference(zero1Losses, zero2Losses)
        zero1GradientNormDifference = maxDifference(zero1Norms, zero2Norms)
        zero1GradientNormScale = max(
            [abs(value) for value in zero1Norms] + [1e-12]
        )
        zero1GradientNormRelative = (
            zero1GradientNormDifference / zero1GradientNormScale
        )
        zero1ParameterRelativeL2 = relativeParameterDifference(
            zero1Parameters,
            zero2Parameters,
        )

    passed = (
        lossDifference <= args.tolerance
        and gradientNormRelative <= args.tolerance
        and parameterRelativeL2 <= args.tolerance
        and (
            zero1LossDifference is None
            or (
                zero1LossDifference <= args.tolerance
                and zero1GradientNormRelative <= args.tolerance
                and zero1ParameterRelativeL2 <= args.tolerance
            )
        )
    )

    result = {
        "preset": args.preset,
        "worldSize": worldSize,
        "device": str(device),
        "steps": args.steps,
        "microBatchSize": args.micro_batch_size,
        "seqLen": seqLen,
        "accumulationSteps": args.accumulation_steps,
        "bucketBytes": args.bucket_bytes,
        "parameters": parameterCount,
        "reference": referenceName,
        "referenceLosses": referenceLosses,
        "zero2Losses": zero2Losses,
        "referenceGradientNorms": referenceNorms,
        "zero2GradientNorms": zero2Norms,
        "maxLossDifference": lossDifference,
        "maxGradientNormDifference": gradientNormDifference,
        "gradientNormRelativeDifference": gradientNormRelative,
        "maxParameterDifference": parameterDifference,
        "parameterRelativeL2Difference": parameterRelativeL2,
        "zero1MaxLossDifference": zero1LossDifference,
        "zero1GradientNormRelativeDifference": zero1GradientNormRelative,
        "zero1ParameterRelativeL2Difference": zero1ParameterRelativeL2,
        "tolerance": args.tolerance,
        "passed": passed,
    }

    if isMainProcess():
        print(
            f"Reference: {referenceName} | "
            f"max loss difference: {lossDifference:.3e} | "
            f"grad-norm relative difference: {gradientNormRelative:.3e} | "
            f"parameter relative L2 difference: {parameterRelativeL2:.3e}"
        )
        if zero1Parameters is not None:
            print(
                "ZeRO-1 vs ZeRO-2 | "
                f"max loss difference: {zero1LossDifference:.3e} | "
                f"grad-norm relative difference: "
                f"{zero1GradientNormRelative:.3e} | "
                f"parameter relative L2 difference: "
                f"{zero1ParameterRelativeL2:.3e}"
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
