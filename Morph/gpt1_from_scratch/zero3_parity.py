"""Compare DDP and ZeRO-3 on identical inputs, plus checkpoint re-sharding.

Run under torchrun:

    torchrun --standalone --nproc-per-node=1 zero3_parity.py --preset smoke --device cpu
    torchrun --standalone --nproc-per-node=2 zero3_parity.py --preset smoke --device cpu
    torchrun --standalone --nproc-per-node=3 zero3_parity.py --preset smoke --device cpu

The standard run builds the same model once per mode, feeds the same per-rank
batch, runs the same optimizer steps, and compares losses, gradient norms, and
full parameters. It also runs a one-backward gradient probe that isolates the
tied token-embedding gradient.

``--save`` writes a consolidated checkpoint (full weights plus full Adam
moments). ``--load`` loads that checkpoint into a fresh engine and verifies
that every local shard, including padded tails, matches the full tensors. This
is the cross-world-size resume check: a checkpoint saved with two ranks can be
verified with one or three ranks, and vice versa.
"""

import argparse
import gc
import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import getConfig, listPresets
from distributed import cleanupDistributed, isMainProcess, setupDistributed
from model import buildGpt1, countParameters
from zero1_parity import buildSyntheticBatch, maxDifference, setSeed
from zero2_parity import runPlainAccum
from zero3 import Zero3Engine


def runDdpGradientProbe(config, inputs, labels, device, worldSize):
    """One backward through DDP/plain Adam, returning the averaged gradient."""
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

    _, loss = model(inputs, labels)
    loss.backward()
    gradients = torch.cat(
        [parameter.grad.detach().reshape(-1) for parameter in model.parameters()]
    ).float().cpu()

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return gradients


def runZero3GradientProbe(config, inputs, labels, device, worldSize):
    """One backward through ZeRO-3, returning the averaged gradient."""
    setSeed(config["seed"])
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

    _, loss = model(inputs, labels)
    loss.backward()
    engine.reduceGradients()
    gradients = engine.fullGradientVector().float().cpu()

    del engine, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return gradients


def verifyLoadedState(engine, checkpoint):
    """Check that every loaded shard matches the consolidated checkpoint.

    Returns the maximum absolute difference across the model shards, the Adam
    moment shards, and the reconstructed full parameter vector. All ranks must
    call this because ``fullParameterVector`` is collective.
    """
    modelState = checkpoint["modelState"]
    optimizerState = checkpoint["optimizerState"]
    device = engine.device

    localModelDifference = 0.0
    localMomentDifference = 0.0
    for info in engine.shardedInfos:
        fullWeight = modelState[info.name].detach().reshape(-1).to(device)
        start = engine.rank * info.chunkSize
        end = min(start + info.chunkSize, info.fullNumel)
        actual = info.parameter.detach().reshape(-1)
        if end > start:
            localModelDifference = max(
                localModelDifference,
                (actual[:end - start] - fullWeight[start:end])
                .abs()
                .max()
                .item(),
            )
        if info.chunkSize > end - start:
            localModelDifference = max(
                localModelDifference,
                actual[end - start:].abs().max().item(),
            )

        fullExpAvg = optimizerState["expAvg"][info.name].detach().reshape(-1).to(device)
        fullExpAvgSq = (
            optimizerState["expAvgSq"][info.name].detach().reshape(-1).to(device)
        )
        if end > start:
            localMomentDifference = max(
                localMomentDifference,
                (engine.expAvg[info.name][:end - start] - fullExpAvg[start:end])
                .abs()
                .max()
                .item(),
                (engine.expAvgSq[info.name][:end - start] - fullExpAvgSq[start:end])
                .abs()
                .max()
                .item(),
            )
        if info.chunkSize > end - start:
            localMomentDifference = max(
                localMomentDifference,
                engine.expAvg[info.name][end - start:].abs().max().item(),
                engine.expAvgSq[info.name][end - start:].abs().max().item(),
            )

    for info in engine.replicatedInfos:
        localModelDifference = max(
            localModelDifference,
            (
                info.parameter.detach().reshape(-1)
                - modelState[info.name].detach().reshape(-1).to(device)
            )
            .abs()
            .max()
            .item(),
        )
        localMomentDifference = max(
            localMomentDifference,
            (engine.expAvg[info.name] - optimizerState["expAvg"][info.name].to(device))
            .abs()
            .max()
            .item(),
            (
                engine.expAvgSq[info.name]
                - optimizerState["expAvgSq"][info.name].to(device)
            )
            .abs()
            .max()
            .item(),
        )

    fullModelVector = torch.cat(
        [
            modelState[name].detach().reshape(-1)
            for name in engine.parameterNames
        ]
    )
    fullParameterDifference = (
        engine.fullParameterVector() - fullModelVector
    ).abs().max().item()

    difference = torch.tensor(
        [localModelDifference, localMomentDifference, fullParameterDifference],
        dtype=torch.float64,
        device=engine.device,
    )
    if engine.worldSize > 1:
        dist.all_reduce(difference, op=dist.ReduceOp.MAX)

    return {
        "modelShardMaxDifference": difference[0].item(),
        "momentShardMaxDifference": difference[1].item(),
        "fullParameterMaxDifference": difference[2].item(),
        "savedWorldSize": optimizerState.get("worldSize"),
        "savedStep": int(optimizerState.get("step", 0)),
        "loadedStep": engine.stepCount,
    }


def runZero3(
    config,
    inputs,
    labels,
    device,
    worldSize,
    steps,
    accumulationSteps=1,
    loadPath=None,
    savePath=None,
):
    setSeed(config["seed"])
    model = buildGpt1(config, config["vocabSize"]).to(device)
    model.train()

    engine = Zero3Engine(
        model,
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
        eps=config["eps"],
        weightDecay=config["weightDecay"],
        distributed=worldSize > 1,
        accumulationSteps=accumulationSteps,
    )

    reshard = None
    if loadPath is not None:
        checkpoint = torch.load(
            loadPath,
            map_location="cpu",
            weights_only=True,
        )
        engine.loadModelStateDict(checkpoint["modelState"])
        engine.loadStateDict(checkpoint["optimizerState"])
        reshard = verifyLoadedState(engine, checkpoint)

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
        engine.reduceGradients()
        gradientNorm = engine.clipGradNorm(config["gradClip"])
        engine.step()
        losses.append(stepLoss / accumulationSteps)
        gradientNorms.append(float(gradientNorm))

    parameters = engine.fullParameterVector()
    optimizerState = engine.consolidatedStateDict()
    modelState = engine.consolidatedModelStateDict()

    savedPath = None
    if savePath is not None and engine.rank == 0:
        outputPath = Path(savePath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        temporaryPath = Path(str(outputPath) + ".tmp")
        torch.save(
            {
                "modelState": modelState,
                "optimizerState": optimizerState,
                "losses": losses,
                "gradientNorms": gradientNorms,
                "globalStep": engine.stepCount,
            },
            temporaryPath,
        )
        temporaryPath.replace(outputPath)
        savedPath = str(outputPath)

    summary = {
        "losses": losses,
        "gradientNorms": gradientNorms,
        "parameters": parameters,
        "step": engine.stepCount,
        "worldSize": engine.worldSize,
        "shardNumel": engine.shardNumel,
        "shardedFullNumel": engine.shardedFullNumel,
        "replicatedNumel": engine.replicatedNumel,
        "paddingNumel": engine.paddingNumel,
        "shardedTensorCount": len(engine.shardedInfos),
        "replicatedTensorCount": len(engine.replicatedInfos),
        "reshard": reshard,
        "savedPath": savedPath,
    }

    del engine, model, optimizerState, modelState
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def relativeDifference(left, right):
    difference = left - right
    return (
        torch.linalg.vector_norm(difference)
        / max(torch.linalg.vector_norm(left).item(), 1e-12)
    ).item()


def parseArgs():
    parser = argparse.ArgumentParser(
        description="Compare DDP and ZeRO-3 on identical GPT-1 inputs"
    )
    parser.add_argument("--preset", choices=listPresets(), default="smoke")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--skip-reference",
        action="store_true",
        help="Run only ZeRO-3 (used when creating a checkpoint to re-shard).",
    )
    parser.add_argument(
        "--skip-gradient-probe",
        action="store_true",
        help="Skip the extra one-backward tied-embedding gradient check.",
    )
    parser.add_argument("--load", default=None)
    parser.add_argument("--save", default=None)
    return parser.parse_args()


def runParity(args):
    device, rank, worldSize = setupDistributed(args.device)
    config = getConfig(args.preset)

    seqLen = min(args.seq_len, config["contextLen"])
    if seqLen <= 0:
        raise ValueError("seqLen must be positive")
    if args.micro_batch_size <= 0:
        raise ValueError("microBatchSize must be positive")
    if args.steps < 0:
        raise ValueError("steps must be non-negative")
    if args.accumulation_steps <= 0:
        raise ValueError("accumulationSteps must be positive")
    if args.accumulation_steps > 1 and worldSize > 1:
        raise ValueError(
            "The accumulation parity check is single-process only; "
            "the plain reference does not implement data parallelism."
        )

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
            f"steps: {args.steps} | accumulation: {args.accumulation_steps}"
        )

    zero3Result = runZero3(
        config,
        inputs,
        labels,
        device,
        worldSize,
        args.steps,
        accumulationSteps=args.accumulation_steps,
        loadPath=args.load,
        savePath=args.save,
    )

    gradientProbe = None
    lossDifference = None
    gradientNormRelative = None
    parameterDifference = None
    parameterRelativeL2 = None
    referenceLosses = None
    referenceNorms = None
    referenceParameters = None
    if args.load is not None:
        referenceName = "loaded-checkpoint"
        reshard = zero3Result["reshard"] or {}
        passed = all(
            reshard.get(key, float("inf")) <= args.tolerance
            for key in (
                "modelShardMaxDifference",
                "momentShardMaxDifference",
                "fullParameterMaxDifference",
            )
        )
    else:
        if args.accumulation_steps > 1:
            referenceLosses, referenceNorms, referenceParameters = runPlainAccum(
                config,
                inputs,
                labels,
                device,
                args.steps,
                args.accumulation_steps,
            )
            referenceName = "plainAccum"
        elif args.skip_reference:
            referenceLosses = referenceNorms = referenceParameters = None
            referenceName = "none"
        else:
            from zero1_parity import runDdp

            referenceLosses, referenceNorms, referenceParameters = runDdp(
                config,
                inputs,
                labels,
                device,
                worldSize,
                args.steps,
            )
            referenceName = "ddp"

        if not args.skip_gradient_probe:
            ddpGradients = runDdpGradientProbe(
                config,
                inputs,
                labels,
                device,
                worldSize,
            )
            zero3Gradients = runZero3GradientProbe(
                config,
                inputs,
                labels,
                device,
                worldSize,
            )
            gradientDifference = (
                ddpGradients - zero3Gradients
            ).abs().max().item()
            gradientScale = max(
                torch.linalg.vector_norm(ddpGradients).item(),
                1e-12,
            )
            tiedOffset = 0
            for parameterName, parameter in buildGpt1(
                config, config["vocabSize"]
            ).named_parameters():
                if parameterName == "tokenEmbedding.weight":
                    break
                tiedOffset += parameter.numel()
            tiedNumel = config["vocabSize"] * config["dModel"]
            tiedDifference = (
                ddpGradients[tiedOffset:tiedOffset + tiedNumel]
                - zero3Gradients[tiedOffset:tiedOffset + tiedNumel]
            ).abs().max().item()
            gradientProbe = {
                "maxGradientDifference": gradientDifference,
                "gradientRelativeDifference": gradientDifference / gradientScale,
                "tiedEmbeddingGradientMaxDifference": tiedDifference,
            }

        if referenceParameters is None:
            passed = True
            lossDifference = None
            gradientNormRelative = None
            parameterRelativeL2 = None
            parameterDifference = None
        else:
            if referenceParameters.shape != zero3Result["parameters"].shape:
                raise RuntimeError(
                    "Parameter vector shapes differ: "
                    f"{tuple(referenceParameters.shape)} vs "
                    f"{tuple(zero3Result['parameters'].shape)}"
                )
            lossDifference = maxDifference(
                referenceLosses,
                zero3Result["losses"],
            )
            gradientNormDifference = maxDifference(
                referenceNorms,
                zero3Result["gradientNorms"],
            )
            gradientNormScale = max(
                [abs(value) for value in referenceNorms] + [1e-12]
            )
            gradientNormRelative = gradientNormDifference / gradientNormScale
            parameterRelativeL2 = relativeDifference(
                referenceParameters,
                zero3Result["parameters"],
            )
            parameterDifference = (
                referenceParameters - zero3Result["parameters"]
            ).abs().max().item()
            passed = (
                lossDifference <= args.tolerance
                and gradientNormRelative <= args.tolerance
                and parameterRelativeL2 <= args.tolerance
            )
            if gradientProbe is not None:
                passed = passed and (
                    gradientProbe["gradientRelativeDifference"]
                    <= args.tolerance
                )

    result = {
        "preset": args.preset,
        "worldSize": worldSize,
        "device": str(device),
        "steps": args.steps,
        "microBatchSize": args.micro_batch_size,
        "seqLen": seqLen,
        "accumulationSteps": args.accumulation_steps,
        "parameters": parameterCount,
        "reference": referenceName,
        "referenceLosses": referenceLosses,
        "zero3Losses": zero3Result["losses"],
        "referenceGradientNorms": referenceNorms,
        "zero3GradientNorms": zero3Result["gradientNorms"],
        "maxLossDifference": lossDifference,
        "gradientNormRelativeDifference": gradientNormRelative,
        "maxParameterDifference": parameterDifference,
        "parameterRelativeL2Difference": parameterRelativeL2,
        "gradientProbe": gradientProbe,
        "reshard": zero3Result["reshard"],
        "savedPath": zero3Result["savedPath"],
        "shardNumel": zero3Result["shardNumel"],
        "shardedFullNumel": zero3Result["shardedFullNumel"],
        "replicatedNumel": zero3Result["replicatedNumel"],
        "paddingNumel": zero3Result["paddingNumel"],
        "shardedTensorCount": zero3Result["shardedTensorCount"],
        "replicatedTensorCount": zero3Result["replicatedTensorCount"],
        "tolerance": args.tolerance,
        "passed": passed,
    }

    if isMainProcess():
        if zero3Result["reshard"] is not None:
            print(
                "Re-shard check | model: "
                f"{zero3Result['reshard']['modelShardMaxDifference']:.3e} | "
                "moments: "
                f"{zero3Result['reshard']['momentShardMaxDifference']:.3e} | "
                "full parameters: "
                f"{zero3Result['reshard']['fullParameterMaxDifference']:.3e}"
            )
        if referenceName not in ("loaded-checkpoint", "none"):
            print(
                f"Reference: {referenceName} | "
                f"max loss difference: {lossDifference:.3e} | "
                f"grad-norm relative difference: {gradientNormRelative:.3e} | "
                f"parameter relative L2 difference: {parameterRelativeL2:.3e}"
            )
            if gradientProbe is not None:
                print(
                    "One-backward gradient probe | relative difference: "
                    f"{gradientProbe['gradientRelativeDifference']:.3e} | "
                    "tied embedding max difference: "
                    f"{gradientProbe['tiedEmbeddingGradientMaxDifference']:.3e}"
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
