import argparse
from contextlib import nullcontext
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from tqdm import tqdm

from config import (
    ensureDirectories,
    getConfig,
    getWeightsFilePath,
    listCheckpoints,
    listPresets,
    resolveCheckpointPath,
    validateConfig,
)
from dataset import getDataLoaders
from distributed import (
    barrier,
    cleanupDistributed,
    isMainProcess,
    meanAcrossRanks,
    setupDistributed,
    unwrapModel,
)
from model import buildGpt1, countParameters, estimateParameterCount
from tokenizer import getTokenId, loadTokenizer


def log(message):
    if isMainProcess():
        print(message)


def setSeed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def getLearningRate(step: int, config, totalSteps: int):
    warmupSteps = config["warmupSteps"]
    maxLearningRate = config["lr"]

    if warmupSteps > 0 and step < warmupSteps:
        return maxLearningRate * (step + 1) / warmupSteps

    decaySteps = max(1, totalSteps - warmupSteps)
    progress = min(1.0, max(0.0, (step - warmupSteps) / decaySteps))
    return maxLearningRate * 0.5 * (1.0 + math.cos(math.pi * progress))


def setLearningRate(optimizer, learningRate: float):
    for parameterGroup in optimizer.param_groups:
        parameterGroup["lr"] = learningRate


def saveCheckpoint(model, optimizer, config, epoch: int, globalStep: int):
    modelFilename = Path(getWeightsFilePath(config, globalStep))
    modelFilename.parent.mkdir(parents=True, exist_ok=True)
    temporaryFilename = Path(str(modelFilename) + ".tmp")

    torch.save(
        {
            "epoch": epoch,
            "globalStep": globalStep,
            "modelStateDict": unwrapModel(model).state_dict(),
            "optimizerStateDict": optimizer.state_dict(),
            "config": config,
        },
        temporaryFilename,
    )
    temporaryFilename.replace(modelFilename)
    log(f"Saved checkpoint {modelFilename}")


def pruneCheckpoints(config):
    checkpoints = listCheckpoints(config)
    keepCount = max(1, config["keepCheckpoints"])

    for oldCheckpoint in checkpoints[:-keepCount]:
        oldCheckpoint.unlink()
        log(f"Removed old checkpoint {oldCheckpoint}")


def loadCheckpoint(model, optimizer, config, device):
    preload = config.get("preload")
    if preload is None:
        return 0, 0

    modelFilename = resolveCheckpointPath(config, preload)
    log(f"Loading checkpoint {modelFilename}")
    checkpoint = torch.load(modelFilename, map_location=device, weights_only=True)

    unwrapModel(model).load_state_dict(checkpoint["modelStateDict"])
    optimizer.load_state_dict(checkpoint["optimizerStateDict"])

    startEpoch = int(checkpoint["epoch"]) + 1
    globalStep = int(checkpoint["globalStep"])
    log(f"Resuming after epoch {checkpoint['epoch']} at step {globalStep:,}")
    return startEpoch, globalStep


@torch.no_grad()
def runValidation(model, valDataloader, device, maxBatches=None):
    wasTraining = model.training
    model.eval()

    totalLoss = 0.0
    totalTokens = 0

    for batchIndex, (inputs, labels) in enumerate(valDataloader):
        if maxBatches is not None and batchIndex >= maxBatches:
            break

        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        _, loss = model(inputs, labels)
        totalTokens += labels.numel()
        totalLoss += loss.item() * labels.numel()

    model.train(wasTraining)

    averageLoss = totalLoss / max(1, totalTokens)
    perplexity = math.exp(min(averageLoss, 20.0))
    return averageLoss, perplexity


@torch.no_grad()
def generateSample(model, tokenizer, device, prompt: str, config):
    wasTraining = model.training
    model.eval()

    if prompt:
        promptTokens = tokenizer.encode(prompt).ids
    else:
        promptTokens = []

    if not promptTokens:
        promptTokens = [getTokenId(tokenizer, "[BOS]")]

    idx = torch.tensor([promptTokens], dtype=torch.long, device=device)
    output = unwrapModel(model).generate(
        idx,
        maxNewTokens=config["sampleTokens"],
        temperature=config["sampleTemperature"],
        topK=config["sampleTopK"],
    )
    text = tokenizer.decode(output[0].tolist(), skip_special_tokens=True)

    model.train(wasTraining)
    return text


def trainModel(config):
    device, rank, worldSize = setupDistributed(config.get("device"))
    distributed = worldSize > 1
    mainProcess = rank == 0

    setSeed(config["seed"])
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    log(f"Using device: {device}")
    if distributed:
        log(f"Distributed run: rank {rank} of {worldSize}")

    ensureDirectories(config)

    tokenizer = loadTokenizer(config)
    vocabSize = tokenizer.get_vocab_size()
    trainDataloader, valDataloader, trainSampler = getDataLoaders(
        config,
        rank=rank,
        worldSize=worldSize,
    )

    model = buildGpt1(config, vocabSize).to(device)
    actualParameters = countParameters(model)
    estimatedParameters = estimateParameterCount(
        vocabSize,
        config["contextLen"],
        config["dModel"],
        config["numLayers"],
        config["dFf"],
    )
    log(f"Model parameters: {actualParameters:,} (estimated {estimatedParameters:,})")

    effectiveBatchSize = (
        config["microBatchSize"] * config["gradAccumSteps"] * worldSize
    )
    log(
        "Effective batch size: "
        f"{effectiveBatchSize} sequences "
        f"({config['microBatchSize']} micro-batch x "
        f"{config['gradAccumSteps']} accumulation x "
        f"{worldSize} data-parallel ranks)"
    )

    if distributed:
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

    startEpoch, globalStep = loadCheckpoint(model, optimizer, config, device)

    stepsPerEpoch = len(trainDataloader) // config["gradAccumSteps"]
    if stepsPerEpoch == 0:
        raise ValueError(
            "Not enough training batches for one optimizer step. "
            "Reduce microBatchSize or gradAccumSteps."
        )

    remainingEpochSteps = max(0, config["numEpochs"] - startEpoch) * stepsPerEpoch
    totalSteps = globalStep + remainingEpochSteps
    if config.get("maxSteps") is not None:
        totalSteps = min(totalSteps, config["maxSteps"])

    log(f"Optimizer steps per epoch: {stepsPerEpoch:,}")
    if distributed:
        log(
            "Global tokens per optimizer step: "
            f"{effectiveBatchSize * config['contextLen']:,}"
        )

    if startEpoch >= config["numEpochs"]:
        log("Checkpoint is already at the final epoch. Nothing to train.")
        cleanupDistributed()
        return
    if config.get("maxSteps") is not None and globalStep >= config["maxSteps"]:
        log("Checkpoint is already at maxSteps. Nothing to train.")
        cleanupDistributed()
        return

    totalSteps = max(globalStep + 1, totalSteps)
    log(f"Planned optimizer steps: {totalSteps:,}")

    bestValidationLoss = float("inf")
    finalValidationLoss = None
    finalValidationPerplexity = None
    lastValidatedStep = None
    lastSampledStep = None
    lastSavedStep = None
    stopTraining = False
    trainingStartStep = globalStep
    trainingStartTime = time.perf_counter()
    stepDurations = []

    for epoch in range(startEpoch, config["numEpochs"]):
        model.train()
        if trainSampler is not None:
            trainSampler.set_epoch(epoch)
        batchIterator = iter(trainDataloader)
        remainingSteps = totalSteps - globalStep
        stepsThisEpoch = min(stepsPerEpoch, remainingSteps)
        progress = (
            tqdm(
                range(stepsThisEpoch),
                desc=f"Epoch {epoch:02d}",
                unit="step",
            )
            if mainProcess
            else None
        )
        progressIterator = progress if progress is not None else range(stepsThisEpoch)

        for _ in progressIterator:
            stepStartTime = time.perf_counter()
            learningRate = getLearningRate(globalStep, config, totalSteps)
            setLearningRate(optimizer, learningRate)

            optimizer.zero_grad(set_to_none=True)
            accumulatedLoss = 0.0

            for microStep in range(config["gradAccumSteps"]):
                try:
                    inputs, labels = next(batchIterator)
                except StopIteration as error:
                    raise RuntimeError(
                        "Training DataLoader ran out of batches during "
                        "gradient accumulation"
                    ) from error

                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                syncContext = (
                    model.no_sync()
                    if distributed and microStep < config["gradAccumSteps"] - 1
                    else nullcontext()
                )
                with syncContext:
                    _, loss = model(inputs, labels)
                    (loss / config["gradAccumSteps"]).backward()
                accumulatedLoss += loss.item()

            gradientNorm = clip_grad_norm_(model.parameters(), config["gradClip"])
            optimizer.step()
            stepDurations.append(time.perf_counter() - stepStartTime)
            globalStep += 1

            averageLoss = accumulatedLoss / config["gradAccumSteps"]
            if progress is not None:
                progress.set_postfix(
                    {
                        "loss": f"{averageLoss:.4f}",
                        "lr": f"{learningRate:.2e}",
                    }
                )

            if globalStep % config["logEvery"] == 0:
                if distributed:
                    averageLoss = meanAcrossRanks(averageLoss, device)
                log(
                    f"step {globalStep:7d} | loss {averageLoss:.4f} | "
                    f"lr {learningRate:.2e} | grad norm {gradientNorm.item():.3f}"
                )

            if globalStep % config["valEvery"] == 0:
                barrier()
                if mainProcess:
                    validationLoss, validationPerplexity = runValidation(
                        unwrapModel(model),
                        valDataloader,
                        device,
                        config.get("maxValBatches"),
                    )
                    bestValidationLoss = min(bestValidationLoss, validationLoss)
                    finalValidationLoss = validationLoss
                    finalValidationPerplexity = validationPerplexity
                    log(
                        f"step {globalStep:7d} | val loss {validationLoss:.4f} | "
                        f"val perplexity {validationPerplexity:.2f}"
                    )
                lastValidatedStep = globalStep
                barrier()

            if config.get("sampleDuringTraining", True) and (
                globalStep % config["sampleEvery"] == 0
            ):
                barrier()
                if mainProcess:
                    sampleText = generateSample(
                        unwrapModel(model),
                        tokenizer,
                        device,
                        config["samplePrompt"],
                        config,
                    )
                    log(f"sample: {sampleText}")
                lastSampledStep = globalStep
                barrier()

            if globalStep % config["saveEvery"] == 0:
                barrier()
                if mainProcess:
                    saveCheckpoint(model, optimizer, config, epoch, globalStep)
                    pruneCheckpoints(config)
                lastSavedStep = globalStep
                barrier()

            if globalStep >= totalSteps:
                stopTraining = True
                break

        if progress is not None:
            progress.close()
        model.eval()

        if lastValidatedStep != globalStep:
            barrier()
            if mainProcess:
                validationLoss, validationPerplexity = runValidation(
                    unwrapModel(model),
                    valDataloader,
                    device,
                    config.get("maxValBatches"),
                )
                bestValidationLoss = min(bestValidationLoss, validationLoss)
                finalValidationLoss = validationLoss
                finalValidationPerplexity = validationPerplexity
                log(
                    f"epoch {epoch:02d} | val loss {validationLoss:.4f} | "
                    f"val perplexity {validationPerplexity:.2f}"
                )
            lastValidatedStep = globalStep
            barrier()

        if config.get("sampleDuringTraining", True) and lastSampledStep != globalStep:
            barrier()
            if mainProcess:
                sampleText = generateSample(
                    unwrapModel(model),
                    tokenizer,
                    device,
                    config["samplePrompt"],
                    config,
                )
                log(f"sample: {sampleText}")
            lastSampledStep = globalStep
            barrier()

        if lastSavedStep != globalStep:
            barrier()
            if mainProcess:
                saveCheckpoint(model, optimizer, config, epoch, globalStep)
                pruneCheckpoints(config)
            lastSavedStep = globalStep
            barrier()

        if stopTraining or globalStep >= totalSteps:
            break

    elapsedSeconds = time.perf_counter() - trainingStartTime
    stepsCompleted = globalStep - trainingStartStep
    tokensCompleted = stepsCompleted * effectiveBatchSize * config["contextLen"]
    tokensPerSecond = (
        tokensCompleted / elapsedSeconds if elapsedSeconds > 0 else 0.0
    )

    steadyStepDurations = (
        stepDurations[10:] if len(stepDurations) > 10 else stepDurations
    )
    steadyMeanStepSeconds = (
        sum(steadyStepDurations) / len(steadyStepDurations)
        if steadyStepDurations
        else 0.0
    )
    steadyTokensPerSecond = (
        effectiveBatchSize * config["contextLen"] / steadyMeanStepSeconds
        if steadyMeanStepSeconds > 0
        else 0.0
    )

    bestValidationText = (
        f"{bestValidationLoss:.4f}" if math.isfinite(bestValidationLoss) else "n/a"
    )
    log(f"Training complete. Best validation loss: {bestValidationText}")
    log(
        f"Throughput: {tokensCompleted:,} tokens in "
        f"{elapsedSeconds:.2f}s = {tokensPerSecond:,.2f} tokens/s"
    )
    if stepDurations:
        log(
            f"Steady-state step time: {steadyMeanStepSeconds * 1000:.2f} ms | "
            f"{steadyTokensPerSecond:,.2f} tokens/s"
        )

    peakAllocatedBytes = None
    peakReservedBytes = None
    if device.type == "cuda":
        peakAllocatedBytes = torch.cuda.max_memory_allocated(device)
        peakReservedBytes = torch.cuda.max_memory_reserved(device)
        log(f"Peak allocated GPU memory: {peakAllocatedBytes / 1e9:.3f} GB")
        log(f"Peak reserved GPU memory: {peakReservedBytes / 1e9:.3f} GB")

    if mainProcess:
        summary = {
            "worldSize": worldSize,
            "device": str(device),
            "microBatchSize": config["microBatchSize"],
            "gradAccumSteps": config["gradAccumSteps"],
            "effectiveBatchSize": effectiveBatchSize,
            "contextLen": config["contextLen"],
            "globalStep": globalStep,
            "stepsCompleted": stepsCompleted,
            "tokensCompleted": tokensCompleted,
            "elapsedSeconds": elapsedSeconds,
            "tokensPerSecond": tokensPerSecond,
            "steadyMeanStepMs": steadyMeanStepSeconds * 1000,
            "steadyTokensPerSecond": steadyTokensPerSecond,
            "timedSteps": len(stepDurations),
            "steadySteps": len(steadyStepDurations),
            "bestValidationLoss": (
                bestValidationLoss if math.isfinite(bestValidationLoss) else None
            ),
            "finalValidationLoss": finalValidationLoss,
            "finalValidationPerplexity": finalValidationPerplexity,
            "peakAllocatedBytes": peakAllocatedBytes,
            "peakReservedBytes": peakReservedBytes,
            "checkpointing": config.get("useActivationCheckpointing", False),
        }
        summaryPath = Path(config["weightsDir"]) / "run_summary.json"
        summaryPath.parent.mkdir(parents=True, exist_ok=True)
        summaryPath.write_text(json.dumps(summary, indent=2) + "\n")
        log(f"Wrote run summary to {summaryPath}")

    cleanupDistributed()


def parseArgs():
    parser = argparse.ArgumentParser(description="Pretrain GPT-1 on TinyStories")
    parser.add_argument("--preset", choices=listPresets(), default="paper")
    parser.add_argument(
        "--resume",
        default=None,
        help='"latest", a step number, or a checkpoint path',
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--no-sample", action="store_true")
    args = parser.parse_args()

    config = getConfig(
        args.preset,
        dataDir=args.data_dir,
        weightsDir=args.weights_dir,
    )

    if args.epochs is not None:
        config["numEpochs"] = args.epochs
    if args.max_steps is not None:
        config["maxSteps"] = args.max_steps
    if args.micro_batch_size is not None:
        config["microBatchSize"] = args.micro_batch_size
    if args.grad_accum_steps is not None:
        config["gradAccumSteps"] = args.grad_accum_steps
    if args.lr is not None:
        config["lr"] = args.lr
    if args.seed is not None:
        config["seed"] = args.seed
    if args.warmup_steps is not None:
        config["warmupSteps"] = args.warmup_steps
    if args.max_val_batches is not None:
        config["maxValBatches"] = args.max_val_batches
    if args.log_every is not None:
        config["logEvery"] = args.log_every
    if args.val_every is not None:
        config["valEvery"] = args.val_every
    if args.save_every is not None:
        config["saveEvery"] = args.save_every
    if args.resume is not None:
        config["preload"] = args.resume

    config["device"] = args.device
    config["sampleDuringTraining"] = not args.no_sample

    validateConfig(config)
    return config


if __name__ == "__main__":
    trainModel(parseArgs())
