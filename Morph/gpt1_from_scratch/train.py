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
from zero1 import Zero1Engine
from zero2 import Zero2Engine
from zero3 import Zero3Engine


def log(message):
    if isMainProcess():
        print(message)


def appendJsonLine(fileHandle, record):
    if fileHandle is None:
        return
    fileHandle.write(json.dumps(record) + "\n")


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


def saveCheckpoint(
    model,
    optimizer,
    config,
    epoch: int,
    globalStep: int,
    zero1State=None,
    zero2State=None,
    zero3State=None,
    modelStateDict=None,
):
    if isinstance(optimizer, Zero3Engine):
        if zero3State is None or modelStateDict is None:
            raise ValueError(
                "ZeRO-3 checkpoints require consolidated model and optimizer state"
            )

    modelFilename = Path(getWeightsFilePath(config, globalStep))
    modelFilename.parent.mkdir(parents=True, exist_ok=True)
    temporaryFilename = Path(str(modelFilename) + ".tmp")

    checkpoint = {
        "epoch": epoch,
        "globalStep": globalStep,
        "modelStateDict": (
            modelStateDict
            if modelStateDict is not None
            else unwrapModel(model).state_dict()
        ),
        "config": config,
    }
    if zero1State is not None:
        checkpoint["zero1State"] = zero1State
    elif zero2State is not None:
        checkpoint["zero2State"] = zero2State
    elif zero3State is not None:
        checkpoint["zero3State"] = zero3State
    elif isinstance(optimizer, Zero1Engine):
        raise ValueError("ZeRO-1 checkpoints require a consolidated zero1State")
    elif isinstance(optimizer, Zero2Engine):
        raise ValueError("ZeRO-2 checkpoints require a consolidated zero2State")
    elif isinstance(optimizer, Zero3Engine):
        raise ValueError("ZeRO-3 checkpoints require a consolidated zero3State")
    else:
        checkpoint["optimizerStateDict"] = optimizer.state_dict()

    torch.save(checkpoint, temporaryFilename)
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

    isZero1 = isinstance(optimizer, Zero1Engine)
    isZero2 = isinstance(optimizer, Zero2Engine)
    isZero3 = isinstance(optimizer, Zero3Engine)
    # ZeRO engines load optimizer state on CPU and copy only their shard to
    # the device; DDP keeps the historical behavior.
    loadLocation = "cpu" if (isZero1 or isZero2 or isZero3) else device
    checkpoint = torch.load(
        modelFilename,
        map_location=loadLocation,
        weights_only=True,
    )

    if isZero3:
        # The checkpoint stores full weights; scatter them into this rank's
        # shards. This is why a ZeRO-3 checkpoint can be resumed at any world
        # size.
        optimizer.loadModelStateDict(checkpoint["modelStateDict"])
    else:
        unwrapModel(model).load_state_dict(checkpoint["modelStateDict"])

    zero1State = checkpoint.get("zero1State")
    zero2State = checkpoint.get("zero2State")
    zero3State = checkpoint.get("zero3State")
    optimizerState = checkpoint.get("optimizerStateDict")

    if isZero1:
        if zero1State is not None:
            optimizer.loadStateDict(zero1State)
            log(
                "Loaded ZeRO-1 optimizer state: "
                f"step {int(zero1State.get('step', 0)):,}, "
                f"saved world size {zero1State.get('worldSize', '?')}, "
                f"local shard {optimizer.shardNumel:,}"
            )
        elif zero2State is not None or zero3State is not None or optimizerState is not None:
            log(
                "Checkpoint has non-ZeRO-1 optimizer state; "
                "starting ZeRO-1 Adam moments fresh"
            )
        else:
            log("Checkpoint has no optimizer state; starting Adam fresh")
    elif isZero2:
        if zero2State is not None:
            optimizer.loadStateDict(zero2State)
            log(
                "Loaded ZeRO-2 optimizer state: "
                f"step {int(zero2State.get('step', 0)):,}, "
                f"saved world size {zero2State.get('worldSize', '?')}, "
                f"local shard {optimizer.shardNumel:,}"
            )
        elif zero1State is not None or zero3State is not None or optimizerState is not None:
            log(
                "Checkpoint has non-ZeRO-2 optimizer state; "
                "starting ZeRO-2 Adam moments fresh"
            )
        else:
            log("Checkpoint has no optimizer state; starting Adam fresh")
    elif isZero3:
        if zero3State is not None:
            optimizer.loadStateDict(zero3State)
            log(
                "Loaded ZeRO-3 optimizer state: "
                f"step {int(zero3State.get('step', 0)):,}, "
                f"saved world size {zero3State.get('worldSize', '?')}, "
                f"local shard {optimizer.shardNumel:,}"
            )
        elif zero1State is not None or zero2State is not None or optimizerState is not None:
            log(
                "Checkpoint has non-ZeRO-3 optimizer state; "
                "starting ZeRO-3 Adam moments fresh"
            )
        else:
            log("Checkpoint has no optimizer state; starting Adam fresh")
    else:
        if optimizerState is not None:
            optimizer.load_state_dict(optimizerState)
        elif zero1State is not None or zero2State is not None or zero3State is not None:
            log(
                "Checkpoint has ZeRO optimizer state; "
                "starting DDP Adam moments fresh"
            )
        else:
            log("Checkpoint has no optimizer state; starting Adam fresh")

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

    zero1Engine = None
    zero2Engine = None
    zero3Engine = None
    if config.get("zero3", False):
        zero3Engine = Zero3Engine(
            model,
            lr=config["lr"],
            betas=(config["beta1"], config["beta2"]),
            eps=config["eps"],
            weightDecay=config["weightDecay"],
            distributed=distributed,
            accumulationSteps=config["gradAccumSteps"],
        )
        optimizer = zero3Engine
        log(
            "ZeRO-3 enabled: parameters, gradients, and optimizer state "
            f"sharded across {zero3Engine.worldSize} rank(s), "
            f"{zero3Engine.shardNumel:,} parameter shard elements per rank "
            f"({len(zero3Engine.shardedInfos):,} sharded tensors, "
            f"{zero3Engine.replicatedNumel:,} replicated elements)"
        )
    elif config.get("zero1", False):
        zero1Engine = Zero1Engine(
            model,
            lr=config["lr"],
            betas=(config["beta1"], config["beta2"]),
            eps=config["eps"],
            weightDecay=config["weightDecay"],
            distributed=distributed,
        )
        optimizer = zero1Engine
        log(
            "ZeRO-1 enabled: optimizer state sharded across "
            f"{zero1Engine.worldSize} rank(s), "
            f"{zero1Engine.shardNumel:,} parameters per shard"
        )
    elif config.get("zero2", False):
        zero2Engine = Zero2Engine(
            model,
            lr=config["lr"],
            betas=(config["beta1"], config["beta2"]),
            eps=config["eps"],
            weightDecay=config["weightDecay"],
            distributed=distributed,
            bucketSizeBytes=config.get(
                "zero2BucketBytes", 32 * 1024 * 1024
            ),
            accumulationSteps=config["gradAccumSteps"],
        )
        optimizer = zero2Engine
        log(
            "ZeRO-2 enabled: optimizer state and gradients sharded across "
            f"{zero2Engine.worldSize} rank(s), "
            f"{zero2Engine.shardNumel:,} parameters per shard, "
            f"{len(zero2Engine.buckets)} gradient buckets"
        )
    else:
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
    scheduleTotalSteps = config.get("scheduleTotalSteps") or totalSteps
    log(f"Planned optimizer steps: {totalSteps:,}")
    if scheduleTotalSteps != totalSteps:
        log(f"LR schedule total steps: {scheduleTotalSteps:,}")

    lossLogHandle = None
    if config.get("lossLog") and mainProcess:
        lossLogPath = Path(config["lossLog"])
        lossLogPath.parent.mkdir(parents=True, exist_ok=True)
        lossLogHandle = lossLogPath.open("a", buffering=1)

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
            learningRate = getLearningRate(globalStep, config, scheduleTotalSteps)
            setLearningRate(optimizer, learningRate)

            if zero1Engine is not None:
                zero1Engine.zeroGrad()
            elif zero2Engine is not None:
                zero2Engine.zeroGrad()
            elif zero3Engine is not None:
                zero3Engine.zeroGrad()
            else:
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

                if zero2Engine is not None:
                    zero2Engine.beginMicroStep(microStep)
                elif zero3Engine is not None:
                    zero3Engine.beginMicroStep(microStep)

                syncContext = (
                    model.no_sync()
                    if (
                        distributed
                        and zero1Engine is None
                        and zero2Engine is None
                        and zero3Engine is None
                        and microStep < config["gradAccumSteps"] - 1
                    )
                    else nullcontext()
                )
                with syncContext:
                    _, loss = model(inputs, labels)
                    (loss / config["gradAccumSteps"]).backward()
                accumulatedLoss += loss.item()

            if zero1Engine is not None:
                zero1Engine.reduceScatterGradients()
                gradientNorm = zero1Engine.clipGradNorm(config["gradClip"])
                zero1Engine.step()
            elif zero2Engine is not None:
                zero2Engine.reduceScatterGradients()
                gradientNorm = zero2Engine.clipGradNorm(config["gradClip"])
                zero2Engine.step()
            elif zero3Engine is not None:
                # Weight gradients were already reduce-scattered inside the
                # sharded autograd functions; this averages them and reduces
                # the small replicated bias / LayerNorm gradients.
                zero3Engine.reduceGradients()
                gradientNorm = zero3Engine.clipGradNorm(config["gradClip"])
                zero3Engine.step()
            else:
                gradientNorm = clip_grad_norm_(
                    model.parameters(),
                    config["gradClip"],
                )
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
                appendJsonLine(
                    lossLogHandle,
                    {
                        "step": globalStep,
                        "loss": averageLoss,
                        "lr": learningRate,
                        "gradNorm": gradientNorm.item(),
                    },
                )

            if globalStep % config["valEvery"] == 0:
                barrier()
                if zero3Engine is not None:
                    # Sharded weights: every rank must join the forward pass.
                    validationLoss, validationPerplexity = runValidation(
                        unwrapModel(model),
                        valDataloader,
                        device,
                        config.get("maxValBatches"),
                    )
                else:
                    validationLoss = validationPerplexity = None
                    if mainProcess:
                        validationLoss, validationPerplexity = runValidation(
                            unwrapModel(model),
                            valDataloader,
                            device,
                            config.get("maxValBatches"),
                        )
                if mainProcess and validationLoss is not None:
                    bestValidationLoss = min(bestValidationLoss, validationLoss)
                    finalValidationLoss = validationLoss
                    finalValidationPerplexity = validationPerplexity
                    log(
                        f"step {globalStep:7d} | val loss {validationLoss:.4f} | "
                        f"val perplexity {validationPerplexity:.2f}"
                    )
                    appendJsonLine(
                        lossLogHandle,
                        {
                            "step": globalStep,
                            "valLoss": validationLoss,
                            "valPerplexity": validationPerplexity,
                        },
                    )
                lastValidatedStep = globalStep
                barrier()

            if config.get("sampleDuringTraining", True) and (
                globalStep % config["sampleEvery"] == 0
            ):
                barrier()
                if zero3Engine is not None:
                    sampleText = generateSample(
                        unwrapModel(model),
                        tokenizer,
                        device,
                        config["samplePrompt"],
                        config,
                    )
                    if mainProcess:
                        log(f"sample: {sampleText}")
                elif mainProcess:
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

            if (
                not config.get("benchmark", False)
                and globalStep % config["saveEvery"] == 0
            ):
                barrier()
                zero1State = (
                    zero1Engine.consolidatedStateDict()
                    if zero1Engine is not None
                    else None
                )
                zero2State = (
                    zero2Engine.consolidatedStateDict()
                    if zero2Engine is not None
                    else None
                )
                zero3State = (
                    zero3Engine.consolidatedStateDict()
                    if zero3Engine is not None
                    else None
                )
                zero3ModelState = (
                    zero3Engine.consolidatedModelStateDict()
                    if zero3Engine is not None
                    else None
                )
                if mainProcess:
                    saveCheckpoint(
                        model,
                        optimizer,
                        config,
                        epoch,
                        globalStep,
                        zero1State=zero1State,
                        zero2State=zero2State,
                        zero3State=zero3State,
                        modelStateDict=zero3ModelState,
                    )
                    pruneCheckpoints(config)
                lastSavedStep = globalStep
                barrier()

            if globalStep >= totalSteps:
                stopTraining = True
                break

        if progress is not None:
            progress.close()
        model.eval()

        if not config.get("benchmark", False):
            if lastValidatedStep != globalStep:
                barrier()
                if zero3Engine is not None:
                    validationLoss, validationPerplexity = runValidation(
                        unwrapModel(model),
                        valDataloader,
                        device,
                        config.get("maxValBatches"),
                    )
                else:
                    validationLoss = validationPerplexity = None
                    if mainProcess:
                        validationLoss, validationPerplexity = runValidation(
                            unwrapModel(model),
                            valDataloader,
                            device,
                            config.get("maxValBatches"),
                        )
                if mainProcess and validationLoss is not None:
                    bestValidationLoss = min(bestValidationLoss, validationLoss)
                    finalValidationLoss = validationLoss
                    finalValidationPerplexity = validationPerplexity
                    log(
                        f"epoch {epoch:02d} | val loss {validationLoss:.4f} | "
                        f"val perplexity {validationPerplexity:.2f}"
                    )
                    appendJsonLine(
                        lossLogHandle,
                        {
                            "step": globalStep,
                            "valLoss": validationLoss,
                            "valPerplexity": validationPerplexity,
                        },
                    )
                lastValidatedStep = globalStep
                barrier()

            if config.get("sampleDuringTraining", True) and (
                lastSampledStep != globalStep
            ):
                barrier()
                if zero3Engine is not None:
                    sampleText = generateSample(
                        unwrapModel(model),
                        tokenizer,
                        device,
                        config["samplePrompt"],
                        config,
                    )
                    if mainProcess:
                        log(f"sample: {sampleText}")
                elif mainProcess:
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

            if (
                not config.get("benchmark", False)
                and lastSavedStep != globalStep
            ):
                barrier()
                zero1State = (
                    zero1Engine.consolidatedStateDict()
                    if zero1Engine is not None
                    else None
                )
                zero2State = (
                    zero2Engine.consolidatedStateDict()
                    if zero2Engine is not None
                    else None
                )
                zero3State = (
                    zero3Engine.consolidatedStateDict()
                    if zero3Engine is not None
                    else None
                )
                zero3ModelState = (
                    zero3Engine.consolidatedModelStateDict()
                    if zero3Engine is not None
                    else None
                )
                if mainProcess:
                    saveCheckpoint(
                        model,
                        optimizer,
                        config,
                        epoch,
                        globalStep,
                        zero1State=zero1State,
                        zero2State=zero2State,
                        zero3State=zero3State,
                        modelStateDict=zero3ModelState,
                    )
                    pruneCheckpoints(config)
                lastSavedStep = globalStep
                barrier()

        if stopTraining or globalStep >= totalSteps:
            break

    if lossLogHandle is not None:
        lossLogHandle.close()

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
            "parameters": actualParameters,
            "device": str(device),
            "microBatchSize": config["microBatchSize"],
            "gradAccumSteps": config["gradAccumSteps"],
            "effectiveBatchSize": effectiveBatchSize,
            "tokensPerStep": effectiveBatchSize * config["contextLen"],
            "contextLen": config["contextLen"],
            "warmupSteps": config["warmupSteps"],
            "maxSteps": config.get("maxSteps"),
            "scheduleTotalSteps": scheduleTotalSteps,
            "benchmark": bool(config.get("benchmark", False)),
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
            "zero1": zero1Engine is not None,
            "zero2": zero2Engine is not None,
            "zero3": zero3Engine is not None,
            "optimizerShardNumel": (
                zero3Engine.shardNumel
                if zero3Engine is not None
                else (
                    zero1Engine.shardNumel
                    if zero1Engine is not None
                    else (
                        zero2Engine.shardNumel
                        if zero2Engine is not None
                        else None
                    )
                )
            ),
            "zero3ShardedFullNumel": (
                zero3Engine.shardedFullNumel
                if zero3Engine is not None
                else None
            ),
            "zero3ReplicatedNumel": (
                zero3Engine.replicatedNumel
                if zero3Engine is not None
                else None
            ),
            "zero3PaddingNumel": (
                zero3Engine.paddingNumel
                if zero3Engine is not None
                else None
            ),
            "zero3ShardedTensorCount": (
                len(zero3Engine.shardedInfos)
                if zero3Engine is not None
                else None
            ),
            "zero3ReplicatedTensorCount": (
                len(zero3Engine.replicatedInfos)
                if zero3Engine is not None
                else None
            ),
            "zero2BucketBytes": (
                config.get("zero2BucketBytes")
                if zero2Engine is not None
                else None
            ),
            "zero2BucketNumel": (
                [bucket.paddedNumel for bucket in zero2Engine.buckets]
                if zero2Engine is not None
                else None
            ),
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
    parser.add_argument("--schedule-total-steps", type=int, default=None)
    parser.add_argument("--loss-log", default=None)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--zero1", action="store_true")
    parser.add_argument("--zero2", action="store_true")
    parser.add_argument("--zero3", action="store_true")
    parser.add_argument("--zero2-bucket-bytes", type=int, default=None)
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
    if args.schedule_total_steps is not None:
        config["scheduleTotalSteps"] = args.schedule_total_steps
    if args.loss_log is not None:
        config["lossLog"] = args.loss_log

    config["device"] = args.device
    config["benchmark"] = args.benchmark
    config["zero1"] = args.zero1
    config["zero2"] = args.zero2
    config["zero3"] = args.zero3
    if args.zero2_bucket_bytes is not None:
        config["zero2BucketBytes"] = args.zero2_bucket_bytes
    config["sampleDuringTraining"] = not args.no_sample

    validateConfig(config)
    return config


if __name__ == "__main__":
    trainModel(parseArgs())
