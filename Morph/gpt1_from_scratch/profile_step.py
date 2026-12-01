import argparse
import gc
import json
import platform
import resource
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

SCRIPT_DIR = Path(__file__).resolve().parent
# Under `modal run` the entrypoint may be mounted separately from the support
# files, which are placed in /root by the image below.
SUPPORT_DIR = SCRIPT_DIR if (SCRIPT_DIR / "config.py").exists() else Path("/root")
if str(SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(SUPPORT_DIR))

import modal
from config import getConfig
from model import buildGpt1, countParameters
from tokenizer import loadTokenizer

from profiling import (
    benchmark_training_step,
    collect_memory_profile,
    load_memory_profile,
    timed_region,
    write_memory_visualizer,
    write_timing,
)


DATA_DIR = SUPPORT_DIR / "data" / "one_step"
TOKENS_FILE = DATA_DIR / "tokens.pt"
TOKENIZER_FILE = DATA_DIR / "tokenizer.json"

DEFAULT_SEQ_LEN = 512
DEFAULT_BATCH_SIZE = 1
DEFAULT_PROFILE_WARMUP_STEPS = 0
BENCHMARK_WARMUP_STEPS = 1
MEASURED_STEPS = 3
VOLUME_NAME = "gpt1-profiling"


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "tokenizers==0.23.3",
        "plotly==7.1.0",
        "numpy",
    )
    .add_local_file(str(SUPPORT_DIR / "config.py"), remote_path="/root/config.py")
    .add_local_file(str(SUPPORT_DIR / "model.py"), remote_path="/root/model.py")
    .add_local_file(str(SUPPORT_DIR / "tokenizer.py"), remote_path="/root/tokenizer.py")
    .add_local_file(str(TOKENIZER_FILE), remote_path="/root/data/one_step/tokenizer.json")
    .add_local_file(str(TOKENS_FILE), remote_path="/root/data/one_step/tokens.pt")
    .add_local_dir(str(SUPPORT_DIR / "profiling"), remote_path="/root/profiling")
)

app = modal.App("gpt1-profiling")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def setSeed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def formatBytes(numBytes: int):
    return f"{numBytes / (1024 ** 3):.2f} GiB"


def getPeakRssBytes():
    peakRss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(peakRss)
    return int(peakRss) * 1024


def normalizeDevice(deviceName: str):
    device = torch.device(deviceName)
    if device.type != "cuda":
        return device

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    deviceIndex = device.index if device.index is not None else 0
    torch.cuda.set_device(deviceIndex)
    return torch.device("cuda", deviceIndex)


def printDeviceInfo(device):
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")

    if device.type == "cuda":
        deviceIndex = device.index if device.index is not None else 0
        properties = torch.cuda.get_device_properties(deviceIndex)
        print(f"GPU: {torch.cuda.get_device_name(deviceIndex)}")
        print(f"CUDA capability: {torch.cuda.get_device_capability(deviceIndex)}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU memory: {formatBytes(properties.total_memory)}")
    else:
        print(f"CPU: {platform.processor() or platform.machine()}")
        print(f"CPU threads: {torch.get_num_threads()}")


def getOptimizerStateBytes(optimizer):
    totalBytes = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                totalBytes += value.numel() * value.element_size()
    return totalBytes


def getTensorBytes(tensor):
    return tensor.numel() * tensor.element_size()


def buildTrainingState(device, config, batchSize, seqLen):
    tokenizer = loadTokenizer(config)
    vocabSize = tokenizer.get_vocab_size()
    if vocabSize != config["vocabSize"]:
        raise ValueError(
            f"Tokenizer vocabulary {vocabSize:,} does not match "
            f"config vocabulary {config['vocabSize']:,}"
        )

    tokens = torch.load(TOKENS_FILE, map_location="cpu", weights_only=True)
    if tokens.dtype != torch.long:
        raise ValueError(f"Expected int64 tokens, found {tokens.dtype}")

    requiredTokens = batchSize * (seqLen + 1)
    if tokens.numel() < requiredTokens:
        raise ValueError(
            f"{TOKENS_FILE} contains {tokens.numel():,} tokens; "
            f"need at least {requiredTokens:,} for "
            f"batch size {batchSize} x sequence length {seqLen}"
        )

    chunk = tokens[:requiredTokens].view(batchSize, seqLen + 1).to(device)
    inputs = chunk[:, :-1].contiguous()
    labels = chunk[:, 1:].contiguous()

    model = buildGpt1(config, vocabSize).to(device)
    model.train()
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("Model is not in FP32")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
        eps=config["eps"],
        weight_decay=config["weightDecay"],
    )

    return model, optimizer, inputs, labels, vocabSize


def getCudaMemoryStats(device):
    if device.type != "cuda":
        return None

    torch.cuda.synchronize(device)
    deviceIndex = device.index if device.index is not None else 0
    return {
        "allocatedBytes": torch.cuda.memory_allocated(deviceIndex),
        "reservedBytes": torch.cuda.memory_reserved(deviceIndex),
        "peakAllocatedBytes": torch.cuda.max_memory_allocated(deviceIndex),
        "peakReservedBytes": torch.cuda.max_memory_reserved(deviceIndex),
    }


def trainStep(model, optimizer, inputs, labels, config, timer=None, probe=None):
    optimizer.zero_grad(set_to_none=True)

    with torch.profiler.record_function("forward"), timed_region(timer, "forward"):
        logits, _ = model(inputs)
    if probe is not None:
        probe("after_forward")

    with torch.profiler.record_function("loss"), timed_region(timer, "loss"):
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
        )
    if probe is not None:
        probe("after_loss")

    with torch.profiler.record_function("backward"), timed_region(timer, "backward"):
        loss.backward()
    if probe is not None:
        probe("after_backward")

    with torch.profiler.record_function("optimizer_step"), timed_region(timer, "optimizer_step"):
        # Clipping belongs with the optimizer update in the real training loop.
        gradientNorm = clip_grad_norm_(model.parameters(), config["gradClip"])
        optimizer.step()
    if probe is not None:
        probe("after_optimizer")

    return loss, gradientNorm


def writeSummary(summary, outputPath):
    temporaryPath = Path(str(outputPath) + ".tmp")
    temporaryPath.write_text(json.dumps(summary, indent=2) + "\n")
    temporaryPath.replace(outputPath)


def buildSummary(
    variant,
    device,
    config,
    parameterCount,
    vocabSize,
    artifacts,
    profile,
    timing,
    parameterBytes,
    gradientBytes,
    optimizerStateBytes,
    inputBytes,
    labelBytes,
    peakRssBytes,
    batchSize,
    seqLen,
    profileWarmupSteps,
    checkpointing,
    phaseMemory,
):
    deviceIndex = device.index if device.index is not None else 0
    if device.type == "cuda":
        deviceName = torch.cuda.get_device_name(deviceIndex)
        deviceCapability = list(torch.cuda.get_device_capability(deviceIndex))
    else:
        deviceName = platform.machine()
        deviceCapability = None

    peakPoint = max(profile.points, key=lambda point: point.total_bytes)
    tokensPerStep = batchSize * seqLen
    tokensPerSecond = tokensPerStep / max(timing.step_time_ms / 1_000, 1e-12)

    lossPhase = phaseMemory.get("after_loss")
    residentOptimizerBytes = optimizerStateBytes if profileWarmupSteps > 0 else 0
    dynamicAtLossBytes = None
    if lossPhase is not None:
        dynamicAtLossBytes = max(
            0,
            lossPhase["allocatedBytes"]
            - parameterBytes
            - inputBytes
            - labelBytes
            - residentOptimizerBytes,
        )

    activationPeakBytes = profile.category_peaks["activation"].bytes

    return {
        "variant": variant,
        "device": str(device),
        "deviceName": deviceName,
        "deviceCapability": deviceCapability,
        "platform": platform.platform(),
        "pythonVersion": platform.python_version(),
        "torchVersion": torch.__version__,
        "cudaVersion": torch.version.cuda,
        "parameters": parameterCount,
        "vocabSize": vocabSize,
        "batchSize": batchSize,
        "seqLen": seqLen,
        "modelContextLen": config["contextLen"],
        "tokensPerStep": tokensPerStep,
        "dropout": config["dropout"],
        "precision": "float32",
        "learningRate": config["lr"],
        "gradClip": config["gradClip"],
        "checkpointing": checkpointing,
        "profileWarmupSteps": profileWarmupSteps,
        "measuredSteps": MEASURED_STEPS,
        "stepTimeMs": timing.step_time_ms,
        "regionsMs": dict(timing.regions_ms),
        "tokensPerSecond": tokensPerSecond,
        "peakTimelineBytes": profile.peak_memory_bytes,
        "peakTimelineTimeMs": profile.peak_memory_time_ms,
        "profileDurationMs": profile.duration_ms,
        "peakAllocatedBytes": artifacts.peak_allocated_bytes,
        "peakReservedBytes": artifacts.peak_reserved_bytes,
        "peakRssBytes": peakRssBytes,
        "compositionAtPeakBytes": dict(peakPoint.categories),
        "categoryPeaksBytes": {
            name: peak.bytes for name, peak in profile.category_peaks.items()
        },
        "categoryPeakTimesMs": {
            name: peak.time_ms for name, peak in profile.category_peaks.items()
        },
        "activationPeakBytes": activationPeakBytes,
        "activationBytesPerToken": activationPeakBytes / max(1, tokensPerStep),
        "dynamicAtLossBytes": dynamicAtLossBytes,
        "dynamicAtLossBytesPerToken": (
            dynamicAtLossBytes / max(1, tokensPerStep)
            if dynamicAtLossBytes is not None
            else None
        ),
        "phaseMemoryBytes": phaseMemory,
        "parameterBytes": parameterBytes,
        "gradientBytes": gradientBytes,
        "optimizerStateBytes": optimizerStateBytes,
        "inputBytes": inputBytes,
        "labelBytes": labelBytes,
        "dataDir": str(DATA_DIR),
        "tokensFile": str(TOKENS_FILE),
        "outputDir": str(artifacts.trace_path.parent),
    }


def printSummary(summary, timing):
    print(
        f"Input shape: ({summary['batchSize']}, {summary['seqLen']}) | "
        f"model context: {summary['modelContextLen']} | "
        f"checkpointing: {summary['checkpointing']}"
    )
    print(f"Profile warmup steps: {summary['profileWarmupSteps']}")
    print("Warm benchmark (median):")
    print(f"  total step: {timing.step_time_ms:.2f} ms")
    for regionName in ("forward", "loss", "backward", "optimizer_step"):
        duration = timing.regions_ms.get(regionName)
        if duration is not None:
            print(f"  {regionName}: {duration:.2f} ms")
    print(f"  tokens/sec: {summary['tokensPerSecond']:,.2f}")
    print(f"Peak timeline memory: {formatBytes(summary['peakTimelineBytes'])}")
    if summary["peakAllocatedBytes"] is not None:
        print(
            "Peak allocated GPU memory: "
            f"{formatBytes(summary['peakAllocatedBytes'])}"
        )
    if summary["peakReservedBytes"] is not None:
        print(
            "Peak reserved GPU memory: "
            f"{formatBytes(summary['peakReservedBytes'])}"
        )
    if summary["dynamicAtLossBytes"] is not None:
        print(
            "Dynamic memory at end of loss: "
            f"{formatBytes(summary['dynamicAtLossBytes'])} "
            f"({summary['dynamicAtLossBytesPerToken']:.0f} B/token)"
        )
    for phaseName, phaseStats in summary["phaseMemoryBytes"].items():
        print(
            f"  {phaseName}: allocated {formatBytes(phaseStats['allocatedBytes'])} | "
            f"reserved {formatBytes(phaseStats['reservedBytes'])}"
        )
    print(f"Peak process RSS: {formatBytes(summary['peakRssBytes'])}")


def runProfiling(
    deviceName: str,
    variant: str,
    outputDir: Path,
    seqLen: int = DEFAULT_SEQ_LEN,
    batchSize: int = DEFAULT_BATCH_SIZE,
    profileWarmupSteps: int = DEFAULT_PROFILE_WARMUP_STEPS,
    checkpointing: bool = False,
):
    if not variant.replace("-", "").replace("_", "").isalnum():
        raise ValueError(
            "variant must contain only letters, numbers, dashes, and underscores"
        )
    if seqLen <= 0 or batchSize <= 0:
        raise ValueError("seqLen and batchSize must be positive")
    if profileWarmupSteps < 0:
        raise ValueError("profileWarmupSteps must be non-negative")

    device = normalizeDevice(deviceName)
    config = getConfig("paper", dataDir=str(DATA_DIR))
    config["seqLen"] = seqLen
    config["contextLen"] = max(512, seqLen)
    config["microBatchSize"] = batchSize
    config["useActivationCheckpointing"] = checkpointing
    outputDir = Path(outputDir)
    outputDir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    printDeviceInfo(device)
    print(f"Variant: {variant}")
    print(f"Dropout: {config['dropout']}")
    print("Precision: FP32")
    print(f"Batch shape: ({batchSize}, {seqLen})")
    print(f"Model context length: {config['contextLen']}")
    print(f"Activation checkpointing: {checkpointing}")
    print("Memory profile steps: 1")
    print(f"Memory profile warmup steps: {profileWarmupSteps}")
    print(
        f"Timing: {BENCHMARK_WARMUP_STEPS} warmup + {MEASURED_STEPS} measured"
    )

    setSeed(config["seed"])
    model, optimizer, inputs, labels, vocabSize = buildTrainingState(
        device,
        config,
        batchSize,
        seqLen,
    )
    parameterCount = countParameters(model)
    print(f"Model parameters: {parameterCount:,}")
    print(f"Vocabulary size: {vocabSize:,}")

    for _ in range(profileWarmupSteps):
        trainStep(model, optimizer, inputs, labels, config)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    phaseMemory = {}

    def recordPhaseMemory(phaseName):
        stats = getCudaMemoryStats(device)
        if stats is not None:
            phaseMemory[phaseName] = stats

    artifacts = collect_memory_profile(
        step_fn=lambda: trainStep(
            model,
            optimizer,
            inputs,
            labels,
            config,
            probe=recordPhaseMemory,
        ),
        output_dir=outputDir,
        device=device,
    )
    profile = load_memory_profile(
        artifacts.trace_path,
        artifacts.memory_timeline_path,
        device=artifacts.device,
        peak_allocated_bytes=artifacts.peak_allocated_bytes,
        peak_reserved_bytes=artifacts.peak_reserved_bytes,
    )

    parameterBytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    gradientBytes = sum(
        parameter.grad.numel() * parameter.grad.element_size()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    optimizerStateBytes = getOptimizerStateBytes(optimizer)
    inputBytes = getTensorBytes(inputs)
    labelBytes = getTensorBytes(labels)

    print(f"Timeline peak memory: {formatBytes(profile.peak_memory_bytes)}")
    print(f"Profile trace: {artifacts.trace_path}")
    print(f"Memory timeline: {artifacts.memory_timeline_path}")

    del model, optimizer, inputs, labels
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    setSeed(config["seed"])
    model, optimizer, inputs, labels, _ = buildTrainingState(
        device,
        config,
        batchSize,
        seqLen,
    )
    timing = benchmark_training_step(
        step_fn=lambda timer: trainStep(
            model,
            optimizer,
            inputs,
            labels,
            config,
            timer=timer,
        ),
        device=device,
        warmup_steps=BENCHMARK_WARMUP_STEPS,
        measured_steps=MEASURED_STEPS,
    )
    write_timing(timing, outputDir / "gpt_timing.json")
    write_memory_visualizer(profile, outputDir / "gpt_memory.html", timing=timing)

    summary = buildSummary(
        variant,
        device,
        config,
        parameterCount,
        vocabSize,
        artifacts,
        profile,
        timing,
        parameterBytes,
        gradientBytes,
        optimizerStateBytes,
        inputBytes,
        labelBytes,
        getPeakRssBytes(),
        batchSize,
        seqLen,
        profileWarmupSteps,
        checkpointing,
        phaseMemory,
    )
    writeSummary(summary, outputDir / "summary.json")
    printSummary(summary, timing)
    print(f"Artifacts: {outputDir}")

    return summary


@app.function(
    image=image,
    gpu="B200",
    volumes={"/traces": volume},
    timeout=3600,
)
def profileRemote(
    variant: str = "baseline",
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    profile_warmup_steps: int = DEFAULT_PROFILE_WARMUP_STEPS,
    checkpointing: bool = False,
):
    outputDir = Path("/traces") / "b200" / variant
    summary = runProfiling(
        "cuda:0",
        variant,
        outputDir,
        seqLen=seq_len,
        batchSize=batch_size,
        profileWarmupSteps=profile_warmup_steps,
        checkpointing=checkpointing,
    )
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    variant: str = "baseline",
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    profile_warmup_steps: int = DEFAULT_PROFILE_WARMUP_STEPS,
    checkpointing: bool = False,
):
    summary = profileRemote.remote(
        variant,
        seq_len,
        batch_size,
        profile_warmup_steps,
        checkpointing,
    )
    print("B200 summary:")
    print(json.dumps(summary, indent=2))


def parseArgs():
    parser = argparse.ArgumentParser(
        description="Profile GPT-1 memory and timing on real TinyStories tokens"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--profile-warmup-steps",
        type=int,
        default=DEFAULT_PROFILE_WARMUP_STEPS,
    )
    parser.add_argument("--checkpointing", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parseArgs()
    if args.output_dir is None:
        deviceLabel = "cpu" if args.device == "cpu" else "cuda"
        outputDir = SCRIPT_DIR / "profiler_logs" / deviceLabel / args.variant
    else:
        outputDir = Path(args.output_dir)

    summary = runProfiling(
        args.device,
        args.variant,
        outputDir,
        seqLen=args.seq_len,
        batchSize=args.batch_size,
        profileWarmupSteps=args.profile_warmup_steps,
        checkpointing=args.checkpointing,
    )
    print(json.dumps(summary, indent=2))
