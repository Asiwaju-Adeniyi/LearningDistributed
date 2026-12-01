import argparse
import platform
import resource
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
# Under `modal run` the entrypoint may be mounted separately from the support
# files, which are placed in /root by the image below.
SUPPORT_DIR = SCRIPT_DIR if (SCRIPT_DIR / "config.py").exists() else Path("/root")
if str(SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(SUPPORT_DIR))

import modal
from torch.nn.utils import clip_grad_norm_

from config import getConfig
from model import buildGpt1, countParameters
from tokenizer import loadTokenizer


ONE_STEP_DATA_DIR = SUPPORT_DIR / "data" / "one_step"
TOKENS_FILE = ONE_STEP_DATA_DIR / "tokens.pt"
TOKENIZER_FILE = ONE_STEP_DATA_DIR / "tokenizer.json"

CONTEXT_LEN = 512
BATCH_SIZE = 1
FIXED_LEARNING_RATE = 2.5e-4


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "tokenizers")
    .add_local_file(str(SUPPORT_DIR / "config.py"), remote_path="/root/config.py")
    .add_local_file(str(SUPPORT_DIR / "model.py"), remote_path="/root/model.py")
    .add_local_file(str(SUPPORT_DIR / "tokenizer.py"), remote_path="/root/tokenizer.py")
    .add_local_file(str(TOKENIZER_FILE), remote_path="/root/data/one_step/tokenizer.json")
    .add_local_file(str(TOKENS_FILE), remote_path="/root/data/one_step/tokens.pt")
)

app = modal.App("gpt1-one-step")


def setSeed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def formatBytes(numBytes: int):
    return f"{numBytes / (1024 ** 3):.2f} GiB"


def getCpuPeakRssBytes():
    peakRss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(peakRss)
    return int(peakRss) * 1024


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


def runOneStep(deviceName: str):
    device = torch.device(deviceName)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    config = getConfig("paper", dataDir=str(ONE_STEP_DATA_DIR))
    setSeed(config["seed"])

    if device.type == "cuda":
        # Keep the step in true FP32 so CPU and GPU numbers mean the same thing.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        deviceIndex = device.index if device.index is not None else 0
        torch.cuda.set_device(deviceIndex)

    printDeviceInfo(device)
    print(f"Dropout: {config['dropout']}")
    print("Precision: FP32")

    tokenizer = loadTokenizer(config)
    vocabSize = tokenizer.get_vocab_size()
    if vocabSize != config["vocabSize"]:
        raise ValueError(
            f"Tokenizer vocabulary {vocabSize:,} does not match "
            f"config vocabulary {config['vocabSize']:,}"
        )

    tokens = torch.load(TOKENS_FILE, map_location="cpu", weights_only=True)
    if tokens.numel() < CONTEXT_LEN + 1:
        raise ValueError(
            f"{TOKENS_FILE} contains {tokens.numel():,} tokens; "
            f"need at least {CONTEXT_LEN + 1:,}"
        )
    if tokens.dtype != torch.long:
        raise ValueError(f"Expected int64 tokens, found {tokens.dtype}")

    chunk = tokens[: CONTEXT_LEN + 1].to(device)
    inputs = chunk[:-1].unsqueeze(0)
    labels = chunk[1:].unsqueeze(0)

    model = buildGpt1(config, vocabSize).to(device)
    model.train()
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("Model is not in FP32")

    parameterCount = countParameters(model)
    print(f"Model parameters: {parameterCount:,}")
    print(f"Batch shape: {tuple(inputs.shape)}")
    print(f"Tokens per step: {BATCH_SIZE * CONTEXT_LEN:,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=FIXED_LEARNING_RATE,
        betas=(config["beta1"], config["beta2"]),
        eps=config["eps"],
        weight_decay=config["weightDecay"],
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        print(
            "Allocated before step: "
            f"{formatBytes(torch.cuda.memory_allocated(device))}"
        )

    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    stepStart = time.perf_counter()
    _, loss = model(inputs, labels)
    loss.backward()
    gradientNorm = clip_grad_norm_(model.parameters(), config["gradClip"])
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stepSeconds = time.perf_counter() - stepStart

    lossValue = loss.item()
    gradientNormValue = float(gradientNorm)
    clipScale = min(1.0, config["gradClip"] / max(gradientNormValue, 1e-12))
    tokensPerSecond = (BATCH_SIZE * CONTEXT_LEN) / stepSeconds

    print(f"Loss: {lossValue:.6f}")
    print(f"Gradient norm before clipping: {gradientNormValue:.6f}")
    print(f"Clip scale applied: {clipScale:.6f}")
    print(f"Step time: {stepSeconds:.6f} s")
    print(f"Tokens/sec: {tokensPerSecond:,.2f}")

    if device.type == "cuda":
        peakAllocated = torch.cuda.max_memory_allocated(device)
        peakReserved = torch.cuda.max_memory_reserved(device)
        print(f"Peak allocated memory: {formatBytes(peakAllocated)}")
        print(f"Peak reserved memory: {formatBytes(peakReserved)}")
    else:
        peakAllocated = None
        peakReserved = None

    peakRss = getCpuPeakRssBytes()
    print(f"Peak process RSS: {formatBytes(peakRss)}")

    return {
        "device": str(device),
        "deviceName": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.machine()
        ),
        "torchVersion": torch.__version__,
        "cudaVersion": torch.version.cuda,
        "parameters": parameterCount,
        "vocabSize": vocabSize,
        "batchSize": BATCH_SIZE,
        "contextLen": CONTEXT_LEN,
        "learningRate": FIXED_LEARNING_RATE,
        "loss": lossValue,
        "gradientNorm": gradientNormValue,
        "clipScale": clipScale,
        "stepSeconds": stepSeconds,
        "tokensPerSecond": tokensPerSecond,
        "peakAllocatedBytes": peakAllocated,
        "peakReservedBytes": peakReserved,
        "peakRssBytes": peakRss,
    }


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
)
def runRemote():
    return runOneStep("cuda")


@app.local_entrypoint()
def main():
    results = runRemote.remote()
    print("B200 result:", results)


def parseArgs():
    parser = argparse.ArgumentParser(
        description="One-step GPT-1 check on real TinyStories tokens"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parseArgs()
    runOneStep(args.device)
