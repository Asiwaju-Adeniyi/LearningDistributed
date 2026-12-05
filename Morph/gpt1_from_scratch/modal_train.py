"""Prepare TinyStories and run GPT-1 DDP, ZeRO-1, ZeRO-2, or ZeRO-3 training on Modal."""

import json
import math
import os
from pathlib import Path
import subprocess

import modal


SUPPORT_DIR = Path(__file__).resolve().parent
VOLUME_NAME = "gpt1-training"
REMOTE_ROOT = "/root"
DATA_DIR = "/training/data"
WEIGHTS_DIR = "/training/weights"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "tokenizers==0.23.3",
        "datasets",
        "numpy",
        "tqdm",
    )
    .add_local_file(str(SUPPORT_DIR / "config.py"), remote_path=f"{REMOTE_ROOT}/config.py")
    .add_local_file(str(SUPPORT_DIR / "model.py"), remote_path=f"{REMOTE_ROOT}/model.py")
    .add_local_file(str(SUPPORT_DIR / "dataset.py"), remote_path=f"{REMOTE_ROOT}/dataset.py")
    .add_local_file(str(SUPPORT_DIR / "tokenizer.py"), remote_path=f"{REMOTE_ROOT}/tokenizer.py")
    .add_local_file(str(SUPPORT_DIR / "train.py"), remote_path=f"{REMOTE_ROOT}/train.py")
    .add_local_file(str(SUPPORT_DIR / "zero1.py"), remote_path=f"{REMOTE_ROOT}/zero1.py")
    .add_local_file(str(SUPPORT_DIR / "zero2.py"), remote_path=f"{REMOTE_ROOT}/zero2.py")
    .add_local_file(str(SUPPORT_DIR / "zero3.py"), remote_path=f"{REMOTE_ROOT}/zero3.py")
    .add_local_file(
        str(SUPPORT_DIR / "zero1_parity.py"),
        remote_path=f"{REMOTE_ROOT}/zero1_parity.py",
    )
    .add_local_file(
        str(SUPPORT_DIR / "zero2_parity.py"),
        remote_path=f"{REMOTE_ROOT}/zero2_parity.py",
    )
    .add_local_file(
        str(SUPPORT_DIR / "zero3_parity.py"),
        remote_path=f"{REMOTE_ROOT}/zero3_parity.py",
    )
    .add_local_file(
        str(SUPPORT_DIR / "distributed.py"),
        remote_path=f"{REMOTE_ROOT}/distributed.py",
    )
    .add_local_file(
        str(SUPPORT_DIR / "prepare_data.py"),
        remote_path=f"{REMOTE_ROOT}/prepare_data.py",
    )
    .add_local_file(
        str(SUPPORT_DIR / "profiling" / "allreduce_bench.py"),
        remote_path=f"{REMOTE_ROOT}/allreduce_bench.py",
    )
    .add_local_file(
        str(SUPPORT_DIR / "profiling" / "zero3_step_profile.py"),
        remote_path=f"{REMOTE_ROOT}/zero3_step_profile.py",
    )
)

app = modal.App("gpt1-training")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def trainingEnvironment():
    environment = os.environ.copy()
    environment.update(
        {
            "NCCL_DEBUG": "WARN",
            "NCCL_IB_DISABLE": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        }
    )
    return environment


def launchTraining(
    nproc: int,
    run_name: str,
    max_steps: int,
    epochs: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    warmup_steps: int,
    max_val_batches: int,
    log_every: int,
    val_every: int,
    save_every: int,
    resume: str,
    sample: bool,
    benchmark: bool = False,
    schedule_total_steps: int = 0,
    loss_log: str = "",
    zero1: bool = False,
    zero2: bool = False,
    zero3: bool = False,
):
    run_weights_dir = f"{WEIGHTS_DIR}/{run_name}"
    command = [
        "torchrun",
        "--standalone",
        f"--nproc-per-node={nproc}",
        "train.py",
        "--preset",
        "paper",
        "--data-dir",
        DATA_DIR,
        "--weights-dir",
        run_weights_dir,
        "--epochs",
        str(epochs),
        "--micro-batch-size",
        str(micro_batch_size),
        "--grad-accum-steps",
        str(grad_accum_steps),
        "--warmup-steps",
        str(warmup_steps),
        "--max-val-batches",
        str(max_val_batches),
        "--log-every",
        str(log_every),
        "--val-every",
        str(val_every),
        "--save-every",
        str(save_every),
    ]
    if max_steps > 0:
        command.extend(["--max-steps", str(max_steps)])
    if resume:
        command.extend(["--resume", resume])
    if benchmark:
        command.append("--benchmark")
    if zero1:
        command.append("--zero1")
    if zero2:
        command.append("--zero2")
    if zero3:
        command.append("--zero3")
    if schedule_total_steps > 0:
        command.extend(["--schedule-total-steps", str(schedule_total_steps)])
    if loss_log:
        command.extend(["--loss-log", loss_log])
    if not sample:
        command.append("--no-sample")

    environment = trainingEnvironment()

    try:
        subprocess.run(
            command,
            cwd=REMOTE_ROOT,
            env=environment,
            check=True,
        )
    finally:
        volume.commit()

    summaryPath = Path(run_weights_dir) / "run_summary.json"
    if summaryPath.exists():
        return summaryPath.read_text()
    return "Training finished without run_summary.json"


@app.function(
    image=image,
    cpu=32,
    memory=65536,
    timeout=10800,
    volumes={"/training": volume},
    retries=0,
)
def prepareData(force: bool = False):
    command = [
        "python",
        "prepare_data.py",
        "--preset",
        "paper",
        "--data-dir",
        DATA_DIR,
    ]
    if force:
        command.append("--force")

    subprocess.run(command, cwd=REMOTE_ROOT, check=True)
    volume.commit()

    metaPath = Path(DATA_DIR) / "meta.json"
    if metaPath.exists():
        return metaPath.read_text()
    return "Data preparation finished without meta.json"


@app.function(
    image=image,
    gpu="B200",
    cpu=16,
    memory=65536,
    timeout=1800,
    volumes={"/training": volume},
    retries=0,
)
def train1(
    run_name: str = "ref1",
    max_steps: int = 0,
    epochs: int = 1,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    warmup_steps: int = 2000,
    max_val_batches: int = 20,
    log_every: int = 50,
    val_every: int = 1000,
    save_every: int = 100000,
    resume: str = "",
    sample: bool = False,
    benchmark: bool = False,
    schedule_total_steps: int = 0,
    loss_log: str = "",
    zero1: bool = False,
    zero2: bool = False,
    zero3: bool = False,
):
    return launchTraining(
        1,
        run_name,
        max_steps,
        epochs,
        micro_batch_size,
        grad_accum_steps,
        warmup_steps,
        max_val_batches,
        log_every,
        val_every,
        save_every,
        resume,
        sample,
        benchmark,
        schedule_total_steps,
        loss_log,
        zero1=zero1,
        zero2=zero2,
        zero3=zero3,
    )


@app.function(
    image=image,
    gpu="B200:2",
    cpu=32,
    memory=65536,
    timeout=1800,
    volumes={"/training": volume},
    retries=0,
)
def train2(
    run_name: str = "smoke2",
    max_steps: int = 0,
    epochs: int = 1,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    warmup_steps: int = 2000,
    max_val_batches: int = 20,
    log_every: int = 50,
    val_every: int = 1000,
    save_every: int = 100000,
    resume: str = "",
    sample: bool = False,
    benchmark: bool = False,
    schedule_total_steps: int = 0,
    loss_log: str = "",
    zero1: bool = False,
    zero2: bool = False,
    zero3: bool = False,
):
    return launchTraining(
        2,
        run_name,
        max_steps,
        epochs,
        micro_batch_size,
        grad_accum_steps,
        warmup_steps,
        max_val_batches,
        log_every,
        val_every,
        save_every,
        resume,
        sample,
        benchmark,
        schedule_total_steps,
        loss_log,
        zero1=zero1,
        zero2=zero2,
        zero3=zero3,
    )


@app.function(
    image=image,
    gpu="B200:4",
    cpu=32,
    memory=65536,
    timeout=1800,
    volumes={"/training": volume},
    retries=0,
)
def train4(
    run_name: str = "scale4_b8",
    max_steps: int = 0,
    epochs: int = 1,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    warmup_steps: int = 2000,
    max_val_batches: int = 20,
    log_every: int = 50,
    val_every: int = 1000,
    save_every: int = 100000,
    resume: str = "",
    sample: bool = False,
    benchmark: bool = False,
    schedule_total_steps: int = 0,
    loss_log: str = "",
    zero1: bool = False,
    zero2: bool = False,
    zero3: bool = False,
):
    return launchTraining(
        4,
        run_name,
        max_steps,
        epochs,
        micro_batch_size,
        grad_accum_steps,
        warmup_steps,
        max_val_batches,
        log_every,
        val_every,
        save_every,
        resume,
        sample,
        benchmark,
        schedule_total_steps,
        loss_log,
        zero1=zero1,
        zero2=zero2,
        zero3=zero3,
    )


@app.function(
    image=image,
    gpu="B200:8",
    cpu=64,
    memory=131072,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def train8(
    run_name: str = "full",
    max_steps: int = 0,
    epochs: int = 1,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    warmup_steps: int = 2000,
    max_val_batches: int = 20,
    log_every: int = 50,
    val_every: int = 1000,
    save_every: int = 100000,
    resume: str = "",
    sample: bool = False,
    benchmark: bool = False,
    schedule_total_steps: int = 0,
    loss_log: str = "",
    zero1: bool = False,
    zero2: bool = False,
    zero3: bool = False,
):
    return launchTraining(
        8,
        run_name,
        max_steps,
        epochs,
        micro_batch_size,
        grad_accum_steps,
        warmup_steps,
        max_val_batches,
        log_every,
        val_every,
        save_every,
        resume,
        sample,
        benchmark,
        schedule_total_steps,
        loss_log,
        zero1=zero1,
        zero2=zero2,
        zero3=zero3,
    )


def readLossHistory(path: Path):
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if "loss" in record:
            records.append(record)
    return records


def compareLossHistories(left, right):
    leftLosses = [record["loss"] for record in left]
    rightLosses = [record["loss"] for record in right]
    count = min(len(leftLosses), len(rightLosses))
    if count == 0:
        return {
            "count": 0,
            "maxAbsoluteDifference": None,
            "maxRelativeDifference": None,
        }

    maxAbsoluteDifference = max(
        abs(leftLosses[index] - rightLosses[index])
        for index in range(count)
    )
    scale = max(max(abs(value) for value in leftLosses[:count]), 1e-12)
    return {
        "count": count,
        "maxAbsoluteDifference": maxAbsoluteDifference,
        "maxRelativeDifference": maxAbsoluteDifference / scale,
        "leftFinalLoss": leftLosses[count - 1],
        "rightFinalLoss": rightLosses[count - 1],
    }


@app.function(
    image=image,
    gpu="B200:2",
    cpu=32,
    memory=65536,
    timeout=1800,
    volumes={"/training": volume},
    retries=0,
)
def zero1Parity(
    steps: int = 5,
    micro_batch_size: int = 2,
    seq_len: int = 64,
    tolerance: float = 1e-4,
):
    """Run the DDP-vs-ZeRO-1 parity check with NCCL on two B200s."""
    outputPath = Path(f"{WEIGHTS_DIR}/zero1/parity.json")
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.unlink(missing_ok=True)

    command = [
        "torchrun",
        "--standalone",
        "--nproc-per-node=2",
        "zero1_parity.py",
        "--preset",
        "smoke",
        "--steps",
        str(steps),
        "--micro-batch-size",
        str(micro_batch_size),
        "--seq-len",
        str(seq_len),
        "--device",
        "cuda",
        "--output",
        str(outputPath),
        "--tolerance",
        str(tolerance),
    ]
    completed = subprocess.run(
        command,
        cwd=REMOTE_ROOT,
        env=trainingEnvironment(),
    )
    volume.commit()

    if outputPath.exists():
        result = json.loads(outputPath.read_text())
    else:
        result = {"error": "Parity output was not written"}
    result["returnCode"] = completed.returncode
    return result


@app.function(
    image=image,
    gpu="B200:2",
    cpu=32,
    memory=65536,
    timeout=1800,
    volumes={"/training": volume},
    retries=0,
)
def zero2Parity(
    steps: int = 5,
    micro_batch_size: int = 2,
    seq_len: int = 64,
    tolerance: float = 1e-4,
    bucket_bytes: int = 1024 * 1024,
):
    """Run the DDP / ZeRO-1 / ZeRO-2 parity check with NCCL on two B200s."""
    outputPath = Path(f"{WEIGHTS_DIR}/zero2/parity.json")
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.unlink(missing_ok=True)

    command = [
        "torchrun",
        "--standalone",
        "--nproc-per-node=2",
        "zero2_parity.py",
        "--preset",
        "smoke",
        "--steps",
        str(steps),
        "--micro-batch-size",
        str(micro_batch_size),
        "--seq-len",
        str(seq_len),
        "--device",
        "cuda",
        "--output",
        str(outputPath),
        "--tolerance",
        str(tolerance),
        "--bucket-bytes",
        str(bucket_bytes),
    ]
    completed = subprocess.run(
        command,
        cwd=REMOTE_ROOT,
        env=trainingEnvironment(),
    )
    volume.commit()

    if outputPath.exists():
        result = json.loads(outputPath.read_text())
    else:
        result = {"error": "Parity output was not written"}
    result["returnCode"] = completed.returncode
    return result


def runZero3ParityCommand(
    nproc: int,
    name: str,
    extraArgs,
):
    outputPath = Path(f"{WEIGHTS_DIR}/zero3/{name}.json")
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.unlink(missing_ok=True)

    command = [
        "torchrun",
        "--standalone",
        f"--nproc-per-node={nproc}",
        "zero3_parity.py",
        "--preset",
        "smoke",
        "--micro-batch-size",
        "2",
        "--seq-len",
        "64",
        "--device",
        "cuda",
        "--tolerance",
        "1e-4",
        "--output",
        str(outputPath),
    ]
    command.extend(extraArgs)
    completed = subprocess.run(
        command,
        cwd=REMOTE_ROOT,
        env=trainingEnvironment(),
    )
    result = None
    if outputPath.exists():
        result = json.loads(outputPath.read_text())
    return {
        "name": name,
        "nproc": nproc,
        "returnCode": completed.returncode,
        "result": result,
    }


@app.function(
    image=image,
    gpu="B200:2",
    cpu=32,
    memory=65536,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def zero3Parity(
    steps: int = 5,
    tolerance: float = 1e-4,
):
    """NCCL DDP-vs-ZeRO-3 parity plus cross-world-size checkpoint checks."""
    checkpointTwoRank = f"{WEIGHTS_DIR}/zero3/parity_2rank.pt"
    checkpointOneRank = f"{WEIGHTS_DIR}/zero3/parity_1rank.pt"
    Path(checkpointTwoRank).parent.mkdir(parents=True, exist_ok=True)

    runs = {}
    runs["twoRankParity"] = runZero3ParityCommand(
        2,
        "two_rank_parity",
        [
            "--steps",
            str(steps),
            "--tolerance",
            str(tolerance),
            "--save",
            checkpointTwoRank,
        ],
    )
    runs["twoToOneshardCheck"] = runZero3ParityCommand(
        1,
        "reshard_2_to_1",
        [
            "--steps",
            "0",
            "--tolerance",
            "1e-6",
            "--load",
            checkpointTwoRank,
        ],
    )
    runs["oneRankCreate"] = runZero3ParityCommand(
        1,
        "one_rank_create",
        [
            "--steps",
            "2",
            "--tolerance",
            str(tolerance),
            "--skip-reference",
            "--skip-gradient-probe",
            "--save",
            checkpointOneRank,
        ],
    )
    runs["oneToTwoShardCheck"] = runZero3ParityCommand(
        2,
        "reshard_1_to_2",
        [
            "--steps",
            "0",
            "--tolerance",
            "1e-6",
            "--load",
            checkpointOneRank,
        ],
    )

    checks = {}
    for name, run in runs.items():
        result = run.get("result") or {}
        checks[name] = {
            "returnCode": run["returnCode"],
            "passed": bool(result.get("passed", False)),
            "worldSize": result.get("worldSize"),
            "reshard": result.get("reshard"),
        }

    passed = all(
        check["returnCode"] == 0 and check["passed"]
        for check in checks.values()
    )
    result = {
        "config": {
            "worldSize": 2,
            "steps": steps,
            "tolerance": tolerance,
        },
        "checks": checks,
        "runs": runs,
        "passed": bool(passed),
    }

    outputPath = Path(f"{WEIGHTS_DIR}/zero3/parity.json")
    outputPath.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


def runEngineBenchmarkRun(
    nproc: int,
    run_name: str,
    max_steps: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    zero1: bool = False,
    zero2: bool = False,
    zero3: bool = False,
):
    run_weights_dir = Path(WEIGHTS_DIR) / run_name
    run_weights_dir.mkdir(parents=True, exist_ok=True)
    loss_log = run_weights_dir / "loss_history.jsonl"
    loss_log.unlink(missing_ok=True)

    summary_text = launchTraining(
        nproc=nproc,
        run_name=run_name,
        max_steps=max_steps,
        epochs=1,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        warmup_steps=10,
        max_val_batches=1,
        log_every=1,
        val_every=100000,
        save_every=100000,
        resume="",
        sample=False,
        benchmark=True,
        loss_log=str(loss_log),
        zero1=zero1,
        zero2=zero2,
        zero3=zero3,
    )
    return json.loads(summary_text), readLossHistory(loss_log)


@app.function(
    image=image,
    gpu="B200:8",
    cpu=64,
    memory=131072,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def zero1Benchmark(
    max_steps: int = 20,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    loss_tolerance: float = 1e-2,
):
    """Compare DDP and ZeRO-1 on the same 8-GPU workload."""
    runs = {}
    for mode, use_zero1 in (("ddp", False), ("zero1", True)):
        summary, lossHistory = runEngineBenchmarkRun(
            8,
            f"zero1_bench_{mode}",
            max_steps,
            micro_batch_size,
            grad_accum_steps,
            zero1=use_zero1,
        )
        runs[mode] = {
            "summary": summary,
            "lossHistory": lossHistory,
        }

    ddpSummary = runs["ddp"]["summary"]
    zero1Summary = runs["zero1"]["summary"]
    lossComparison = compareLossHistories(
        runs["ddp"]["lossHistory"],
        runs["zero1"]["lossHistory"],
    )

    def savings(field):
        ddpValue = ddpSummary.get(field)
        zero1Value = zero1Summary.get(field)
        if ddpValue is None or zero1Value is None:
            return None
        return ddpValue - zero1Value

    ddpTokensPerSecond = ddpSummary.get("steadyTokensPerSecond") or 0.0
    zero1TokensPerSecond = zero1Summary.get("steadyTokensPerSecond") or 0.0
    parameters = ddpSummary.get("parameters")
    optimizerShardNumel = zero1Summary.get("optimizerShardNumel")

    comparison = {
        "parameters": parameters,
        "optimizerShardNumel": optimizerShardNumel,
        "expectedShardNumel": (
            math.ceil(parameters / 8) if parameters else None
        ),
        "loss": lossComparison,
        "lossWithinTolerance": (
            lossComparison.get("maxRelativeDifference") is not None
            and lossComparison["maxRelativeDifference"] <= loss_tolerance
        ),
        "zero1Active": bool(zero1Summary.get("zero1")),
        "ddpIsDdp": not bool(ddpSummary.get("zero1")),
        "shardMatchesExpected": (
            parameters is not None
            and optimizerShardNumel is not None
            and optimizerShardNumel == math.ceil(parameters / 8)
        ),
        "steadyTokensPerSecondRatio": (
            zero1TokensPerSecond / ddpTokensPerSecond
            if ddpTokensPerSecond > 0
            else None
        ),
        "peakAllocatedSavingsBytes": savings("peakAllocatedBytes"),
        "peakReservedSavingsBytes": savings("peakReservedBytes"),
    }
    comparison["passed"] = bool(
        comparison["lossWithinTolerance"]
        and comparison["zero1Active"]
        and comparison["ddpIsDdp"]
        and comparison["shardMatchesExpected"]
    )

    result = {
        "config": {
            "worldSize": 8,
            "maxSteps": max_steps,
            "microBatchSize": micro_batch_size,
            "gradAccumSteps": grad_accum_steps,
            "lossTolerance": loss_tolerance,
        },
        "runs": runs,
        "comparison": comparison,
    }

    outputPath = Path(f"{WEIGHTS_DIR}/zero1/benchmark.json")
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.function(
    image=image,
    gpu="B200:8",
    cpu=64,
    memory=131072,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def zero2Benchmark(
    max_steps: int = 20,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    loss_tolerance: float = 1e-2,
):
    """Compare DDP, ZeRO-1, and ZeRO-2 on the same 8-GPU workload."""
    runs = {}
    for mode, use_zero1, use_zero2 in (
        ("ddp", False, False),
        ("zero1", True, False),
        ("zero2", False, True),
    ):
        summary, lossHistory = runEngineBenchmarkRun(
            8,
            f"zero2_bench_{mode}",
            max_steps,
            micro_batch_size,
            grad_accum_steps,
            zero1=use_zero1,
            zero2=use_zero2,
        )
        runs[mode] = {
            "summary": summary,
            "lossHistory": lossHistory,
        }

    ddpSummary = runs["ddp"]["summary"]
    zero1Summary = runs["zero1"]["summary"]
    zero2Summary = runs["zero2"]["summary"]

    lossComparisons = {
        "zero1VsDdp": compareLossHistories(
            runs["ddp"]["lossHistory"],
            runs["zero1"]["lossHistory"],
        ),
        "zero2VsDdp": compareLossHistories(
            runs["ddp"]["lossHistory"],
            runs["zero2"]["lossHistory"],
        ),
        "zero2VsZero1": compareLossHistories(
            runs["zero1"]["lossHistory"],
            runs["zero2"]["lossHistory"],
        ),
    }

    def savings(referenceSummary, field):
        referenceValue = referenceSummary.get(field)
        zero2Value = zero2Summary.get(field)
        if referenceValue is None or zero2Value is None:
            return None
        return referenceValue - zero2Value

    def ratio(referenceSummary, field):
        referenceValue = referenceSummary.get(field) or 0.0
        zero2Value = zero2Summary.get(field) or 0.0
        if referenceValue <= 0:
            return None
        return zero2Value / referenceValue

    parameters = ddpSummary.get("parameters")
    zero2ShardNumel = zero2Summary.get("optimizerShardNumel")
    zero2BucketNumel = zero2Summary.get("zero2BucketNumel") or []
    zero2PaddedNumel = sum(zero2BucketNumel) if zero2BucketNumel else None
    expectedZero2ShardNumel = (
        zero2PaddedNumel // 8 if zero2PaddedNumel is not None else None
    )
    lossWithinTolerance = all(
        comparison.get("maxRelativeDifference") is not None
        and comparison["maxRelativeDifference"] <= loss_tolerance
        for comparison in lossComparisons.values()
    )

    comparison = {
        "parameters": parameters,
        "loss": lossComparisons,
        "lossWithinTolerance": lossWithinTolerance,
        "ddpIsDdp": (
            not bool(ddpSummary.get("zero1"))
            and not bool(ddpSummary.get("zero2"))
        ),
        "zero1Active": bool(zero1Summary.get("zero1")),
        "zero2Active": bool(zero2Summary.get("zero2")),
        "zero2BucketNumel": zero2BucketNumel,
        "zero2BucketCount": len(zero2BucketNumel),
        "zero2PaddedNumel": zero2PaddedNumel,
        "zero2PaddingOverheadNumel": (
            zero2PaddedNumel - parameters
            if zero2PaddedNumel is not None and parameters is not None
            else None
        ),
        "zero2ShardNumel": zero2ShardNumel,
        "expectedZero2ShardNumel": expectedZero2ShardNumel,
        "zero2ShardMatchesExpected": (
            zero2ShardNumel is not None
            and expectedZero2ShardNumel is not None
            and zero2ShardNumel == expectedZero2ShardNumel
        ),
        "peakAllocatedSavingsVsDdpBytes": savings(
            ddpSummary, "peakAllocatedBytes"
        ),
        "peakAllocatedSavingsVsZero1Bytes": savings(
            zero1Summary, "peakAllocatedBytes"
        ),
        "peakReservedSavingsVsDdpBytes": savings(
            ddpSummary, "peakReservedBytes"
        ),
        "peakReservedSavingsVsZero1Bytes": savings(
            zero1Summary, "peakReservedBytes"
        ),
        "zero2TokensPerSecondRatioVsDdp": ratio(
            ddpSummary, "steadyTokensPerSecond"
        ),
        "zero2TokensPerSecondRatioVsZero1": ratio(
            zero1Summary, "steadyTokensPerSecond"
        ),
        "zero2StepTimeRatioVsDdp": ratio(
            ddpSummary, "steadyMeanStepMs"
        ),
        "zero2StepTimeRatioVsZero1": ratio(
            zero1Summary, "steadyMeanStepMs"
        ),
    }
    comparison["passed"] = bool(
        comparison["lossWithinTolerance"]
        and comparison["zero1Active"]
        and comparison["zero2Active"]
        and comparison["ddpIsDdp"]
        and comparison["zero2ShardMatchesExpected"]
    )

    result = {
        "config": {
            "worldSize": 8,
            "maxSteps": max_steps,
            "microBatchSize": micro_batch_size,
            "gradAccumSteps": grad_accum_steps,
            "lossTolerance": loss_tolerance,
        },
        "runs": runs,
        "comparison": comparison,
    }

    outputPath = Path(f"{WEIGHTS_DIR}/zero2/benchmark.json")
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.function(
    image=image,
    gpu="B200:8",
    cpu=64,
    memory=131072,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def zero3Profile():
    """Profile the ZeRO-3 step to separate NCCL latency from compute."""
    completed = subprocess.run(
        [
            "torchrun",
            "--standalone",
            "--nproc-per-node=8",
            "zero3_step_profile.py",
        ],
        cwd=REMOTE_ROOT,
        env=trainingEnvironment(),
    )
    return {"returnCode": completed.returncode}


@app.function(
    image=image,
    gpu="B200:8",
    cpu=64,
    memory=131072,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def zero3Benchmark(
    max_steps: int = 20,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    loss_tolerance: float = 1e-2,
):
    """Compare DDP, ZeRO-1, ZeRO-2, and ZeRO-3 on the same 8-GPU workload."""
    runs = {}
    for mode, use_zero1, use_zero2, use_zero3 in (
        ("ddp", False, False, False),
        ("zero1", True, False, False),
        ("zero2", False, True, False),
        ("zero3", False, False, True),
    ):
        summary, lossHistory = runEngineBenchmarkRun(
            8,
            f"zero3_bench_{mode}",
            max_steps,
            micro_batch_size,
            grad_accum_steps,
            zero1=use_zero1,
            zero2=use_zero2,
            zero3=use_zero3,
        )
        runs[mode] = {
            "summary": summary,
            "lossHistory": lossHistory,
        }

    ddpSummary = runs["ddp"]["summary"]
    zero1Summary = runs["zero1"]["summary"]
    zero2Summary = runs["zero2"]["summary"]
    zero3Summary = runs["zero3"]["summary"]

    lossComparisons = {
        "zero3VsDdp": compareLossHistories(
            runs["ddp"]["lossHistory"],
            runs["zero3"]["lossHistory"],
        ),
        "zero3VsZero1": compareLossHistories(
            runs["zero1"]["lossHistory"],
            runs["zero3"]["lossHistory"],
        ),
        "zero3VsZero2": compareLossHistories(
            runs["zero2"]["lossHistory"],
            runs["zero3"]["lossHistory"],
        ),
    }

    def savings(referenceSummary, field):
        referenceValue = referenceSummary.get(field)
        zero3Value = zero3Summary.get(field)
        if referenceValue is None or zero3Value is None:
            return None
        return referenceValue - zero3Value

    def ratio(referenceSummary, field):
        referenceValue = referenceSummary.get(field) or 0.0
        zero3Value = zero3Summary.get(field) or 0.0
        if referenceValue <= 0:
            return None
        return zero3Value / referenceValue

    parameters = ddpSummary.get("parameters")
    shardedFullNumel = zero3Summary.get("zero3ShardedFullNumel")
    replicatedNumel = zero3Summary.get("zero3ReplicatedNumel")
    paddingNumel = zero3Summary.get("zero3PaddingNumel")
    zero3ShardNumel = zero3Summary.get("optimizerShardNumel")
    expectedZero3ShardNumel = (
        (shardedFullNumel + paddingNumel) // 8
        if shardedFullNumel is not None and paddingNumel is not None
        else None
    )
    lossWithinTolerance = all(
        comparison.get("maxRelativeDifference") is not None
        and comparison["maxRelativeDifference"] <= loss_tolerance
        for comparison in lossComparisons.values()
    )
    parameterPartitionMatches = (
        parameters is not None
        and shardedFullNumel is not None
        and replicatedNumel is not None
        and shardedFullNumel + replicatedNumel == parameters
    )
    shardMatchesExpected = (
        zero3ShardNumel is not None
        and expectedZero3ShardNumel is not None
        and zero3ShardNumel == expectedZero3ShardNumel
    )

    comparison = {
        "parameters": parameters,
        "loss": lossComparisons,
        "lossWithinTolerance": lossWithinTolerance,
        "ddpIsDdp": (
            not bool(ddpSummary.get("zero1"))
            and not bool(ddpSummary.get("zero2"))
            and not bool(ddpSummary.get("zero3"))
        ),
        "zero1Active": bool(zero1Summary.get("zero1")),
        "zero2Active": bool(zero2Summary.get("zero2")),
        "zero3Active": bool(zero3Summary.get("zero3")),
        "zero3ShardedFullNumel": shardedFullNumel,
        "zero3ReplicatedNumel": replicatedNumel,
        "zero3PaddingNumel": paddingNumel,
        "zero3ShardNumel": zero3ShardNumel,
        "expectedZero3ShardNumel": expectedZero3ShardNumel,
        "zero3ParameterPartitionMatches": parameterPartitionMatches,
        "zero3ShardMatchesExpected": shardMatchesExpected,
        "peakAllocatedSavingsVsDdpBytes": savings(
            ddpSummary, "peakAllocatedBytes"
        ),
        "peakAllocatedSavingsVsZero1Bytes": savings(
            zero1Summary, "peakAllocatedBytes"
        ),
        "peakAllocatedSavingsVsZero2Bytes": savings(
            zero2Summary, "peakAllocatedBytes"
        ),
        "peakReservedSavingsVsDdpBytes": savings(
            ddpSummary, "peakReservedBytes"
        ),
        "peakReservedSavingsVsZero1Bytes": savings(
            zero1Summary, "peakReservedBytes"
        ),
        "peakReservedSavingsVsZero2Bytes": savings(
            zero2Summary, "peakReservedBytes"
        ),
        "zero3TokensPerSecondRatioVsDdp": ratio(
            ddpSummary, "steadyTokensPerSecond"
        ),
        "zero3TokensPerSecondRatioVsZero1": ratio(
            zero1Summary, "steadyTokensPerSecond"
        ),
        "zero3TokensPerSecondRatioVsZero2": ratio(
            zero2Summary, "steadyTokensPerSecond"
        ),
        "zero3StepTimeRatioVsDdp": ratio(
            ddpSummary, "steadyMeanStepMs"
        ),
        "zero3StepTimeRatioVsZero1": ratio(
            zero1Summary, "steadyMeanStepMs"
        ),
        "zero3StepTimeRatioVsZero2": ratio(
            zero2Summary, "steadyMeanStepMs"
        ),
    }
    comparison["passed"] = bool(
        comparison["lossWithinTolerance"]
        and comparison["zero1Active"]
        and comparison["zero2Active"]
        and comparison["zero3Active"]
        and comparison["ddpIsDdp"]
        and comparison["zero3ParameterPartitionMatches"]
        and comparison["zero3ShardMatchesExpected"]
    )

    result = {
        "config": {
            "worldSize": 8,
            "maxSteps": max_steps,
            "microBatchSize": micro_batch_size,
            "gradAccumSteps": grad_accum_steps,
            "lossTolerance": loss_tolerance,
        },
        "runs": runs,
        "comparison": comparison,
    }

    outputPath = Path(f"{WEIGHTS_DIR}/zero3/benchmark.json")
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


MICRO_BATCHES = (1, 2, 4, 8, 16, 32, 64)
ACCUM_CONFIGS = ((1, 8), (2, 4), (4, 2))


def benchmarkSteps(micro_batch_size: int) -> int:
    return 100 if micro_batch_size <= 8 else 50


def runBenchmarkConfig(
    nproc: int,
    run_name: str,
    max_steps: int,
    micro_batch_size: int,
    grad_accum_steps: int,
):
    try:
        summary = launchTraining(
            nproc,
            run_name,
            max_steps=max_steps,
            epochs=1,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            warmup_steps=10,
            max_val_batches=1,
            log_every=10,
            val_every=100000,
            save_every=100000,
            resume="",
            sample=False,
            benchmark=True,
        )
        return json.loads(summary)
    except Exception as error:
        return {"error": repr(error)}


@app.function(
    image=image,
    gpu="B200",
    cpu=16,
    memory=65536,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def sweep1():
    results = {}
    configs = [
        (f"sweep1_b{micro_batch_size}", micro_batch_size, 1, benchmarkSteps(micro_batch_size))
        for micro_batch_size in MICRO_BATCHES
    ]
    configs.append(("sweep1_b8_a8", 8, 8, 100))

    for run_name, micro_batch_size, grad_accum_steps, max_steps in configs:
        results[run_name] = runBenchmarkConfig(
            1,
            run_name,
            max_steps,
            micro_batch_size,
            grad_accum_steps,
        )

    output_dir = Path(f"{WEIGHTS_DIR}/sweep")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sweep1_summary.json"
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    volume.commit()
    return results


@app.function(
    image=image,
    gpu="B200:8",
    cpu=64,
    memory=131072,
    timeout=3600,
    volumes={"/training": volume},
    retries=0,
)
def sweep8():
    output_dir = Path(f"{WEIGHTS_DIR}/sweep")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {"micro": {}, "accum": {}, "allreduce": None, "prefix": None}

    for micro_batch_size in MICRO_BATCHES:
        run_name = f"sweep8_b{micro_batch_size}"
        results["micro"][run_name] = runBenchmarkConfig(
            8,
            run_name,
            benchmarkSteps(micro_batch_size),
            micro_batch_size,
            1,
        )

    for micro_batch_size, grad_accum_steps in ACCUM_CONFIGS:
        run_name = f"sweep8_b{micro_batch_size}_a{grad_accum_steps}"
        results["accum"][run_name] = runBenchmarkConfig(
            8,
            run_name,
            50,
            micro_batch_size,
            grad_accum_steps,
        )

    allreduce_path = output_dir / "allreduce.json"
    try:
        subprocess.run(
            [
                "torchrun",
                "--standalone",
                "--nproc-per-node=8",
                "allreduce_bench.py",
                "--output",
                str(allreduce_path),
            ],
            cwd=REMOTE_ROOT,
            env=trainingEnvironment(),
            check=True,
        )
        results["allreduce"] = json.loads(allreduce_path.read_text())
    except Exception as error:
        results["allreduce"] = {"error": repr(error)}
    volume.commit()

    # Run the prefix last so its loss lines are the newest entries in the
    # app log; the sweep summaries live in the volume either way.
    loss_log = f"{WEIGHTS_DIR}/prefix/loss_history.jsonl"
    Path(loss_log).unlink(missing_ok=True)
    try:
        prefixSummary = launchTraining(
            8,
            "prefix",
            max_steps=1000,
            epochs=1,
            micro_batch_size=8,
            grad_accum_steps=1,
            warmup_steps=2000,
            max_val_batches=20,
            log_every=50,
            val_every=1000,
            save_every=100000,
            resume="",
            sample=False,
            benchmark=False,
            schedule_total_steps=14108,
            loss_log=loss_log,
        )
        results["prefix"] = json.loads(prefixSummary)
    except Exception as error:
        results["prefix"] = {"error": repr(error)}

    output_path = output_dir / "sweep8_summary.json"
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    volume.commit()
    return results


def saveLocalSummary(name: str, payload, subdir: str = "ddp"):
    path = Path(__file__).resolve().parent / "profiler_logs" / subdir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {path}")


@app.local_entrypoint()
def main(
    mode: str = "prepare",
    max_steps: int = 0,
    epochs: int = 1,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 1,
    warmup_steps: int = 2000,
    max_val_batches: int = 20,
    log_every: int = 50,
    val_every: int = 1000,
    save_every: int = 100000,
    resume: str = "",
    sample: bool = False,
    force: bool = False,
):
    trainingArgs = {
        "max_steps": max_steps,
        "epochs": epochs,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "warmup_steps": warmup_steps,
        "max_val_batches": max_val_batches,
        "log_every": log_every,
        "val_every": val_every,
        "save_every": save_every,
        "resume": resume,
        "sample": sample,
    }

    if mode == "prepare":
        print(prepareData.remote(force=force))
    elif mode == "ref1":
        print(train1.remote(run_name="ref1", **trainingArgs))
    elif mode == "smoke2":
        print(train2.remote(run_name="smoke2", **trainingArgs))
    elif mode == "smoke8":
        print(train8.remote(run_name="smoke8", **trainingArgs))
    elif mode == "full":
        print(train8.remote(run_name="full", **trainingArgs))
    elif mode == "zero1full":
        print(train8.remote(run_name="full_zero1", zero1=True, **trainingArgs))
    elif mode == "zero2full":
        print(train8.remote(run_name="full_zero2", zero2=True, **trainingArgs))
    elif mode == "zero3full":
        print(train8.remote(run_name="full_zero3", zero3=True, **trainingArgs))
    elif mode == "zero1parity":
        result = zero1Parity.remote()
        saveLocalSummary("zero1_parity.json", result, subdir="zero1")
        print(json.dumps(result, indent=2))
    elif mode == "zero2parity":
        result = zero2Parity.remote()
        saveLocalSummary("zero2_parity.json", result, subdir="zero2")
        print(json.dumps(result, indent=2))
    elif mode == "zero3parity":
        result = zero3Parity.remote()
        saveLocalSummary("zero3_parity.json", result, subdir="zero3")
        print(json.dumps(result, indent=2))
    elif mode == "zero1bench":
        result = zero1Benchmark.remote()
        saveLocalSummary("zero1_benchmark.json", result, subdir="zero1")
        print(json.dumps(result, indent=2))
    elif mode == "zero2bench":
        result = zero2Benchmark.remote()
        saveLocalSummary("zero2_benchmark.json", result, subdir="zero2")
        print(json.dumps(result, indent=2))
    elif mode == "zero3bench":
        result = zero3Benchmark.remote()
        saveLocalSummary("zero3_benchmark.json", result, subdir="zero3")
        print(json.dumps(result, indent=2))
    elif mode == "zero3profile":
        print(zero3Profile.remote())
    elif mode == "sweep1":
        result = sweep1.remote()
        saveLocalSummary("sweep1_summary.json", result)
        print(json.dumps(result, indent=2))
    elif mode == "sweep8":
        result = sweep8.remote()
        saveLocalSummary("sweep8_summary.json", result)
        print(json.dumps(result, indent=2))
    elif mode == "scale2":
        summary = train2.remote(
            run_name="scale2_b8",
            max_steps=100,
            epochs=1,
            micro_batch_size=8,
            grad_accum_steps=1,
            warmup_steps=10,
            max_val_batches=1,
            log_every=25,
            val_every=100000,
            save_every=100000,
            resume="",
            sample=False,
            benchmark=True,
        )
        saveLocalSummary("scale2.json", json.loads(summary))
        print(summary)
    elif mode == "scale4":
        summary = train4.remote(
            run_name="scale4_b8",
            max_steps=100,
            epochs=1,
            micro_batch_size=8,
            grad_accum_steps=1,
            warmup_steps=10,
            max_val_batches=1,
            log_every=25,
            val_every=100000,
            save_every=100000,
            resume="",
            sample=False,
            benchmark=True,
        )
        saveLocalSummary("scale4.json", json.loads(summary))
        print(summary)
    else:
        raise ValueError(
            "mode must be one of: prepare, ref1, smoke2, smoke8, full, "
            "zero1full, zero2full, zero3full, zero1parity, zero2parity, "
            "zero3parity, zero3profile, zero1bench, zero2bench, zero3bench, sweep1, "
            "sweep8, scale2, scale4"
        )
