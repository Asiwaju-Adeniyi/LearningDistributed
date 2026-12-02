"""Prepare TinyStories and run GPT-1 DDP training on Modal."""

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
    .add_local_file(
        str(SUPPORT_DIR / "distributed.py"),
        remote_path=f"{REMOTE_ROOT}/distributed.py",
    )
    .add_local_file(
        str(SUPPORT_DIR / "prepare_data.py"),
        remote_path=f"{REMOTE_ROOT}/prepare_data.py",
    )
)

app = modal.App("gpt1-training")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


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
    if not sample:
        command.append("--no-sample")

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
    )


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
    else:
        raise ValueError(
            "mode must be one of: prepare, ref1, smoke2, smoke8, full"
        )
