"""Small distributed-training helpers for single-node DDP."""

from datetime import timedelta
import os

import torch
import torch.distributed as dist


def getRank() -> int:
    return int(os.environ.get("RANK", "0"))


def getLocalRank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def getWorldSize() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def isDistributed() -> bool:
    return getWorldSize() > 1


def isMainProcess() -> bool:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return getRank() == 0


def setupDistributed(preferredDevice=None):
    """Initialize the process group and return (device, rank, world size).

    torchrun sets RANK, LOCAL_RANK, and WORLD_SIZE. Without torchrun this
    falls back to the normal single-process device selection.
    """

    worldSize = getWorldSize()
    rank = getRank()
    localRank = getLocalRank()

    if worldSize > 1:
        if torch.cuda.is_available():
            deviceCount = torch.cuda.device_count()
            if localRank >= deviceCount:
                raise ValueError(
                    f"LOCAL_RANK {localRank} is out of range for "
                    f"{deviceCount} visible CUDA device(s)"
                )
            torch.cuda.set_device(localRank)
            device = torch.device("cuda", localRank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"

        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                timeout=timedelta(minutes=30),
            )
        return device, rank, worldSize

    if preferredDevice is not None:
        device = torch.device(preferredDevice)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    return device, rank, worldSize


def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def meanAcrossRanks(value: float, device) -> float:
    if not isDistributed():
        return value

    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item() / getWorldSize()


def unwrapModel(model):
    return model.module if hasattr(model, "module") else model


def cleanupDistributed():
    if dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()
