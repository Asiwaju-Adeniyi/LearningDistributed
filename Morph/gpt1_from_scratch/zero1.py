"""ZeRO stage 1: shard optimizer state across data-parallel ranks.

Parameters and gradients stay replicated on every rank. Each rank owns one
contiguous slice of a single flat parameter buffer and keeps Adam's exp_avg /
exp_avg_sq only for that slice. After backward the gradients are
reduce-scattered so each rank receives the summed gradient for its slice;
after the local Adam update the parameter slices are all-gathered so every
rank has the full weights again.

Communication volume per step matches DDP's all-reduce:

    reduce-scatter(Psi) + all-gather(Psi) = 2 * Psi * (N - 1) / N per rank

The only numerical difference from DDP is floating-point reduction order.
"""

from dataclasses import dataclass
import math

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class ParameterInfo:
    name: str
    shape: torch.Size
    numel: int
    offset: int


class Zero1Engine:
    """Data-parallel trainer with optimizer state partitioned across ranks."""

    def __init__(
        self,
        model,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weightDecay: float = 0.0,
        distributed: bool = True,
    ):
        namedParameters = [
            (name, parameter) for name, parameter in model.named_parameters()
        ]
        if not namedParameters:
            raise ValueError("Cannot shard a model with no parameters")

        devices = {parameter.device for _, parameter in namedParameters}
        dtypes = {parameter.dtype for _, parameter in namedParameters}
        if len(devices) != 1:
            raise ValueError(f"Expected all parameters on one device, found {devices}")
        if len(dtypes) != 1:
            raise ValueError(f"Expected all parameters to share a dtype, found {dtypes}")

        dtype = next(iter(dtypes))
        if dtype != torch.float32:
            raise ValueError(
                "Zero1Engine currently supports float32 parameters only, "
                f"got {dtype}"
            )
        device = next(iter(devices))

        self.model = model
        self.distributed = distributed
        if distributed:
            if not (dist.is_available() and dist.is_initialized()):
                raise RuntimeError(
                    "distributed=True requires an initialized process group"
                )
            self.worldSize = dist.get_world_size()
            self.rank = dist.get_rank()
            self.useNativeCollectives = "nccl" in str(dist.get_backend()).lower()
        else:
            self.worldSize = 1
            self.rank = 0
            self.useNativeCollectives = False

        self.totalNumel = sum(
            parameter.numel() for _, parameter in namedParameters
        )
        self.chunkSize = (
            self.totalNumel + self.worldSize - 1
        ) // self.worldSize
        self.paddedNumel = self.chunkSize * self.worldSize

        # One flat buffer is the real parameter storage. Every module
        # parameter becomes a view into it, so there is no second copy of the
        # model weights.
        self.flatParam = torch.zeros(
            self.paddedNumel,
            dtype=dtype,
            device=device,
        )
        parameterInfos = []
        offset = 0
        for name, parameter in namedParameters:
            numel = parameter.numel()
            self.flatParam[offset:offset + numel].copy_(
                parameter.detach().reshape(-1)
            )
            parameter.data = self.flatParam[
                offset:offset + numel
            ].view(parameter.shape)
            parameterInfos.append(
                ParameterInfo(name, parameter.shape, numel, offset)
            )
            offset += numel

        # Same trick as DDP's gradient_as_bucket_view=True: point each
        # parameter's .grad at a view of one flat gradient buffer. Autograd
        # accumulates into the view in place during backward.
        self.flatGrad = torch.zeros(
            self.paddedNumel,
            dtype=dtype,
            device=device,
        )
        for info, (_, parameter) in zip(parameterInfos, namedParameters):
            parameter.grad = self.flatGrad[
                info.offset:info.offset + info.numel
            ].view(info.shape)

        self.parameterInfos = parameterInfos
        self.parameterNames = [info.name for info in parameterInfos]

        self.shardStart = self.rank * self.chunkSize
        self.shardEnd = self.shardStart + self.chunkSize
        self.paramShard = self.flatParam[self.shardStart:self.shardEnd]
        self.gradShard = (
            torch.zeros(self.chunkSize, dtype=dtype, device=device)
            if self.worldSize > 1
            else self.flatGrad
        )

        self.expAvg = torch.zeros(self.chunkSize, dtype=dtype, device=device)
        self.expAvgSq = torch.zeros(self.chunkSize, dtype=dtype, device=device)
        self.stepCount = 0
        self._gradientsReduced = False

        # torch.optim-style attribute so the existing setLearningRate helper
        # works without a special case.
        self.param_groups = [
            {
                "lr": lr,
                "betas": tuple(betas),
                "eps": eps,
                "weight_decay": weightDecay,
            }
        ]

    @property
    def shardNumel(self):
        return self.chunkSize

    def zeroGrad(self):
        """Clear the flat gradient buffer.

        optimizer.zero_grad(set_to_none=True) would drop the .grad views, so
        the engine owns zeroing instead.
        """
        self.flatGrad.zero_()
        self._gradientsReduced = False

    def reduceScatterGradients(self):
        """Sum gradients across ranks and keep only this rank's slice."""
        if self.worldSize == 1:
            return

        if self._gradientsReduced:
            raise RuntimeError(
                "Gradients were already reduce-scattered; "
                "call zeroGrad() before the next optimizer step"
            )

        if self.useNativeCollectives:
            dist.reduce_scatter_tensor(
                self.gradShard,
                self.flatGrad,
                op=dist.ReduceOp.SUM,
            )
        else:
            # Gloo fallback: all-reduce the full buffer, then slice.
            dist.all_reduce(self.flatGrad, op=dist.ReduceOp.SUM)
            self.gradShard.copy_(
                self.flatGrad[self.shardStart:self.shardEnd]
            )

        # DDP averages gradients; reduce-scatter sums them.
        self.gradShard.div_(self.worldSize)
        self._gradientsReduced = True

    def _requireReducedGradients(self):
        if self.worldSize > 1 and not self._gradientsReduced:
            raise RuntimeError(
                "Gradients must be reduce-scattered before clipping or "
                "stepping; call reduceScatterGradients() first"
            )

    def clipGradNorm(self, maxNorm):
        """Clip the sharded gradient by the global norm.

        Returns the pre-clip norm, matching clip_grad_norm_'s return value.
        """
        self._requireReducedGradients()
        localSquaredNorm = self.gradShard.pow(2).sum()
        if self.worldSize > 1:
            dist.all_reduce(localSquaredNorm, op=dist.ReduceOp.SUM)
        totalNorm = localSquaredNorm.sqrt()

        if maxNorm is None or maxNorm <= 0:
            return totalNorm

        clipCoefficient = torch.clamp(maxNorm / (totalNorm + 1e-6), max=1.0)
        self.gradShard.mul_(clipCoefficient)
        return totalNorm

    def step(self):
        """Run Adam on the owned slice, then synchronize full parameters."""
        self._requireReducedGradients()
        group = self.param_groups[0]
        learningRate = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        weightDecay = group["weight_decay"]

        self.stepCount += 1
        gradient = self.gradShard
        if weightDecay != 0.0:
            # torch.optim.Adam uses L2 regularization, not decoupled decay.
            gradient.add_(self.paramShard, alpha=weightDecay)

        self.expAvg.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
        self.expAvgSq.mul_(beta2).addcmul_(
            gradient,
            gradient,
            value=1.0 - beta2,
        )

        biasCorrection1 = 1.0 - beta1 ** self.stepCount
        biasCorrection2 = 1.0 - beta2 ** self.stepCount
        denominator = (
            self.expAvgSq.sqrt() / math.sqrt(biasCorrection2)
        ).add_(eps)
        stepSize = learningRate / biasCorrection1
        self.paramShard.addcdiv_(
            self.expAvg,
            denominator,
            value=-stepSize,
        )

        self._allGatherParameters()

    def setLearningRate(self, learningRate: float):
        self.param_groups[0]["lr"] = learningRate

    def _allGatherParameters(self):
        if self.worldSize == 1:
            return

        if self.useNativeCollectives:
            # Reuse the gradient buffer as the gather destination. The
            # gradients were consumed by the optimizer step above; the next
            # zeroGrad clears this buffer before backward.
            dist.all_gather_into_tensor(self.flatGrad, self.paramShard)
            self.flatParam.copy_(self.flatGrad)
        else:
            gatheredShards = [
                torch.empty_like(self.paramShard)
                for _ in range(self.worldSize)
            ]
            dist.all_gather(gatheredShards, self.paramShard)
            self.flatParam.copy_(torch.cat(gatheredShards))

    def consolidatedStateDict(self):
        """Collective: gather all optimizer shards onto rank 0.

        Every rank must call this. Rank 0 receives a CPU state dict suitable
        for torch.save; other ranks receive None.
        """
        state = {
            "format": "zero1",
            "formatVersion": 1,
            "worldSize": self.worldSize,
            "totalNumel": self.totalNumel,
            "paddedNumel": self.paddedNumel,
            "chunkSize": self.chunkSize,
            "step": self.stepCount,
            "parameterNames": list(self.parameterNames),
        }

        if self.worldSize == 1:
            state["expAvg"] = self.expAvg.detach().cpu().clone()
            state["expAvgSq"] = self.expAvgSq.detach().cpu().clone()
            return state

        gatheredExpAvg = (
            [torch.empty_like(self.expAvg) for _ in range(self.worldSize)]
            if self.rank == 0
            else None
        )
        dist.gather(self.expAvg, gatheredExpAvg, dst=0)
        if self.rank == 0:
            state["expAvg"] = torch.cat(
                [tensor.cpu() for tensor in gatheredExpAvg]
            )
        del gatheredExpAvg

        gatheredExpAvgSq = (
            [torch.empty_like(self.expAvgSq) for _ in range(self.worldSize)]
            if self.rank == 0
            else None
        )
        dist.gather(self.expAvgSq, gatheredExpAvgSq, dst=0)
        if self.rank == 0:
            state["expAvgSq"] = torch.cat(
                [tensor.cpu() for tensor in gatheredExpAvgSq]
            )
            return state
        return None

    def loadStateDict(self, state):
        """Load a consolidated state dict and keep only this rank's slice."""
        if state is None:
            raise ValueError("Missing ZeRO-1 optimizer state")
        if state.get("format") != "zero1":
            raise ValueError(
                f"Unsupported optimizer state format: {state.get('format')!r}"
            )
        if int(state.get("formatVersion", 0)) != 1:
            raise ValueError(
                "Unsupported ZeRO-1 optimizer state version: "
                f"{state.get('formatVersion')!r}"
            )
        if int(state["totalNumel"]) != self.totalNumel:
            raise ValueError(
                f"Optimizer state has {state['totalNumel']:,} parameters; "
                f"model has {self.totalNumel:,}"
            )
        savedNames = state.get("parameterNames")
        if savedNames is not None and list(savedNames) != self.parameterNames:
            raise ValueError(
                "Optimizer state parameter order does not match the model"
            )

        fullExpAvg = state["expAvg"].detach().cpu()
        fullExpAvgSq = state["expAvgSq"].detach().cpu()
        if (
            fullExpAvg.numel() < self.totalNumel
            or fullExpAvgSq.numel() < self.totalNumel
        ):
            raise ValueError(
                "ZeRO-1 optimizer state is truncated: "
                f"{fullExpAvg.numel():,} / {fullExpAvgSq.numel():,} moments "
                f"for {self.totalNumel:,} parameters"
            )

        # Resuming with a different world size can change the padded length.
        if fullExpAvg.numel() < self.paddedNumel:
            fullExpAvg = torch.cat(
                [
                    fullExpAvg,
                    torch.zeros(
                        self.paddedNumel - fullExpAvg.numel(),
                        dtype=fullExpAvg.dtype,
                    ),
                ]
            )
        if fullExpAvgSq.numel() < self.paddedNumel:
            fullExpAvgSq = torch.cat(
                [
                    fullExpAvgSq,
                    torch.zeros(
                        self.paddedNumel - fullExpAvgSq.numel(),
                        dtype=fullExpAvgSq.dtype,
                    ),
                ]
            )

        self.expAvg.copy_(
            fullExpAvg[self.shardStart:self.shardEnd].to(
                device=self.expAvg.device,
                dtype=self.expAvg.dtype,
            )
        )
        self.expAvgSq.copy_(
            fullExpAvgSq[self.shardStart:self.shardEnd].to(
                device=self.expAvgSq.device,
                dtype=self.expAvgSq.dtype,
            )
        )
        self.stepCount = int(state.get("step", 0))
