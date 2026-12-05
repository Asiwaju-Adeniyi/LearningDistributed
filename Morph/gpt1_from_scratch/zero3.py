"""ZeRO stage 3: shard parameters, gradients, and optimizer state.

ZeRO-2 removes the replicated gradient buffer but every rank still stores the
full model weights. ZeRO-3 removes that last copy: each 2-D weight is flattened,
padded to a multiple of the world size, and rank ``r`` owns the ``r``-th
contiguous chunk. Only the shard is resident between operations.

Before a sharded layer runs, its weight shards are all-gathered into a full
weight. The full weight is used for the matmul and then released. Backward
all-gathers the weight again to compute the input gradient, computes the full
weight gradient, reduce-scatters it into the owned shard, and lets Adam update
the shard. No end-of-step parameter all-gather is needed: the next forward
gathers on demand.

The engine therefore exchanges about 3 * Psi per step (forward all-gather,
backward all-gather, gradient reduce-scatter), versus 2 * Psi for DDP /
ZeRO-2. The tied token embedding adds a second reduce-scatter, and its
projection reuses the forward-gathered weight in backward, so the measured
schedule is 3.26 * Psi. The saving is memory: static per-GPU state falls from
Psi + 3 * Psi / N to 4 * Psi / N. Small 1-D parameters (biases and LayerNorm)
stay replicated; their many tiny gradients are packed into one all-reduce.

The tied token embedding is fully sharded. Its lookup and its output-projection
use both gather the same shard, and both gradient contributions reduce-scatter
into the same owned slice. The projection keeps its full weight alive for its
backward pass, which removes one gather from the step.
"""

from dataclasses import dataclass
import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from model import TiedTokenEmbedding


def _distributedInfo():
    if dist.is_available() and dist.is_initialized():
        return (
            dist.get_world_size(),
            dist.get_rank(),
            "nccl" in str(dist.get_backend()).lower(),
        )
    return 1, 0, False


def _allGatherFlat(shard: torch.Tensor, fullNumel: int) -> torch.Tensor:
    """Gather a padded 1-D shard and return the first ``fullNumel`` elements."""
    worldSize, rank, native = _distributedInfo()
    if worldSize == 1:
        return shard[:fullNumel]

    shard = shard.contiguous()
    chunkSize = shard.numel()
    output = torch.empty(
        chunkSize * worldSize,
        dtype=shard.dtype,
        device=shard.device,
    )
    if native:
        dist.all_gather_into_tensor(output, shard)
    else:
        gathered = [torch.empty_like(shard) for _ in range(worldSize)]
        dist.all_gather(gathered, shard)
        output.copy_(torch.cat(gathered))
    return output[:fullNumel]


def _reduceScatterFlat(
    fullGrad: torch.Tensor,
    shardNumel: int,
    fullNumel: int,
) -> torch.Tensor:
    """Sum a full padded gradient across ranks and keep this rank's chunk."""
    worldSize, rank, native = _distributedInfo()
    if worldSize == 1:
        return fullGrad[:shardNumel]

    padded = None
    flat = fullGrad.reshape(-1)
    expectedNumel = shardNumel * worldSize
    if native:
        output = torch.empty(
            shardNumel,
            dtype=fullGrad.dtype,
            device=fullGrad.device,
        )
        if flat.numel() == expectedNumel:
            # No per-parameter padding (the common N=8 case): reduce-scatter
            # straight from the contiguous full gradient instead of copying it
            # into a second padded buffer.
            dist.reduce_scatter_tensor(output, flat, op=dist.ReduceOp.SUM)
            return output
        padded = torch.zeros(
            expectedNumel,
            dtype=fullGrad.dtype,
            device=fullGrad.device,
        )
        padded[:fullNumel].copy_(flat[:fullNumel])
        dist.reduce_scatter_tensor(output, padded, op=dist.ReduceOp.SUM)
        return output

    # Gloo fallback: all-reduce the whole gradient, then keep the local chunk.
    # Correct, but more communication than a real reduce-scatter.
    if padded is None:
        padded = torch.zeros(
            expectedNumel,
            dtype=fullGrad.dtype,
            device=fullGrad.device,
        )
        padded[:fullNumel].copy_(flat[:fullNumel])
    dist.all_reduce(padded, op=dist.ReduceOp.SUM)
    start = rank * shardNumel
    return padded[start:start + shardNumel].clone()


class ShardedLinearFn(torch.autograd.Function):
    """Linear with a sharded weight and an all-gather/reduce-scatter pair.

    The full weight is materialized inside forward, used for the matmul, and
    freed; backward re-gathers it for gradX. The tied output projection opts
    into saveFullWeight, which keeps the forward-gathered tensor alive for
    backward and removes one gather at the cost of one transient full weight.
    """

    @staticmethod
    def forward(
        ctx,
        x,
        weightShard,
        bias,
        outFeatures,
        inFeatures,
        fullNumel,
        saveFullWeight=False,
    ):
        weight = _allGatherFlat(weightShard, fullNumel).view(
            outFeatures,
            inFeatures,
        )
        output = F.linear(x, weight, bias)

        biasPlaceholder = (
            bias
            if bias is not None
            else torch.empty(0, dtype=x.dtype, device=x.device)
        )
        ctx.save_for_backward(x, weightShard, biasPlaceholder)
        ctx.fullWeight = weight if saveFullWeight else None
        ctx.hasBias = bias is not None
        ctx.outFeatures = outFeatures
        ctx.inFeatures = inFeatures
        ctx.fullNumel = fullNumel
        return output

    @staticmethod
    def backward(ctx, gradOutput):
        x, weightShard, _ = ctx.saved_tensors
        weight = ctx.fullWeight
        if weight is None:
            weight = _allGatherFlat(weightShard, ctx.fullNumel).view(
                ctx.outFeatures,
                ctx.inFeatures,
            )

        gradX = gradOutput.matmul(weight)
        gradWeightFull = gradOutput.reshape(
            -1,
            ctx.outFeatures,
        ).t().matmul(x.reshape(-1, ctx.inFeatures))
        gradWeightShard = _reduceScatterFlat(
            gradWeightFull.reshape(-1),
            weightShard.numel(),
            ctx.fullNumel,
        )
        gradBias = (
            gradOutput.reshape(-1, ctx.outFeatures).sum(0)
            if ctx.hasBias
            else None
        )
        return gradX, gradWeightShard, gradBias, None, None, None, None


class ShardedEmbeddingFn(torch.autograd.Function):
    """Embedding lookup with a sharded weight."""

    @staticmethod
    def forward(ctx, indices, weightShard, numEmbeddings, embeddingDim, fullNumel):
        weight = _allGatherFlat(weightShard, fullNumel).view(
            numEmbeddings,
            embeddingDim,
        )
        output = F.embedding(indices, weight)

        ctx.save_for_backward(indices, weightShard)
        ctx.numEmbeddings = numEmbeddings
        ctx.embeddingDim = embeddingDim
        ctx.fullNumel = fullNumel
        return output

    @staticmethod
    def backward(ctx, gradOutput):
        indices, weightShard = ctx.saved_tensors
        gradWeight = torch.zeros(
            ctx.numEmbeddings,
            ctx.embeddingDim,
            dtype=gradOutput.dtype,
            device=gradOutput.device,
        )
        gradWeight.index_add_(
            0,
            indices.reshape(-1),
            gradOutput.reshape(-1, ctx.embeddingDim),
        )
        gradWeightShard = _reduceScatterFlat(
            gradWeight.reshape(-1),
            weightShard.numel(),
            ctx.fullNumel,
        )
        return None, gradWeightShard, None, None, None


class ShardedLinear(nn.Module):
    def __init__(self, inFeatures, outFeatures, weightShard, bias):
        super().__init__()
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.fullWeightNumel = inFeatures * outFeatures
        self.weight = nn.Parameter(weightShard)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias)

    def forward(self, x):
        return ShardedLinearFn.apply(
            x,
            self.weight,
            self.bias,
            self.outFeatures,
            self.inFeatures,
            self.fullWeightNumel,
        )


class ShardedEmbedding(nn.Module):
    def __init__(self, numEmbeddings, embeddingDim, weightShard):
        super().__init__()
        self.numEmbeddings = numEmbeddings
        self.embeddingDim = embeddingDim
        self.fullWeightNumel = numEmbeddings * embeddingDim
        self.weight = nn.Parameter(weightShard)

    def forward(self, indices):
        return ShardedEmbeddingFn.apply(
            indices,
            self.weight,
            self.numEmbeddings,
            self.embeddingDim,
            self.fullWeightNumel,
        )


class ShardedTokenEmbedding(ShardedEmbedding):
    def project(self, x):
        return ShardedLinearFn.apply(
            x,
            self.weight,
            None,
            self.numEmbeddings,
            self.embeddingDim,
            self.fullWeightNumel,
            True,
        )


@dataclass
class ShardedParameterInfo:
    name: str
    parameter: nn.Parameter
    fullShape: torch.Size
    fullNumel: int
    chunkSize: int
    globalOffset: int


@dataclass
class ReplicatedParameterInfo:
    name: str
    parameter: nn.Parameter
    numel: int
    globalOffset: int


class Zero3Engine:
    """Data-parallel trainer with parameters, gradients, and Adam sharded."""

    def __init__(
        self,
        model,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weightDecay: float = 0.0,
        distributed: bool = True,
        accumulationSteps: int = 1,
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
                "Zero3Engine currently supports float32 parameters only, "
                f"got {dtype}"
            )
        device = next(iter(devices))

        self.model = model
        self.dtype = dtype
        self.device = device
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

        self.accumulationSteps = max(1, int(accumulationSteps))
        self.microStep = -1
        self.isLastMicroStep = False

        # Natural model order is the checkpoint order. Capture it before the
        # modules are replaced so shard layout stays independent of world size.
        self.parameterNames = [name for name, _ in namedParameters]
        self.globalOffsets = {}
        globalOffset = 0
        for name, parameter in namedParameters:
            self.globalOffsets[name] = globalOffset
            globalOffset += parameter.numel()
        self.totalNumel = globalOffset

        self.shardedInfos = []
        self.shardedByName = {}
        self._replaceModules(model)

        self.replicatedInfos = []
        self.replicatedByName = {}
        shardedNames = set(self.shardedByName)
        for name, parameter in model.named_parameters():
            if name in shardedNames:
                continue
            info = ReplicatedParameterInfo(
                name=name,
                parameter=parameter,
                numel=parameter.numel(),
                globalOffset=self.globalOffsets[name],
            )
            self.replicatedInfos.append(info)
            self.replicatedByName[name] = info

        replacedNames = set(self.shardedByName)
        replacedNames.update(self.replicatedByName)
        if replacedNames != set(self.parameterNames):
            missing = sorted(set(self.parameterNames) - replacedNames)
            extra = sorted(replacedNames - set(self.parameterNames))
            raise RuntimeError(
                "ZeRO-3 module replacement changed parameter names: "
                f"missing={missing}, extra={extra}"
            )

        self.shardedFullNumel = sum(info.fullNumel for info in self.shardedInfos)
        self.replicatedGradOffsets = []
        replicatedOffset = 0
        for info in self.replicatedInfos:
            self.replicatedGradOffsets.append(
                (info, replicatedOffset, replicatedOffset + info.numel)
            )
            replicatedOffset += info.numel
        self.replicatedNumel = replicatedOffset
        self._replicatedGradBuffer = None
        self.shardNumel = sum(info.chunkSize for info in self.shardedInfos)
        self.expectedShardNumel = sum(
            (info.fullNumel + self.worldSize - 1) // self.worldSize
            for info in self.shardedInfos
        )
        self.paddingNumel = sum(
            info.chunkSize * self.worldSize - info.fullNumel
            for info in self.shardedInfos
        )
        if self.shardNumel != self.expectedShardNumel:
            raise RuntimeError(
                "ZeRO-3 shard size mismatch: "
                f"{self.shardNumel:,} vs {self.expectedShardNumel:,}"
            )

        self.parameters = list(model.parameters())
        self.expAvg = {}
        self.expAvgSq = {}
        for info in self.shardedInfos:
            self.expAvg[info.name] = torch.zeros_like(info.parameter)
            self.expAvgSq[info.name] = torch.zeros_like(info.parameter)
        for info in self.replicatedInfos:
            self.expAvg[info.name] = torch.zeros_like(info.parameter)
            self.expAvgSq[info.name] = torch.zeros_like(info.parameter)

        self.stepCount = 0
        self._gradientsReduced = False

        # torch.optim-style attribute so the existing setLearningRate helper
        # works without a special case.
        self.param_groups = [
            {
                "params": self.parameters,
                "lr": lr,
                "betas": tuple(betas),
                "eps": eps,
                "weight_decay": weightDecay,
            }
        ]

    # ------------------------------------------------------------------
    # Module replacement

    def _shardTensor(self, tensor: torch.Tensor):
        flat = tensor.detach().reshape(-1)
        numel = flat.numel()
        chunkSize = (numel + self.worldSize - 1) // self.worldSize
        shard = torch.zeros(
            chunkSize,
            dtype=flat.dtype,
            device=flat.device,
        )
        start = self.rank * chunkSize
        end = min(start + chunkSize, numel)
        if start < numel:
            shard[:end - start].copy_(flat[start:end])
        return shard, chunkSize

    def _makeShardedLinear(self, module, name):
        weightShard, chunkSize = self._shardTensor(module.weight)
        bias = (
            module.bias.detach().clone()
            if module.bias is not None
            else None
        )
        newModule = ShardedLinear(
            module.in_features,
            module.out_features,
            weightShard,
            bias,
        )
        info = ShardedParameterInfo(
            name=f"{name}.weight",
            parameter=newModule.weight,
            fullShape=module.weight.shape,
            fullNumel=module.weight.numel(),
            chunkSize=chunkSize,
            globalOffset=self.globalOffsets[f"{name}.weight"],
        )
        self.shardedInfos.append(info)
        self.shardedByName[info.name] = info
        return newModule

    def _makeShardedEmbedding(self, module, name):
        weightShard, chunkSize = self._shardTensor(module.weight)
        newModule = ShardedEmbedding(
            module.num_embeddings,
            module.embedding_dim,
            weightShard,
        )
        info = ShardedParameterInfo(
            name=f"{name}.weight",
            parameter=newModule.weight,
            fullShape=module.weight.shape,
            fullNumel=module.weight.numel(),
            chunkSize=chunkSize,
            globalOffset=self.globalOffsets[f"{name}.weight"],
        )
        self.shardedInfos.append(info)
        self.shardedByName[info.name] = info
        return newModule

    def _makeShardedTokenEmbedding(self, module, name):
        weightShard, chunkSize = self._shardTensor(module.weight)
        newModule = ShardedTokenEmbedding(
            module.num_embeddings,
            module.embedding_dim,
            weightShard,
        )
        info = ShardedParameterInfo(
            name=f"{name}.weight",
            parameter=newModule.weight,
            fullShape=module.weight.shape,
            fullNumel=module.weight.numel(),
            chunkSize=chunkSize,
            globalOffset=self.globalOffsets[f"{name}.weight"],
        )
        self.shardedInfos.append(info)
        self.shardedByName[info.name] = info
        return newModule

    def _replaceModules(self, module, prefix=""):
        for childName, child in list(module.named_children()):
            name = f"{prefix}.{childName}" if prefix else childName
            if isinstance(child, TiedTokenEmbedding):
                replacement = self._makeShardedTokenEmbedding(child, name)
                setattr(module, childName, replacement)
            elif isinstance(child, nn.Linear):
                replacement = self._makeShardedLinear(child, name)
                setattr(module, childName, replacement)
            elif isinstance(child, nn.Embedding):
                replacement = self._makeShardedEmbedding(child, name)
                setattr(module, childName, replacement)
            else:
                self._replaceModules(child, name)

    # ------------------------------------------------------------------
    # Gradient lifecycle

    def beginMicroStep(self, microStep: int):
        if microStep < 0 or microStep >= self.accumulationSteps:
            raise ValueError(
                f"microStep {microStep} outside [0, {self.accumulationSteps})"
            )
        self.microStep = microStep
        self.isLastMicroStep = microStep == self.accumulationSteps - 1

    def zeroGrad(self):
        for info in self.shardedInfos:
            info.parameter.grad = None
        for info in self.replicatedInfos:
            info.parameter.grad = None
        self._gradientsReduced = False
        self.microStep = -1
        self.isLastMicroStep = False

    def reduceGradients(self):
        """Average the sharded and replicated gradients across ranks.

        Weight gradients have already been reduce-scattered by the autograd
        functions, so they only need the 1/N averaging. Bias and LayerNorm
        gradients are still full and need an all-reduce first.
        """
        if self._gradientsReduced:
            raise RuntimeError(
                "Gradients were already reduced; "
                "call zeroGrad() before the next optimizer step"
            )

        for info in self.shardedInfos:
            if info.parameter.grad is None:
                info.parameter.grad = torch.zeros_like(info.parameter)
            if self.worldSize > 1:
                info.parameter.grad.div_(self.worldSize)

        if self.replicatedInfos:
            # Pack the many tiny bias / LayerNorm gradients into one buffer so
            # they need a single all-reduce instead of one per tensor. The
            # gradients are then exposed as views into the packed buffer, which
            # saves a second round of per-tensor copies.
            if self._replicatedGradBuffer is None:
                self._replicatedGradBuffer = torch.empty(
                    self.replicatedNumel,
                    dtype=self.dtype,
                    device=self.device,
                )
            packed = self._replicatedGradBuffer
            for info, start, end in self.replicatedGradOffsets:
                if info.parameter.grad is None:
                    info.parameter.grad = torch.zeros_like(info.parameter)
                packed[start:end].copy_(info.parameter.grad.reshape(-1))
            if self.worldSize > 1:
                dist.all_reduce(packed, op=dist.ReduceOp.SUM)
                packed.div_(self.worldSize)
            for info, start, end in self.replicatedGradOffsets:
                info.parameter.grad = packed[start:end].view_as(info.parameter)

        self._gradientsReduced = True

    def _requireReducedGradients(self):
        if not self._gradientsReduced:
            raise RuntimeError(
                "Gradients must be reduced before clipping or stepping; "
                "call reduceGradients() first"
            )

    def _squaredNorm(self, tensors):
        if not tensors:
            return torch.zeros((), dtype=self.dtype, device=self.device)
        return torch.stack(torch._foreach_norm(tensors, 2.0)).pow(2).sum()

    def clipGradNorm(self, maxNorm):
        """Clip by the global norm over sharded and replicated gradients."""
        self._requireReducedGradients()
        shardedGrads = [info.parameter.grad for info in self.shardedInfos]
        replicatedGrads = [
            info.parameter.grad for info in self.replicatedInfos
        ]
        localSquaredNorm = self._squaredNorm(shardedGrads)
        # Replicated gradients are identical on every rank. Count them once
        # in the global norm instead of once per rank.
        replicatedSquaredNorm = self._squaredNorm(replicatedGrads)

        if self.worldSize > 1:
            dist.all_reduce(localSquaredNorm, op=dist.ReduceOp.SUM)
        totalNorm = (localSquaredNorm + replicatedSquaredNorm).sqrt()

        if maxNorm is None or maxNorm <= 0:
            return totalNorm

        clipCoefficient = torch.clamp(maxNorm / (totalNorm + 1e-6), max=1.0)
        torch._foreach_mul_(shardedGrads + replicatedGrads, clipCoefficient)
        return totalNorm

    @torch.no_grad()
    def step(self):
        """Run Adam on the local parameter shards and replicated parameters."""
        self._requireReducedGradients()
        group = self.param_groups[0]
        learningRate = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        weightDecay = group["weight_decay"]

        self.stepCount += 1
        biasCorrection1 = 1.0 - beta1 ** self.stepCount
        biasCorrection2 = 1.0 - beta2 ** self.stepCount
        stepSize = learningRate / biasCorrection1
        sqrtBiasCorrection2 = math.sqrt(biasCorrection2)

        infos = self.shardedInfos + self.replicatedInfos
        parameters = [info.parameter for info in infos]
        gradients = [parameter.grad for parameter in parameters]
        expAvgs = [self.expAvg[info.name] for info in infos]
        expAvgSqs = [self.expAvgSq[info.name] for info in infos]

        if weightDecay != 0.0:
            # torch.optim.Adam uses L2 regularization, not decoupled decay.
            torch._foreach_add_(gradients, parameters, alpha=weightDecay)

        torch._foreach_mul_(expAvgs, beta1)
        torch._foreach_add_(expAvgs, gradients, alpha=1.0 - beta1)
        torch._foreach_mul_(expAvgSqs, beta2)
        torch._foreach_addcmul_(
            expAvgSqs,
            gradients,
            gradients,
            value=1.0 - beta2,
        )

        denominators = torch._foreach_sqrt(expAvgSqs)
        torch._foreach_div_(denominators, sqrtBiasCorrection2)
        torch._foreach_add_(denominators, eps)
        torch._foreach_addcdiv_(
            parameters,
            expAvgs,
            denominators,
            value=-stepSize,
        )

    def setLearningRate(self, learningRate: float):
        self.param_groups[0]["lr"] = learningRate

    # ------------------------------------------------------------------
    # Checkpoints and diagnostics

    def consolidatedStateDict(self):
        """Collective: gather full Adam moments onto rank 0 in model order.

        Every rank must call this. The returned dict is world-size independent;
        ``loadStateDict`` re-shards it for the current world size.
        """
        state = {
            "format": "zero3",
            "formatVersion": 1,
            "worldSize": self.worldSize,
            "totalNumel": self.totalNumel,
            "shardedFullNumel": self.shardedFullNumel,
            "replicatedNumel": self.replicatedNumel,
            "shardNumel": self.shardNumel,
            "paddingNumel": self.paddingNumel,
            "step": self.stepCount,
            "parameterNames": list(self.parameterNames),
        }

        expAvg = {} if self.rank == 0 else None
        expAvgSq = {} if self.rank == 0 else None

        for info in self.shardedInfos:
            fullExpAvg = _allGatherFlat(
                self.expAvg[info.name],
                info.fullNumel,
            )
            if self.rank == 0:
                expAvg[info.name] = fullExpAvg.detach().cpu().clone()

            fullExpAvgSq = _allGatherFlat(
                self.expAvgSq[info.name],
                info.fullNumel,
            )
            if self.rank == 0:
                expAvgSq[info.name] = fullExpAvgSq.detach().cpu().clone()

        if self.rank == 0:
            for info in self.replicatedInfos:
                expAvg[info.name] = (
                    self.expAvg[info.name].detach().cpu().clone()
                )
                expAvgSq[info.name] = (
                    self.expAvgSq[info.name].detach().cpu().clone()
                )
            state["expAvg"] = expAvg
            state["expAvgSq"] = expAvgSq
            return state
        return None

    def loadStateDict(self, state):
        """Load consolidated full moments and keep only this rank's chunks."""
        if state is None:
            raise ValueError("Missing ZeRO-3 optimizer state")
        if state.get("format") != "zero3":
            raise ValueError(
                f"Unsupported optimizer state format: {state.get('format')!r}"
            )
        if int(state.get("formatVersion", 0)) != 1:
            raise ValueError(
                "Unsupported ZeRO-3 optimizer state version: "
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

        expAvg = state["expAvg"]
        expAvgSq = state["expAvgSq"]

        for info in self.shardedInfos:
            fullExpAvg = expAvg[info.name].detach().cpu().reshape(-1)
            fullExpAvgSq = expAvgSq[info.name].detach().cpu().reshape(-1)
            if (
                fullExpAvg.numel() != info.fullNumel
                or fullExpAvgSq.numel() != info.fullNumel
            ):
                raise ValueError(
                    f"ZeRO-3 optimizer state for {info.name} has "
                    f"{fullExpAvg.numel():,} / {fullExpAvgSq.numel():,} "
                    f"elements; expected {info.fullNumel:,}"
                )

            start = self.rank * info.chunkSize
            end = min(start + info.chunkSize, info.fullNumel)
            self.expAvg[info.name].zero_()
            self.expAvgSq[info.name].zero_()
            if start < info.fullNumel:
                self.expAvg[info.name][:end - start].copy_(
                    fullExpAvg[start:end].to(self.device)
                )
                self.expAvgSq[info.name][:end - start].copy_(
                    fullExpAvgSq[start:end].to(self.device)
                )

        for info in self.replicatedInfos:
            fullExpAvg = expAvg[info.name].detach().cpu().reshape(-1)
            fullExpAvgSq = expAvgSq[info.name].detach().cpu().reshape(-1)
            if (
                fullExpAvg.numel() != info.numel
                or fullExpAvgSq.numel() != info.numel
            ):
                raise ValueError(
                    f"ZeRO-3 optimizer state for {info.name} has the wrong size"
                )
            self.expAvg[info.name].copy_(fullExpAvg.to(self.device))
            self.expAvgSq[info.name].copy_(fullExpAvgSq.to(self.device))

        self.stepCount = int(state.get("step", 0))

    def consolidatedModelStateDict(self):
        """Collective: gather full weights into a normal model state dict.

        Rank 0 receives a CPU state dict with full parameter shapes, suitable
        for torch.save and for loading into DDP / ZeRO-1 / ZeRO-2. Other ranks
        must still call this and receive None.
        """
        state = self.model.state_dict() if self.rank == 0 else None

        for info in self.shardedInfos:
            fullWeight = _allGatherFlat(info.parameter, info.fullNumel)
            if self.rank == 0:
                state[info.name] = (
                    fullWeight.detach()
                    .reshape(info.fullShape)
                    .cpu()
                    .clone()
                )

        if self.rank == 0:
            shardedNames = set(self.shardedByName)
            for name in list(state.keys()):
                if name not in shardedNames:
                    state[name] = state[name].detach().cpu().clone()
            return state
        return None

    def loadModelStateDict(self, state):
        """Load a full model state dict and keep only this rank's shards."""
        if state is None:
            raise ValueError("Missing ZeRO-3 model state")

        for info in self.shardedInfos:
            if info.name not in state:
                raise KeyError(f"Model state is missing {info.name}")
            fullWeight = state[info.name].detach().reshape(-1)
            if fullWeight.numel() != info.fullNumel:
                raise ValueError(
                    f"Model state for {info.name} has "
                    f"{fullWeight.numel():,} elements; expected "
                    f"{info.fullNumel:,}"
                )

            start = self.rank * info.chunkSize
            end = min(start + info.chunkSize, info.fullNumel)
            chunk = info.parameter.data
            chunk.zero_()
            if start < info.fullNumel:
                chunk[:end - start].copy_(
                    fullWeight[start:end].to(
                        device=chunk.device,
                        dtype=chunk.dtype,
                    )
                )

        for info in self.replicatedInfos:
            if info.name not in state:
                raise KeyError(f"Model state is missing {info.name}")
            info.parameter.data.copy_(
                state[info.name].detach().reshape(-1).to(
                    device=info.parameter.device,
                    dtype=info.parameter.dtype,
                )
            )

    def fullParameterVector(self):
        """Collective: return all full parameters in natural model order."""
        vectors = []
        for name in self.parameterNames:
            if name in self.shardedByName:
                info = self.shardedByName[name]
                fullParameter = _allGatherFlat(
                    info.parameter.detach(),
                    info.fullNumel,
                )
                vectors.append(fullParameter.detach().cpu())
            else:
                info = self.replicatedByName[name]
                vectors.append(
                    info.parameter.detach().cpu().reshape(-1)
                )
        return torch.cat(vectors)

    def fullGradient(self, name: str):
        """Collective: gather a sharded parameter gradient for diagnostics."""
        info = self.shardedByName[name]
        if info.parameter.grad is None:
            return None
        return _allGatherFlat(
            info.parameter.grad,
            info.fullNumel,
        )

    def fullGradientVector(self):
        """Collective: return all full gradients in natural parameter order.

        Sharded gradients are gathered; replicated gradients are already full
        and averaged, so they are copied directly. Every rank must call this.
        """
        vectors = []
        for name in self.parameterNames:
            if name in self.shardedByName:
                info = self.shardedByName[name]
                if info.parameter.grad is None:
                    vectors.append(
                        torch.zeros(
                            info.fullNumel,
                            dtype=self.dtype,
                            device=self.device,
                        )
                    )
                else:
                    vectors.append(
                        _allGatherFlat(
                            info.parameter.grad,
                            info.fullNumel,
                        )
                    )
            else:
                info = self.replicatedByName[name]
                if info.parameter.grad is None:
                    vectors.append(
                        torch.zeros(
                            info.numel,
                            dtype=self.dtype,
                            device=self.device,
                        )
                    )
                else:
                    vectors.append(
                        info.parameter.grad.detach().reshape(-1)
                    )
        return torch.cat(vectors)
