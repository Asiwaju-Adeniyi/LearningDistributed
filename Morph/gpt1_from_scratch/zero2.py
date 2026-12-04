"""ZeRO stage 2: shard optimizer state and gradients across data-parallel ranks.

Parameters stay replicated so the forward and backward passes need no
communication. Unlike ZeRO-1, gradients are never materialized as one flat
buffer. Each parameter's gradient is accumulated directly into a bucket via
an ``AccumulateGrad`` pre-hook. Once every parameter in a bucket has produced
its gradient, the bucket is reduce-scattered into this rank's slice of a
bucket-interleaved optimizer shard and the bucket buffer is released.

The shard layout is the important difference from ZeRO-1. A bucket of
``B`` parameters is padded to ``N * ceil(B / N)`` elements. Rank ``r`` owns
the ``r``-th contiguous chunk of every bucket, and the optimizer shard is the
concatenation of those chunks. That makes each reduce-scatter output land
directly in the optimizer state, with no extra re-partitioning.

Communication volume is the same as ZeRO-1 and DDP:

    reduce-scatter(Psi) + all-gather(Psi) = 2 * Psi * (N - 1) / N per rank

The gain over ZeRO-1 is memory: the full gradient buffer is replaced by a
small number of live buckets plus the ``Psi / N`` gradient shard. At the
default bucket size the tied token embedding forms its own bucket because it
is much larger than a transformer block.
"""

from dataclasses import dataclass, field
import math

import torch
import torch.distributed as dist
from torch.autograd.graph import get_gradient_edge


DEFAULT_BUCKET_BYTES = 32 * 1024 * 1024


@dataclass
class ParameterInfo:
    name: str
    parameter: torch.Tensor
    shape: torch.Size
    numel: int
    # Offset in natural model parameter order. Used for checkpoints so that
    # optimizer state is independent of bucket layout and world size.
    globalOffset: int
    bucketIndex: int
    # Offset inside the bucket's raw (unpadded) region.
    bucketOffset: int
    # Offset inside the flat parameter buffer (bucket start + bucketOffset).
    flatOffset: int


@dataclass
class BucketInfo:
    index: int
    parameterInfos: list = field(default_factory=list)
    rawNumel: int = 0
    paddedNumel: int = 0
    chunkSize: int = 0
    paramStart: int = 0
    shardStart: int = 0
    # Gradient storage for this bucket, allocated on the first pre-hook and
    # released after the reduce-scatter. None means "not allocated yet".
    flatGrad: torch.Tensor | None = None
    readyCount: int = 0
    # empty -> allocated -> reducing -> reduced
    state: str = "empty"
    work: object | None = None


class Zero2Engine:
    """Data-parallel trainer with optimizer state and gradients partitioned."""

    def __init__(
        self,
        model,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weightDecay: float = 0.0,
        distributed: bool = True,
        bucketSizeBytes: int = DEFAULT_BUCKET_BYTES,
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
                "Zero2Engine currently supports float32 parameters only, "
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
        self.bucketSizeBytes = max(1, int(bucketSizeBytes))
        self.microStep = -1
        self.isLastMicroStep = False

        # Natural model order is the checkpoint order. It is also the order
        # used by state_dict(), so keep it stable across world sizes.
        self.parameterNames = [name for name, _ in namedParameters]
        globalOffsets = {}
        globalOffset = 0
        for name, parameter in namedParameters:
            globalOffsets[name] = globalOffset
            globalOffset += parameter.numel()
        self.totalNumel = globalOffset

        # Buckets are formed in reverse model order. Backward produces
        # gradients from the last layer to the first, so buckets become ready
        # in roughly the order they are created. This keeps only a couple of
        # bucket buffers alive at a time.
        groups = self._groupParameters(namedParameters)
        self.buckets = []
        paramStart = 0
        shardStart = 0
        for bucketIndex, group in enumerate(groups):
            rawNumel = sum(parameter.numel() for _, parameter in group)
            paddedNumel = (
                (rawNumel + self.worldSize - 1) // self.worldSize
            ) * self.worldSize
            chunkSize = paddedNumel // self.worldSize
            bucket = BucketInfo(
                index=bucketIndex,
                rawNumel=rawNumel,
                paddedNumel=paddedNumel,
                chunkSize=chunkSize,
                paramStart=paramStart,
                shardStart=shardStart,
            )

            bucketOffset = 0
            for name, parameter in group:
                numel = parameter.numel()
                bucket.parameterInfos.append(
                    ParameterInfo(
                        name=name,
                        parameter=parameter,
                        shape=parameter.shape,
                        numel=numel,
                        globalOffset=globalOffsets[name],
                        bucketIndex=bucketIndex,
                        bucketOffset=bucketOffset,
                        flatOffset=paramStart + bucketOffset,
                    )
                )
                bucketOffset += numel

            self.buckets.append(bucket)
            paramStart += paddedNumel
            shardStart += chunkSize

        self.totalPaddedNumel = paramStart
        self.totalShardNumel = shardStart
        self.parameterInfos = [
            info for bucket in self.buckets for info in bucket.parameterInfos
        ]

        # One flat buffer is the real parameter storage. Every module
        # parameter becomes a view into it, so there is no second copy of the
        # model weights. The per-bucket padding at the end of each bucket is
        # unused by parameters but keeps reduce-scatter/all-gather shapes
        # aligned with the optimizer shard.
        self.flatParam = torch.zeros(
            self.totalPaddedNumel,
            dtype=dtype,
            device=device,
        )
        for info in self.parameterInfos:
            parameter = info.parameter
            self.flatParam[info.flatOffset:info.flatOffset + info.numel].copy_(
                parameter.detach().reshape(-1)
            )
            parameter.data = self.flatParam[
                info.flatOffset:info.flatOffset + info.numel
            ].view(info.shape)
            parameter.grad = None

        self.gradShard = torch.zeros(
            self.totalShardNumel,
            dtype=dtype,
            device=device,
        )
        self.expAvg = torch.zeros_like(self.gradShard)
        self.expAvgSq = torch.zeros_like(self.gradShard)
        self.stepCount = 0
        self._gradientsReduced = False

        # Async reduce-scatter uses a separate CUDA stream so the bucket
        # reduction overlaps the rest of backward. The queue bounds how many
        # bucket buffers are alive at once.
        self.commStream = None
        if (
            device.type == "cuda"
            and self.worldSize > 1
            and self.useNativeCollectives
        ):
            self.commStream = torch.cuda.Stream(device=device)
        self.maxPendingBuckets = 2
        self._pendingBuckets = []

        # AccumulateGrad nodes are created by the first forward pass, not by
        # model construction. Register a one-shot forward hook so the pre-hooks
        # attach to the real nodes that the first backward will execute. The
        # post-accumulate hooks are registered at the same time.
        self._hookHandles = []
        self._hooksRegistered = False
        self._forwardHookHandle = model.register_forward_hook(
            self._forwardHook
        )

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

    def _groupParameters(self, namedParameters):
        """Group parameters into byte-bounded buckets in reverse model order."""
        elementSize = next(
            parameter.element_size() for _, parameter in namedParameters
        )
        groups = []
        current = []
        currentNumel = 0
        for name, parameter in reversed(namedParameters):
            numel = parameter.numel()
            # Flush before adding a parameter that would overflow the target.
            # This isolates a large tied embedding instead of letting it drag
            # an entire extra bucket's worth of parameters with it.
            if current and (currentNumel + numel) * elementSize > self.bucketSizeBytes:
                groups.append(current)
                current = []
                currentNumel = 0
            current.append((name, parameter))
            currentNumel += numel
            if currentNumel * elementSize >= self.bucketSizeBytes:
                groups.append(current)
                current = []
                currentNumel = 0
        if current:
            groups.append(current)
        return groups

    @property
    def shardNumel(self):
        return self.totalShardNumel

    def _forwardHook(self, module, inputs, output):
        if self._hooksRegistered or not torch.is_grad_enabled():
            return
        self._registerGradientHooks()
        self._hooksRegistered = True
        if self._forwardHookHandle is not None:
            self._forwardHookHandle.remove()
            self._forwardHookHandle = None

    def _registerGradientHooks(self):
        for info in self.parameterInfos:
            edge = get_gradient_edge(info.parameter)
            self._hookHandles.append(
                edge.node.register_prehook(self._makePreHook(info))
            )
            self._hookHandles.append(
                info.parameter.register_post_accumulate_grad_hook(
                    self._makePostHook(info)
                )
            )

    def _makePreHook(self, info):
        def preHook(gradOutputs):
            self._preAccumulate(info)

        return preHook

    def _makePostHook(self, info):
        def postHook(parameter):
            self._postAccumulate(info)

        return postHook

    def _preAccumulate(self, info):
        if self._gradientsReduced:
            raise RuntimeError(
                "Backward ran after gradients were reduce-scattered; "
                "call zeroGrad() before the next optimizer step"
            )

        bucket = self.buckets[info.bucketIndex]
        if bucket.state == "empty":
            bucket.flatGrad = torch.zeros(
                bucket.paddedNumel,
                dtype=self.dtype,
                device=self.device,
            )
            bucket.state = "allocated"
        elif bucket.state != "allocated":
            raise RuntimeError(
                f"Bucket {bucket.index} is {bucket.state} while accumulating "
                "a gradient"
            )

        info.parameter.grad = bucket.flatGrad[
            info.bucketOffset:info.bucketOffset + info.numel
        ].view(info.shape)

    def _postAccumulate(self, info):
        bucket = self.buckets[info.bucketIndex]
        if bucket.state != "allocated":
            raise RuntimeError(
                f"Bucket {bucket.index} is {bucket.state} in a post-accumulate "
                "hook"
            )

        bucket.readyCount += 1
        if bucket.readyCount > len(bucket.parameterInfos):
            raise RuntimeError(
                f"Bucket {bucket.index} saw too many gradient hooks "
                f"({bucket.readyCount} for {len(bucket.parameterInfos)} "
                "parameters)"
            )

        if bucket.readyCount == len(bucket.parameterInfos):
            # With A == 1 the bucket is finished as soon as its last parameter
            # is done, so reduce it immediately and free the buffer. With A > 1
            # gradients must accumulate locally across micro-batches, so the
            # buffers stay alive until reduceScatterGradients().
            if self.isLastMicroStep and self.accumulationSteps == 1:
                self._launchReduceScatter(bucket)

    def beginMicroStep(self, microStep: int):
        """Tell the engine which gradient-accumulation micro-step is starting."""
        if microStep < 0 or microStep >= self.accumulationSteps:
            raise ValueError(
                f"microStep {microStep} outside [0, {self.accumulationSteps})"
            )
        if microStep == 0:
            for bucket in self.buckets:
                if bucket.state != "empty":
                    raise RuntimeError(
                        f"Bucket {bucket.index} is {bucket.state} at the start "
                        "of a new optimizer step; call zeroGrad() first"
                    )

        self.microStep = microStep
        self.isLastMicroStep = microStep == self.accumulationSteps - 1
        for bucket in self.buckets:
            bucket.readyCount = 0

    def zeroGrad(self):
        """Drop gradient storage and prepare for the next backward pass.

        The bucket buffers are released instead of zeroed so the allocator can
        reuse them. New buckets are allocated lazily by the pre-hooks.
        """
        self._waitForAllPending()
        for bucket in self.buckets:
            bucket.flatGrad = None
            bucket.readyCount = 0
            bucket.state = "empty"
            bucket.work = None
        for info in self.parameterInfos:
            info.parameter.grad = None
        self.gradShard.zero_()
        self._gradientsReduced = False
        self.microStep = -1
        self.isLastMicroStep = False

    def _launchReduceScatter(self, bucket):
        if bucket.state != "allocated":
            raise RuntimeError(
                f"Cannot reduce bucket {bucket.index} in state {bucket.state}"
            )
        bucket.state = "reducing"
        chunkStart = bucket.shardStart
        chunkEnd = chunkStart + bucket.chunkSize
        gradSlice = self.gradShard[chunkStart:chunkEnd]

        if self.worldSize == 1:
            gradSlice.copy_(bucket.flatGrad[:bucket.chunkSize])
            self._finishBucket(bucket)
            return

        if not self.useNativeCollectives:
            # Gloo fallback: all-reduce the full bucket, then keep this rank's
            # chunk. Correct, but more communication than a real
            # reduce-scatter.
            dist.all_reduce(bucket.flatGrad, op=dist.ReduceOp.SUM)
            rankStart = self.rank * bucket.chunkSize
            gradSlice.copy_(
                bucket.flatGrad[rankStart:rankStart + bucket.chunkSize]
            )
            self._finishBucket(bucket)
            return

        if self.commStream is not None:
            currentStream = torch.cuda.current_stream(self.device)
            self.commStream.wait_stream(currentStream)
            with torch.cuda.stream(self.commStream):
                work = dist.reduce_scatter_tensor(
                    gradSlice,
                    bucket.flatGrad,
                    op=dist.ReduceOp.SUM,
                    async_op=True,
                )
            bucket.flatGrad.record_stream(self.commStream)
            self.gradShard.record_stream(self.commStream)
        else:
            work = dist.reduce_scatter_tensor(
                gradSlice,
                bucket.flatGrad,
                op=dist.ReduceOp.SUM,
                async_op=True,
            )

        bucket.work = work
        self._pendingBuckets.append(bucket)

        # The parameter .grad views are no longer needed; the gradient data
        # lives in bucket.flatGrad until the reduce-scatter completes.
        for info in bucket.parameterInfos:
            info.parameter.grad = None

        while len(self._pendingBuckets) > self.maxPendingBuckets:
            self._waitForOldestBucket()

    def _finishBucket(self, bucket):
        bucket.flatGrad = None
        bucket.state = "reduced"
        bucket.work = None
        for info in bucket.parameterInfos:
            info.parameter.grad = None

    def _waitForOldestBucket(self):
        if not self._pendingBuckets:
            return
        bucket = self._pendingBuckets.pop(0)
        if bucket.work is not None:
            bucket.work.wait()
            bucket.work = None
        bucket.flatGrad = None
        bucket.state = "reduced"

    def _waitForAllPending(self):
        while self._pendingBuckets:
            self._waitForOldestBucket()
        if self.commStream is not None:
            # Make the reduce-scatter writes visible to the compute stream
            # before clipping or Adam reads gradShard.
            torch.cuda.current_stream(self.device).wait_stream(self.commStream)

    def reduceScatterGradients(self):
        """Finish all bucket reductions and average the gradient shard."""
        if self._gradientsReduced:
            raise RuntimeError(
                "Gradients were already reduce-scattered; "
                "call zeroGrad() before the next optimizer step"
            )

        for bucket in self.buckets:
            if bucket.state == "empty":
                # Parameters in this bucket never ran in the backward pass.
                # Their gradients are zero, so reduce a zero bucket rather
                # than leaving a hole in the shard.
                bucket.flatGrad = torch.zeros(
                    bucket.paddedNumel,
                    dtype=self.dtype,
                    device=self.device,
                )
                bucket.state = "allocated"
            if bucket.state == "allocated":
                self._launchReduceScatter(bucket)

        self._waitForAllPending()

        # DDP averages gradients; reduce-scatter sums them.
        if self.worldSize > 1:
            self.gradShard.div_(self.worldSize)
        self._gradientsReduced = True

    def _requireReducedGradients(self):
        if not self._gradientsReduced:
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
        """Run Adam on each owned bucket chunk, then synchronize parameters."""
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

        for bucket in self.buckets:
            chunkStart = bucket.shardStart
            chunkEnd = chunkStart + bucket.chunkSize
            paramStart = bucket.paramStart + self.rank * bucket.chunkSize
            paramChunk = self.flatParam[paramStart:paramStart + bucket.chunkSize]
            gradient = self.gradShard[chunkStart:chunkEnd]
            expAvg = self.expAvg[chunkStart:chunkEnd]
            expAvgSq = self.expAvgSq[chunkStart:chunkEnd]

            if weightDecay != 0.0:
                # torch.optim.Adam uses L2 regularization, not decoupled decay.
                gradient.add_(paramChunk, alpha=weightDecay)

            expAvg.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
            expAvgSq.mul_(beta2).addcmul_(
                gradient,
                gradient,
                value=1.0 - beta2,
            )

            denominator = (expAvgSq.sqrt() / sqrtBiasCorrection2).add_(eps)
            paramChunk.addcdiv_(
                expAvg,
                denominator,
                value=-stepSize,
            )

        self._allGatherParameters()

    def setLearningRate(self, learningRate: float):
        self.param_groups[0]["lr"] = learningRate

    def _allGatherParameters(self):
        if self.worldSize == 1:
            return

        for bucket in self.buckets:
            chunkStart = bucket.paramStart + self.rank * bucket.chunkSize
            paramChunk = self.flatParam[
                chunkStart:chunkStart + bucket.chunkSize
            ]
            output = self.flatParam[
                bucket.paramStart:bucket.paramStart + bucket.paddedNumel
            ]

            if self.useNativeCollectives:
                # A separate input copy avoids overlapping input and output
                # views of flatParam in all_gather_into_tensor.
                chunkCopy = paramChunk.clone()
                dist.all_gather_into_tensor(output, chunkCopy)
            else:
                gatheredShards = [
                    torch.empty_like(paramChunk)
                    for _ in range(self.worldSize)
                ]
                dist.all_gather(gatheredShards, paramChunk)
                output.copy_(torch.cat(gatheredShards))

    def _copyBucketToFullMoment(self, fullBucket, bucket, fullMoment):
        """Scatter a full padded bucket into natural-order checkpoint storage."""
        fullBucketCpu = fullBucket.detach().cpu()
        for info in bucket.parameterInfos:
            fullMoment[
                info.globalOffset:info.globalOffset + info.numel
            ].copy_(
                fullBucketCpu[
                    info.bucketOffset:info.bucketOffset + info.numel
                ]
            )

    def _assembleFullMoments(self, shard):
        fullMoment = torch.zeros(
            self.totalNumel,
            dtype=self.dtype,
            device="cpu",
        )
        for bucket in self.buckets:
            fullBucket = shard[
                bucket.shardStart:bucket.shardStart + bucket.chunkSize
            ]
            self._copyBucketToFullMoment(fullBucket, bucket, fullMoment)
        return fullMoment

    def consolidatedStateDict(self):
        """Collective: gather all optimizer shards onto rank 0.

        Every rank must call this. Rank 0 receives a CPU state dict suitable
        for torch.save; other ranks receive None. Moments are stored in natural
        model parameter order, so a checkpoint can be resumed with a different
        world size or bucket size.
        """
        state = {
            "format": "zero2",
            "formatVersion": 1,
            "worldSize": self.worldSize,
            "totalNumel": self.totalNumel,
            "paddedNumel": self.totalPaddedNumel,
            "shardNumel": self.totalShardNumel,
            "step": self.stepCount,
            "parameterNames": list(self.parameterNames),
            "bucketNumel": [bucket.paddedNumel for bucket in self.buckets],
        }

        if self.worldSize == 1:
            state["expAvg"] = self._assembleFullMoments(self.expAvg)
            state["expAvgSq"] = self._assembleFullMoments(self.expAvgSq)
            return state

        fullExpAvg = (
            torch.zeros(self.totalNumel, dtype=self.dtype, device="cpu")
            if self.rank == 0
            else None
        )
        fullExpAvgSq = (
            torch.zeros(self.totalNumel, dtype=self.dtype, device="cpu")
            if self.rank == 0
            else None
        )

        for bucket in self.buckets:
            chunkStart = bucket.shardStart
            chunkEnd = chunkStart + bucket.chunkSize
            self._gatherMomentBucket(
                self.expAvg[chunkStart:chunkEnd],
                bucket,
                fullExpAvg,
            )
            self._gatherMomentBucket(
                self.expAvgSq[chunkStart:chunkEnd],
                bucket,
                fullExpAvgSq,
            )

        if self.rank == 0:
            state["expAvg"] = fullExpAvg
            state["expAvgSq"] = fullExpAvgSq
            return state
        return None

    def _gatherMomentBucket(self, shardSlice, bucket, fullMoment):
        gatheredShards = (
            [torch.empty_like(shardSlice) for _ in range(self.worldSize)]
            if self.rank == 0
            else None
        )
        dist.gather(shardSlice, gatheredShards, dst=0)
        if self.rank == 0:
            fullBucket = torch.cat(gatheredShards)
            self._copyBucketToFullMoment(fullBucket, bucket, fullMoment)
        del gatheredShards

    def loadStateDict(self, state):
        """Load a consolidated state dict and keep only this rank's chunks."""
        if state is None:
            raise ValueError("Missing ZeRO-2 optimizer state")
        if state.get("format") != "zero2":
            raise ValueError(
                f"Unsupported optimizer state format: {state.get('format')!r}"
            )
        if int(state.get("formatVersion", 0)) != 1:
            raise ValueError(
                "Unsupported ZeRO-2 optimizer state version: "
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
                "ZeRO-2 optimizer state is truncated: "
                f"{fullExpAvg.numel():,} / {fullExpAvgSq.numel():,} moments "
                f"for {self.totalNumel:,} parameters"
            )

        for bucket in self.buckets:
            fullBucket = torch.zeros(
                bucket.paddedNumel,
                dtype=self.dtype,
                device="cpu",
            )
            fullBucketSq = torch.zeros(
                bucket.paddedNumel,
                dtype=self.dtype,
                device="cpu",
            )
            for info in bucket.parameterInfos:
                fullBucket[
                    info.bucketOffset:info.bucketOffset + info.numel
                ].copy_(
                    fullExpAvg[
                        info.globalOffset:info.globalOffset + info.numel
                    ]
                )
                fullBucketSq[
                    info.bucketOffset:info.bucketOffset + info.numel
                ].copy_(
                    fullExpAvgSq[
                        info.globalOffset:info.globalOffset + info.numel
                    ]
                )

            rankStart = self.rank * bucket.chunkSize
            rankEnd = rankStart + bucket.chunkSize
            chunkStart = bucket.shardStart
            chunkEnd = chunkStart + bucket.chunkSize
            self.expAvg[chunkStart:chunkEnd].copy_(
                fullBucket[rankStart:rankEnd]
            )
            self.expAvgSq[chunkStart:chunkEnd].copy_(
                fullBucketSq[rankStart:rankEnd]
            )

        self.stepCount = int(state.get("step", 0))
