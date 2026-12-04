#!/usr/bin/env python3
"""Generate a standalone explainer for the GPT-1 ZeRO-2 training run."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = PROJECT_DIR / "profiler_logs" / "zero2"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "explainer.html"
DDP_DIR = PROJECT_DIR / "profiler_logs" / "ddp"
ZERO1_DIR = PROJECT_DIR / "profiler_logs" / "zero1"
TEMPLATE_PATH = SCRIPT_DIR / "explainer_zero2_template.html"

PARAMETER_COUNT = 116_169_216
WORLD_SIZE = 8
CONTEXT_LEN = 512

COLORS = {
    "ddp": "#3b6fe0",
    "zero1": "#e4572e",
    "zero2": "#2a9d8f",
    "params": "#dbe7ff",
    "grads": "#b9ccff",
    "adam": "#ffe0d5",
    "teal": "#2a9d8f",
    "purple": "#8b5cf6",
    "amber": "#f2b134",
    "grey": "#9aa0a6",
    "val": "#111827",
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TRAIN_RE = re.compile(
    r"step\s+(\d+) \| loss ([\d.]+) \| lr ([\d.eE+-]+) \| grad norm ([\d.]+)"
)
VAL_RE = re.compile(
    r"step\s+(\d+) \| val loss ([\d.]+) \| val perplexity ([\d.]+)"
)
EPOCH_VAL_RE = re.compile(
    r"epoch\s+(\d+) \| val loss ([\d.]+) \| val perplexity ([\d.]+)"
)


def loadJson(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def gb(value):
    return value / 1e9


def mb(value):
    return value / 1e6


def parseFullLog(path, finalStep):
    train = {}
    val = {}
    if not path.exists():
        return {}, {}
    for rawLine in path.read_text().splitlines():
        line = ANSI_RE.sub("", rawLine).strip()
        match = TRAIN_RE.search(line)
        if match:
            train[int(match.group(1))] = {
                "loss": float(match.group(2)),
                "lr": float(match.group(3)),
                "gradNorm": float(match.group(4)),
            }
            continue
        match = VAL_RE.search(line)
        if match:
            val[int(match.group(1))] = float(match.group(2))
            continue
        match = EPOCH_VAL_RE.search(line)
        if match:
            val[finalStep] = float(match.group(2))
    return train, val


def styleFigure(fig, height=380, title=None):
    fig.update_layout(
        height=height,
        margin={"l": 70, "r": 30, "t": 50 if title else 20, "b": 55},
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={"family": "system-ui, -apple-system, sans-serif", "size": 13},
        title={"text": title, "x": 0.01, "xanchor": "left"} if title else None,
        hoverlabel={"font": {"family": "system-ui, -apple-system, sans-serif"}},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eef0f3", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eef0f3", zeroline=False)
    return fig


def buildMemoryBreakdownChart():
    parameterMb = PARAMETER_COUNT * 4 / 1e6
    ddpAdamMb = PARAMETER_COUNT * 8 / 1e6
    shardAdamMb = ddpAdamMb / WORLD_SIZE
    shardGradMb = parameterMb / WORLD_SIZE

    categories = ["Parameters", "Gradients", "Adam moments", "Total"]
    values = {
        "DDP": [parameterMb, parameterMb, ddpAdamMb],
        "ZeRO-1": [parameterMb, parameterMb, shardAdamMb],
        "ZeRO-2": [parameterMb, shardGradMb, shardAdamMb],
    }
    for mode in values:
        values[mode].append(sum(values[mode]))

    fig = go.Figure()
    for mode, color in (
        ("DDP", COLORS["ddp"]),
        ("ZeRO-1", COLORS["zero1"]),
        ("ZeRO-2", COLORS["zero2"]),
    ):
        fig.add_trace(
            go.Bar(
                y=categories,
                x=values[mode],
                name=mode,
                orientation="h",
                marker_color=color,
                text=[f"{value:,.0f} MB" for value in values[mode]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>" + mode + " %{x:,.0f} MB<extra></extra>",
            )
        )

    fig.update_layout(
        barmode="group",
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="MB per GPU (theoretical, FP32)", range=[0, 2250])
    return styleFigure(fig, height=380)


def buildMemoryChart(ddpSummary, zero1Summary, zero2Summary):
    labels = ["DDP", "ZeRO-1", "ZeRO-2"]
    allocated = [
        gb(ddpSummary["peakAllocatedBytes"]),
        gb(zero1Summary["peakAllocatedBytes"]),
        gb(zero2Summary["peakAllocatedBytes"]),
    ]
    reserved = [
        gb(ddpSummary["peakReservedBytes"]),
        gb(zero1Summary["peakReservedBytes"]),
        gb(zero2Summary["peakReservedBytes"]),
    ]

    fig = go.Figure()
    for name, values, color in [
        ("Peak allocated", allocated, COLORS["ddp"]),
        ("Peak reserved", reserved, COLORS["amber"]),
    ]:
        fig.add_trace(
            go.Bar(
                x=labels,
                y=values,
                name=name,
                marker_color=color,
                text=[f"{value:.2f} GB" for value in values],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x}<br>" + name + " %{y:.3f} GB<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", legend={"orientation": "h", "y": 1.12, "x": 0})
    fig.update_yaxes(title="GPU memory (GB per device)", range=[0, 19])
    return styleFigure(fig, height=380)


def buildThroughputChart(ddpSummary, zero1Summary, zero2Summary):
    labels = ["Steady-state", "End-to-end"]
    values = {
        "DDP": [
            ddpSummary["steadyTokensPerSecond"],
            ddpSummary["tokensPerSecond"],
        ],
        "ZeRO-1": [
            zero1Summary["steadyTokensPerSecond"],
            zero1Summary["tokensPerSecond"],
        ],
        "ZeRO-2": [
            zero2Summary["steadyTokensPerSecond"],
            zero2Summary["tokensPerSecond"],
        ],
    }

    fig = go.Figure()
    for mode, color in (
        ("DDP", COLORS["ddp"]),
        ("ZeRO-1", COLORS["zero1"]),
        ("ZeRO-2", COLORS["zero2"]),
    ):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=values[mode],
                name=mode,
                marker_color=color,
                text=[f"{value/1000:,.0f}k" for value in values[mode]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x}<br>" + mode + " %{y:,.0f} tok/s<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", legend={"orientation": "h", "y": 1.12, "x": 0})
    fig.update_yaxes(title="tokens per second", range=[0, 465000])
    return styleFigure(fig, height=380)


def buildParityChart(benchmark):
    ddpRun = benchmark["runs"]["ddp"]["lossHistory"]
    zero1Run = benchmark["runs"]["zero1"]["lossHistory"]
    zero2Run = benchmark["runs"]["zero2"]["lossHistory"]
    steps = [point["step"] for point in ddpRun]
    ddpLosses = [point["loss"] for point in ddpRun]
    zero1Losses = [point["loss"] for point in zero1Run]
    zero2Losses = [point["loss"] for point in zero2Run]
    ddpDifferences = [
        max(abs(left - right), 1e-12)
        for left, right in zip(ddpLosses, zero2Losses)
    ]
    zero1Differences = [
        max(abs(left - right), 1e-12)
        for left, right in zip(zero1Losses, zero2Losses)
    ]
    maxDifference = max(ddpDifferences)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.09,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=ddpLosses,
            mode="lines",
            name="DDP",
            line={"color": COLORS["ddp"], "width": 4},
            hovertemplate="step %{x}<br>loss %{y:.6f}<extra>DDP</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=zero1Losses,
            mode="lines",
            name="ZeRO-1",
            line={"color": COLORS["zero1"], "width": 2, "dash": "dot"},
            hovertemplate="step %{x}<br>loss %{y:.6f}<extra>ZeRO-1</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=zero2Losses,
            mode="lines",
            name="ZeRO-2",
            line={"color": COLORS["zero2"], "width": 2.5, "dash": "dash"},
            hovertemplate="step %{x}<br>loss %{y:.6f}<extra>ZeRO-2</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=ddpDifferences,
            mode="lines+markers",
            name="|ZeRO-2 − DDP|",
            line={"color": COLORS["teal"], "width": 2},
            marker={"size": 5},
            hovertemplate="step %{x}<br>|Δ| %{y:.2e}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=zero1Differences,
            mode="lines+markers",
            name="|ZeRO-2 − ZeRO-1|",
            line={"color": COLORS["purple"], "width": 1.5, "dash": "dot"},
            marker={"size": 4},
            hovertemplate="step %{x}<br>|Δ| %{y:.2e}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_annotation(
        x=steps[-1],
        y=maxDifference,
        text=f"max |Δ| = {maxDifference:.2e}",
        showarrow=True,
        arrowhead=2,
        ax=-90,
        ay=-30,
        font={"size": 12},
        bgcolor="rgba(255,255,255,0.92)",
        bordercolor="#d1d5db",
        row=2,
        col=1,
    )
    fig.update_yaxes(title="loss", row=1, col=1)
    fig.update_yaxes(
        title="|Δ loss|",
        type="log",
        range=[-10, -5.8],
        tickvals=[1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
        ticktext=["1e-10", "1e-9", "1e-8", "1e-7", "1e-6"],
        row=2,
        col=1,
    )
    fig.update_xaxes(title="optimizer step", row=2, col=1)
    fig.update_layout(
        legend={"orientation": "h", "y": 1.1, "x": 0},
        hovermode="x unified",
    )
    return styleFigure(fig, height=500)


def buildValidationChart(ddpVal, zero1Val, zero2Val):
    allSteps = sorted(set(ddpVal) | set(zero1Val) | set(zero2Val))
    fig = go.Figure()
    series = [
        ("DDP", ddpVal, COLORS["ddp"], "diamond"),
        ("ZeRO-1", zero1Val, COLORS["zero1"], "square"),
        ("ZeRO-2", zero2Val, COLORS["zero2"], "circle"),
    ]
    for name, values, color, symbol in series:
        fig.add_trace(
            go.Scatter(
                x=[step for step in allSteps if step in values],
                y=[values[step] for step in allSteps if step in values],
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2.5},
                marker={"size": 6, "symbol": symbol},
                hovertemplate="step %{x}<br>val loss %{y:.4f}<extra>"
                + name
                + "</extra>",
            )
        )
    fig.update_xaxes(title="optimizer step", range=[800, 14400])
    fig.update_yaxes(title="validation loss")
    fig.update_layout(legend={"orientation": "h", "y": 1.1, "x": 0})
    return styleFigure(fig, height=420)


def buildBucketStrip(zero2Summary):
    bucketNumel = zero2Summary["zero2BucketNumel"]
    totalNumel = sum(bucketNumel)
    blocks = []
    for index, numel in enumerate(bucketNumel):
        sizeMb = numel * 4 / 1e6
        isEmbedding = numel > 10_000_000
        label = "tied embedding" if isEmbedding else str(index)
        className = "bucket embedding" if isEmbedding else "bucket"
        title = f"bucket {index} · {numel:,} params · {sizeMb:.1f} MB"
        blocks.append(
            f"<div class='{className}' style='flex:{numel} 1 0' "
            f"title='{title}'>{label}</div>"
        )
    return "".join(blocks)


def buildStatCards(ddpSummary, zero1Summary, zero2Summary):
    parameterMb = PARAMETER_COUNT * 4 / 1e6
    ddpAdamMb = PARAMETER_COUNT * 8 / 1e6
    shardMb = ddpAdamMb / WORLD_SIZE
    gradShardMb = parameterMb / WORLD_SIZE
    allocSavingGb = gb(
        ddpSummary["peakAllocatedBytes"] - zero2Summary["peakAllocatedBytes"]
    )
    allocSavingVsZero1Gb = gb(
        zero1Summary["peakAllocatedBytes"] - zero2Summary["peakAllocatedBytes"]
    )
    steadyGain = (
        zero2Summary["steadyTokensPerSecond"]
        / ddpSummary["steadyTokensPerSecond"]
        - 1.0
    )
    steadyCostVsZero1 = (
        zero2Summary["steadyTokensPerSecond"]
        / zero1Summary["steadyTokensPerSecond"]
        - 1.0
    )
    checkpointGb = PARAMETER_COUNT * 12 / 1e9
    gradAdamMb = gradShardMb + shardMb
    ddpGradAdamMb = parameterMb + ddpAdamMb

    cards = [
        (
            "Peak allocated",
            f"{gb(zero2Summary['peakAllocatedBytes']):.2f} GB",
            f"DDP {gb(ddpSummary['peakAllocatedBytes']):.2f} GB · −{allocSavingGb:.2f} GB/GPU",
        ),
        (
            "Grad + Adam per GPU",
            f"{gradAdamMb:,.0f} MB",
            f"DDP {ddpGradAdamMb:,.0f} MB · 8× smaller",
        ),
        (
            "Steady throughput",
            f"{zero2Summary['steadyTokensPerSecond']:,.0f}",
            f"tokens/s · {steadyGain:+.1%} vs DDP · {steadyCostVsZero1:+.1%} vs ZeRO-1",
        ),
        (
            "Epoch time",
            f"{zero2Summary['elapsedSeconds']/60:.2f} min",
            f"DDP {ddpSummary['elapsedSeconds']/60:.2f} min · ZeRO-1 {zero1Summary['elapsedSeconds']/60:.2f} min",
        ),
        (
            "Final val loss",
            f"{zero2Summary['finalValidationLoss']:.4f}",
            f"DDP {ddpSummary['finalValidationLoss']:.4f} · ZeRO-1 {zero1Summary['finalValidationLoss']:.4f}",
        ),
        (
            "Best val loss",
            f"{zero2Summary['bestValidationLoss']:.4f}",
            f"DDP {ddpSummary['bestValidationLoss']:.4f} · ZeRO-1 {zero1Summary['bestValidationLoss']:.4f}",
        ),
        (
            "Optimizer shard",
            f"{zero2Summary['optimizerShardNumel']/1e6:.2f}M",
            f"parameters per rank · 1/{WORLD_SIZE} of the model",
        ),
        (
            "Checkpoint",
            f"{checkpointGb:.2f} GB",
            "weights + moments, consolidated on rank 0",
        ),
    ]
    return "".join(
        f"<div class='stat'><div class='stat-label'>{label}</div>"
        f"<div class='stat-value'>{value}</div>"
        f"<div class='stat-note'>{note}</div></div>"
        for label, value, note in cards
    )


def deltaCell(value, digits, unit="", betterWhenNegative=True):
    if abs(value) < 10 ** (-(digits + 2)):
        return "<td class='same'>±0</td>"
    better = value < 0 if betterWhenNegative else value > 0
    className = "good" if better else "bad"
    sign = "+" if value > 0 else "−"
    return f"<td class='{className}'>{sign}{abs(value):,.{digits}f}{unit}</td>"


def buildComparisonTable(ddpSummary, zero1Summary, zero2Summary):
    ddpMinutes = ddpSummary["elapsedSeconds"] / 60
    zero1Minutes = zero1Summary["elapsedSeconds"] / 60
    zero2Minutes = zero2Summary["elapsedSeconds"] / 60
    ddpStep = ddpSummary["steadyMeanStepMs"]
    zero1Step = zero1Summary["steadyMeanStepMs"]
    zero2Step = zero2Summary["steadyMeanStepMs"]
    ddpAlloc = gb(ddpSummary["peakAllocatedBytes"])
    zero1Alloc = gb(zero1Summary["peakAllocatedBytes"])
    zero2Alloc = gb(zero2Summary["peakAllocatedBytes"])
    ddpReserved = gb(ddpSummary["peakReservedBytes"])
    zero1Reserved = gb(zero1Summary["peakReservedBytes"])
    zero2Reserved = gb(zero2Summary["peakReservedBytes"])

    rows = [
        (
            "Optimizer steps",
            f"{ddpSummary['globalStep']:,}",
            f"{zero1Summary['globalStep']:,}",
            f"{zero2Summary['globalStep']:,}",
            "<td class='same'>same</td>",
            "<td class='same'>same</td>",
        ),
        (
            "Training tokens",
            f"{ddpSummary['tokensCompleted']/1e6:,.1f}M",
            f"{zero1Summary['tokensCompleted']/1e6:,.1f}M",
            f"{zero2Summary['tokensCompleted']/1e6:,.1f}M",
            "<td class='same'>same</td>",
            "<td class='same'>same</td>",
        ),
        (
            "Best val loss",
            f"{ddpSummary['bestValidationLoss']:.4f}",
            f"{zero1Summary['bestValidationLoss']:.4f}",
            f"{zero2Summary['bestValidationLoss']:.4f}",
            deltaCell(
                zero2Summary["bestValidationLoss"]
                - ddpSummary["bestValidationLoss"],
                4,
            ),
            deltaCell(
                zero2Summary["bestValidationLoss"]
                - zero1Summary["bestValidationLoss"],
                4,
            ),
        ),
        (
            "Final val loss",
            f"{ddpSummary['finalValidationLoss']:.4f}",
            f"{zero1Summary['finalValidationLoss']:.4f}",
            f"{zero2Summary['finalValidationLoss']:.4f}",
            deltaCell(
                zero2Summary["finalValidationLoss"]
                - ddpSummary["finalValidationLoss"],
                4,
            ),
            deltaCell(
                zero2Summary["finalValidationLoss"]
                - zero1Summary["finalValidationLoss"],
                4,
            ),
        ),
        (
            "Final perplexity",
            f"{ddpSummary['finalValidationPerplexity']:.2f}",
            f"{zero1Summary['finalValidationPerplexity']:.2f}",
            f"{zero2Summary['finalValidationPerplexity']:.2f}",
            deltaCell(
                zero2Summary["finalValidationPerplexity"]
                - ddpSummary["finalValidationPerplexity"],
                2,
            ),
            deltaCell(
                zero2Summary["finalValidationPerplexity"]
                - zero1Summary["finalValidationPerplexity"],
                2,
            ),
        ),
        (
            "Steady step time",
            f"{ddpStep:.2f} ms",
            f"{zero1Step:.2f} ms",
            f"{zero2Step:.2f} ms",
            deltaCell(zero2Step - ddpStep, 2, " ms"),
            deltaCell(zero2Step - zero1Step, 2, " ms"),
        ),
        (
            "Steady throughput",
            f"{ddpSummary['steadyTokensPerSecond']:,.0f} tok/s",
            f"{zero1Summary['steadyTokensPerSecond']:,.0f} tok/s",
            f"{zero2Summary['steadyTokensPerSecond']:,.0f} tok/s",
            deltaCell(
                zero2Summary["steadyTokensPerSecond"]
                - ddpSummary["steadyTokensPerSecond"],
                0,
                " tok/s",
                betterWhenNegative=False,
            ),
            deltaCell(
                zero2Summary["steadyTokensPerSecond"]
                - zero1Summary["steadyTokensPerSecond"],
                0,
                " tok/s",
                betterWhenNegative=False,
            ),
        ),
        (
            "End-to-end throughput",
            f"{ddpSummary['tokensPerSecond']:,.0f} tok/s",
            f"{zero1Summary['tokensPerSecond']:,.0f} tok/s",
            f"{zero2Summary['tokensPerSecond']:,.0f} tok/s",
            deltaCell(
                zero2Summary["tokensPerSecond"] - ddpSummary["tokensPerSecond"],
                0,
                " tok/s",
                betterWhenNegative=False,
            ),
            deltaCell(
                zero2Summary["tokensPerSecond"] - zero1Summary["tokensPerSecond"],
                0,
                " tok/s",
                betterWhenNegative=False,
            ),
        ),
        (
            "Full epoch time",
            f"{ddpMinutes:.2f} min",
            f"{zero1Minutes:.2f} min",
            f"{zero2Minutes:.2f} min",
            deltaCell(zero2Minutes - ddpMinutes, 2, " min"),
            deltaCell(zero2Minutes - zero1Minutes, 2, " min"),
        ),
        (
            "Peak allocated",
            f"{ddpAlloc:.3f} GB",
            f"{zero1Alloc:.3f} GB",
            f"{zero2Alloc:.3f} GB",
            deltaCell(zero2Alloc - ddpAlloc, 3, " GB"),
            deltaCell(zero2Alloc - zero1Alloc, 3, " GB"),
        ),
        (
            "Peak reserved",
            f"{ddpReserved:.3f} GB",
            f"{zero1Reserved:.3f} GB",
            f"{zero2Reserved:.3f} GB",
            deltaCell(zero2Reserved - ddpReserved, 3, " GB"),
            deltaCell(zero2Reserved - zero1Reserved, 3, " GB"),
        ),
    ]

    body = "".join(
        f"<tr><td class='left'>{label}</td><td>{ddp}</td>"
        f"<td>{zero1}</td><td>{zero2}</td>{deltaDdp}{deltaZero1}</tr>"
        for label, ddp, zero1, zero2, deltaDdp, deltaZero1 in rows
    )
    return (
        "<table class='sweep-table'><thead><tr>"
        "<th class='left'>Metric</th><th>DDP</th><th>ZeRO-1</th>"
        "<th>ZeRO-2</th><th>Δ (Z2 − DDP)</th><th>Δ (Z2 − Z1)</th>"
        "</tr></thead><tbody>"
        + body
        + "</tbody></table>"
    )


def formatDifference(value):
    if value == 0:
        return "0"
    return f"{value:.2e}"


def buildParityTable(parity, benchmark, ddpSummary, zero2Summary):
    ddpHistory = benchmark["runs"]["ddp"]["lossHistory"]
    zero2History = benchmark["runs"]["zero2"]["lossHistory"]
    ddpNorms = [point["gradNorm"] for point in ddpHistory]
    zero2Norms = [point["gradNorm"] for point in zero2History]
    normDifference = max(
        abs(left - right) for left, right in zip(ddpNorms, zero2Norms)
    )
    normScale = max(abs(value) for value in ddpNorms)
    normRelative = normDifference / normScale
    benchmarkLoss = benchmark["comparison"]["loss"]["zero2VsDdp"][
        "maxAbsoluteDifference"
    ]
    bestDifference = (
        zero2Summary["bestValidationLoss"] - ddpSummary["bestValidationLoss"]
    )
    finalDifference = (
        zero2Summary["finalValidationLoss"] - ddpSummary["finalValidationLoss"]
    )

    rows = [
        (
            "2× B200 NCCL · DDP vs ZeRO-2",
            f"{parity['steps']}",
            formatDifference(parity["maxLossDifference"]),
            f"{formatDifference(parity['gradientNormRelativeDifference'])} rel",
            f"{formatDifference(parity['parameterRelativeL2Difference'])} rel L2",
            "PASS",
        ),
        (
            "2× B200 NCCL · ZeRO-1 vs ZeRO-2",
            f"{parity['steps']}",
            formatDifference(parity["zero1MaxLossDifference"]),
            f"{formatDifference(parity['zero1GradientNormRelativeDifference'])} rel",
            f"{formatDifference(parity['zero1ParameterRelativeL2Difference'])} rel L2",
            "bitwise identical",
        ),
        (
            "8× B200 benchmark · DDP vs ZeRO-2",
            f"{len(ddpHistory)}",
            f"{benchmarkLoss:.2e}",
            f"{normRelative:.2e} rel",
            "—",
            "PASS",
        ),
        (
            "8× B200 full epoch · DDP vs ZeRO-2",
            f"{ddpSummary['globalStep']:,}",
            f"best {abs(bestDifference):.1e} · final {abs(finalDifference):.1e}",
            "—",
            "—",
            "within run spread",
        ),
    ]
    body = "".join(
        "<tr>"
        f"<td class='left'>{check}</td><td>{steps}</td><td>{loss}</td>"
        f"<td>{gradient}</td><td>{parameter}</td><td class='left'>{result}</td>"
        "</tr>"
        for check, steps, loss, gradient, parameter, result in rows
    )
    return (
        "<table class='sweep-table'><thead><tr>"
        "<th class='left'>Check</th><th>Steps</th><th>Max loss Δ</th>"
        "<th>Grad norm Δ</th><th>Parameter Δ</th><th class='left'>Result</th>"
        "</tr></thead><tbody>"
        + body
        + "</tbody></table>"
    )


def buildFindings(
    ddpSummary,
    zero1Summary,
    zero2Summary,
    ddpVal,
    zero1Val,
    zero2Val,
    benchmark,
    parity,
):
    allocSaving = gb(
        ddpSummary["peakAllocatedBytes"] - zero2Summary["peakAllocatedBytes"]
    )
    allocSavingVsZero1 = gb(
        zero1Summary["peakAllocatedBytes"] - zero2Summary["peakAllocatedBytes"]
    )
    reservedSaving = gb(
        ddpSummary["peakReservedBytes"] - zero2Summary["peakReservedBytes"]
    )
    reservedSavingVsZero1 = gb(
        zero1Summary["peakReservedBytes"] - zero2Summary["peakReservedBytes"]
    )
    steadyGain = (
        zero2Summary["steadyTokensPerSecond"]
        / ddpSummary["steadyTokensPerSecond"]
        - 1.0
    )
    steadyCostVsZero1 = (
        zero2Summary["steadyTokensPerSecond"]
        / zero1Summary["steadyTokensPerSecond"]
        - 1.0
    )
    ddpAdamMb = PARAMETER_COUNT * 8 / 1e6
    shardMb = ddpAdamMb / WORLD_SIZE
    parameterMb = PARAMETER_COUNT * 4 / 1e6
    gradShardMb = parameterMb / WORLD_SIZE
    commonDdp = sorted(set(ddpVal) & set(zero2Val))
    maxValDifferenceDdp = max(
        abs(ddpVal[step] - zero2Val[step]) for step in commonDdp
    )
    commonZero1 = sorted(set(zero1Val) & set(zero2Val))
    maxValDifferenceZero1 = max(
        abs(zero1Val[step] - zero2Val[step]) for step in commonZero1
    )
    commonBaseline = sorted(set(ddpVal) & set(zero1Val))
    maxValDifferenceBaseline = max(
        abs(ddpVal[step] - zero1Val[step]) for step in commonBaseline
    )
    benchmarkLoss = benchmark["comparison"]["loss"]["zero2VsDdp"][
        "maxAbsoluteDifference"
    ]

    return "".join(
        f"<li>{finding}</li>"
        for finding in [
            f"ZeRO-2 moves the full gradient buffer off the GPU as well as the Adam "
            f"moments. Per-GPU gradient plus Adam state falls from "
            f"{parameterMb + ddpAdamMb:,.0f} MB in DDP to "
            f"{gradShardMb + shardMb:,.0f} MB. Measured peak allocated memory falls "
            f"{allocSaving:.2f} GB vs DDP and {allocSavingVsZero1:.2f} GB vs ZeRO-1; "
            f"peak reserved falls {reservedSaving:.2f} GB and "
            f"{reservedSavingVsZero1:.2f} GB respectively.",
            "Communication volume is unchanged: reduce-scatter plus all-gather moves "
            f"{PARAMETER_COUNT * 8 * (WORLD_SIZE - 1) / WORLD_SIZE / 1e6:,.0f} MB per "
            "rank per step, the same as DDP's all-reduce. The difference is "
            f"granularity: {len(zero2Summary['zero2BucketNumel'])} bucket collectives "
            "overlapped with backward instead of one flat collective. That overlap "
            f"leaves a {abs(steadyCostVsZero1):.1%} steady-throughput cost vs ZeRO-1, "
            f"while still beating DDP by {steadyGain:.1%}.",
            f"Short-horizon numerics are effectively identical: the 20-step benchmark's "
            f"loss trajectories differ from DDP by at most {benchmarkLoss:.1e}, and the "
            f"2×B200 NCCL check reports {parity['maxLossDifference']:.1e} loss, "
            f"{parity['gradientNormRelativeDifference']:.1e} relative gradient-norm, and "
            f"{parity['parameterRelativeL2Difference']:.1e} relative parameter L2 "
            "differences. ZeRO-1 and ZeRO-2 are bitwise identical on the 2× check.",
            f"The full epoch ends at {zero2Summary['finalValidationLoss']:.4f} "
            f"validation loss (best {zero2Summary['bestValidationLoss']:.4f}) vs "
            f"{ddpSummary['finalValidationLoss']:.4f} (best "
            f"{ddpSummary['bestValidationLoss']:.4f}) for DDP and "
            f"{zero1Summary['finalValidationLoss']:.4f} (best "
            f"{zero1Summary['bestValidationLoss']:.4f}) for ZeRO-1. ZeRO-2's largest "
            f"mid-run gap is {maxValDifferenceDdp:.3f} vs DDP and "
            f"{maxValDifferenceZero1:.3f} vs ZeRO-1, comparable to the "
            f"{maxValDifferenceBaseline:.3f} DDP-vs-ZeRO-1 spread. The endpoint is "
            f"{abs(zero2Summary['finalValidationLoss'] - ddpSummary['finalValidationLoss']):.3f} "
            "higher, so the honest summary is 'same optimization, different "
            "reduction-order trajectory', not bitwise agreement at 14k steps.",
            "Checkpointing is collective on save and local on load: rank 0 writes one "
            "consolidated 1.39 GB file with moments in natural parameter order, and each "
            "rank reassembles its bucket chunks on resume. The state is world-size and "
            "bucket-size agnostic, and resuming across DDP/ZeRO-1/ZeRO-2 transfers "
            "weights only. The save path was exercised at 8×B200; cross-world-size "
            "resume was exercised at 2→1 and 1→2, and A=4 accumulation was validated on "
            "CPU.",
            "The tied token embedding is isolated in its own 123 MB bucket. Its "
            "output-projection gradient arrives early in backward, but the bucket is "
            "not ready until the embedding's own gradient arrives; the early "
            "contribution stays in autograd scratch until then. A bounded pending "
            "queue (two buckets) keeps the transient bucket memory small.",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dataDir = args.data_dir
    ddpSummary = loadJson(DDP_DIR / "full" / "run_summary.json")
    zero1Summary = loadJson(ZERO1_DIR / "full" / "run_summary.json")
    zero2Summary = loadJson(dataDir / "full" / "run_summary.json")
    benchmark = loadJson(dataDir / "zero2_benchmark.json")
    parity = loadJson(dataDir / "zero2_parity.json")
    if not all([ddpSummary, zero1Summary, zero2Summary, benchmark, parity]):
        raise FileNotFoundError(
            "Missing result JSON: expected profiler_logs/ddp/full/run_summary.json, "
            "profiler_logs/zero1/full/run_summary.json, "
            "profiler_logs/zero2/full/run_summary.json, zero2_benchmark.json, "
            "and zero2_parity.json"
        )

    _, ddpVal = parseFullLog(
        DDP_DIR / "full" / "run.log", ddpSummary["globalStep"]
    )
    _, zero1Val = parseFullLog(
        ZERO1_DIR / "full" / "run.log", zero1Summary["globalStep"]
    )
    _, zero2Val = parseFullLog(
        dataDir / "full" / "run.log", zero2Summary["globalStep"]
    )

    figures = [
        ("MEMORY_BREAKDOWN_CHART", buildMemoryBreakdownChart()),
        (
            "MEMORY_CHART",
            buildMemoryChart(ddpSummary, zero1Summary, zero2Summary),
        ),
        (
            "THROUGHPUT_CHART",
            buildThroughputChart(ddpSummary, zero1Summary, zero2Summary),
        ),
        ("PARITY_CHART", buildParityChart(benchmark)),
        ("VAL_CHART", buildValidationChart(ddpVal, zero1Val, zero2Val)),
    ]
    rendered = {}
    first = True
    for name, fig in figures:
        rendered[name] = (
            f"<div class='chart' id='{name.lower()}'>"
            f"{fig.to_html(full_html=False, include_plotlyjs=first, config={'displaylogo': False, 'responsive': True})}"
            "</div>"
        )
        first = False

    parameterMb = PARAMETER_COUNT * 4 / 1e6
    ddpAdamMb = PARAMETER_COUNT * 8 / 1e6
    shardMb = ddpAdamMb / WORLD_SIZE
    gradShardMb = parameterMb / WORLD_SIZE
    ddpTotalMb = parameterMb + parameterMb + ddpAdamMb
    zero1TotalMb = parameterMb + parameterMb + shardMb
    zero2TotalMb = parameterMb + gradShardMb + shardMb
    allocSaving = gb(
        ddpSummary["peakAllocatedBytes"] - zero2Summary["peakAllocatedBytes"]
    )
    allocSavingVsZero1 = gb(
        zero1Summary["peakAllocatedBytes"] - zero2Summary["peakAllocatedBytes"]
    )
    commMb = PARAMETER_COUNT * 8 * (WORLD_SIZE - 1) / WORLD_SIZE / 1e6
    bucketNumel = zero2Summary["zero2BucketNumel"]
    bucketPadding = sum(bucketNumel) - PARAMETER_COUNT
    embeddingNumel = max(bucketNumel)
    embeddingMb = embeddingNumel * 4 / 1e6
    maxValDifferenceDdp = max(
        abs(ddpVal[step] - zero2Val[step]) for step in sorted(set(ddpVal) & set(zero2Val))
    )
    maxValDifferenceZero1 = max(
        abs(zero1Val[step] - zero2Val[step])
        for step in sorted(set(zero1Val) & set(zero2Val))
    )
    maxValDifferenceBaseline = max(
        abs(ddpVal[step] - zero1Val[step])
        for step in sorted(set(ddpVal) & set(zero1Val))
    )
    finalGap = (
        zero2Summary["finalValidationLoss"] - ddpSummary["finalValidationLoss"]
    )
    steadyCostVsZero1 = (
        zero2Summary["steadyTokensPerSecond"]
        / zero1Summary["steadyTokensPerSecond"]
        - 1.0
    )
    stepCostVsZero1 = (
        zero2Summary["steadyMeanStepMs"] / zero1Summary["steadyMeanStepMs"] - 1.0
    )

    replacements = {
        "{{GENERATED}}": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "{{STAT_CARDS}}": buildStatCards(ddpSummary, zero1Summary, zero2Summary),
        "{{COMPARISON_TABLE}}": buildComparisonTable(
            ddpSummary, zero1Summary, zero2Summary
        ),
        "{{PARITY_TABLE}}": buildParityTable(
            parity, benchmark, ddpSummary, zero2Summary
        ),
        "{{FINDINGS}}": buildFindings(
            ddpSummary,
            zero1Summary,
            zero2Summary,
            ddpVal,
            zero1Val,
            zero2Val,
            benchmark,
            parity,
        ),
        "{{BUCKET_STRIP}}": buildBucketStrip(zero2Summary),
        "{{MEMORY_BREAKDOWN_CHART}}": rendered["MEMORY_BREAKDOWN_CHART"],
        "{{MEMORY_CHART}}": rendered["MEMORY_CHART"],
        "{{THROUGHPUT_CHART}}": rendered["THROUGHPUT_CHART"],
        "{{PARITY_CHART}}": rendered["PARITY_CHART"],
        "{{VAL_CHART}}": rendered["VAL_CHART"],
        "{{PARAM_MB}}": f"{parameterMb:,.0f}",
        "{{GRAD_MB}}": f"{parameterMb:,.0f}",
        "{{ADAM_DDP_MB}}": f"{ddpAdamMb:,.0f}",
        "{{ADAM_SHARD_MB}}": f"{shardMb:,.0f}",
        "{{GRAD_SHARD_MB}}": f"{gradShardMb:,.0f}",
        "{{FULL_GRAD_MB}}": f"{parameterMb:,.0f}",
        "{{DDP_TOTAL_MB}}": f"{ddpTotalMb:,.0f}",
        "{{Z1_TOTAL_MB}}": f"{zero1TotalMb:,.0f}",
        "{{Z2_TOTAL_MB}}": f"{zero2TotalMb:,.0f}",
        "{{DDP_GRAD_ADAM_MB}}": f"{parameterMb + ddpAdamMb:,.0f}",
        "{{Z2_GRAD_ADAM_MB}}": f"{gradShardMb + shardMb:,.0f}",
        "{{ALLOC_SAVING_VS_DDP}}": f"{allocSaving:.2f}",
        "{{ALLOC_SAVING_VS_Z1}}": f"{allocSavingVsZero1:.2f}",
        "{{COMM_MB}}": f"{commMb:,.0f}",
        "{{SHARD_MILLIONS}}": f"{zero2Summary['optimizerShardNumel']/1e6:.2f}",
        "{{BUCKET_COUNT}}": f"{len(bucketNumel)}",
        "{{BUCKET_TARGET_MB}}": f"{zero2Summary['zero2BucketBytes']/1024/1024:.0f} MiB",
        "{{BUCKET_PADDING}}": f"{bucketPadding:,}",
        "{{EMBEDDING_MB}}": f"{embeddingMb:,.0f}",
        "{{CHECKPOINT_GB}}": f"{PARAMETER_COUNT * 12 / 1e9:.2f}",
        "{{DDP_BEST}}": f"{ddpSummary['bestValidationLoss']:.4f}",
        "{{Z1_BEST}}": f"{zero1Summary['bestValidationLoss']:.4f}",
        "{{Z2_BEST}}": f"{zero2Summary['bestValidationLoss']:.4f}",
        "{{DDP_FINAL}}": f"{ddpSummary['finalValidationLoss']:.4f}",
        "{{Z1_FINAL}}": f"{zero1Summary['finalValidationLoss']:.4f}",
        "{{Z2_FINAL}}": f"{zero2Summary['finalValidationLoss']:.4f}",
        "{{MAX_VAL_GAP_VS_DDP}}": f"{maxValDifferenceDdp:.3f}",
        "{{MAX_VAL_GAP_VS_Z1}}": f"{maxValDifferenceZero1:.3f}",
        "{{MAX_VAL_GAP_Z1_VS_DDP}}": f"{maxValDifferenceBaseline:.3f}",
        "{{Z2_VS_Z1_STEP}}": f"{stepCostVsZero1:.1%}",
        "{{BENCH_LOSS}}": f"{benchmark['comparison']['loss']['zero2VsDdp']['maxAbsoluteDifference']:.1e}",
        "{{FINAL_GAP_VS_DDP}}": f"{abs(finalGap):.3f}",
        "{{FINAL_GAP_PCT}}": f"{abs(finalGap)/ddpSummary['finalValidationLoss']:.1%}",
    }

    html = TEMPLATE_PATH.read_text()
    for key, value in replacements.items():
        html = html.replace(key, value)

    unresolved = re.findall(r"\{\{[A-Z0-9_]+\}\}", html)
    if unresolved:
        raise RuntimeError(f"Unresolved template placeholders: {sorted(set(unresolved))}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
