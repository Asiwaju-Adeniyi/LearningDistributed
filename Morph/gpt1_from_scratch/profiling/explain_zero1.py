#!/usr/bin/env python3
"""Generate a standalone explainer for the GPT-1 ZeRO-1 training run."""

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = PROJECT_DIR / "profiler_logs" / "zero1"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "explainer.html"
DDP_DIR = PROJECT_DIR / "profiler_logs" / "ddp"
TEMPLATE_PATH = SCRIPT_DIR / "explainer_zero1_template.html"

PARAMETER_COUNT = 116_169_216
WORLD_SIZE = 8
CONTEXT_LEN = 512

COLORS = {
    "ddp": "#3b6fe0",
    "zero1": "#e4572e",
    "params": "#dbe7ff",
    "grads": "#b9ccff",
    "adam": "#ffe0d5",
    "teal": "#2a9d8f",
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
    bytesPerParam = 4
    parameterMb = PARAMETER_COUNT * bytesPerParam / 1e6
    ddpMomentsMb = PARAMETER_COUNT * 2 * bytesPerParam / 1e6
    shardMomentsMb = ddpMomentsMb / WORLD_SIZE

    categories = ["Parameters", "Gradients", "Adam moments"]
    ddpValues = [parameterMb, parameterMb, ddpMomentsMb]
    zeroValues = [parameterMb, parameterMb, shardMomentsMb]
    colors = [COLORS["params"], COLORS["grads"], COLORS["adam"]]

    fig = go.Figure()
    for category, ddpValue, zeroValue, color in zip(
        categories, ddpValues, zeroValues, colors
    ):
        fig.add_trace(
            go.Bar(
                y=["DDP", "ZeRO-1"],
                x=[ddpValue, zeroValue],
                name=category,
                orientation="h",
                marker_color=color,
                marker_line={"color": "white", "width": 1},
                text=[f"{ddpValue:,.0f} MB", f"{zeroValue:,.0f} MB"],
                textposition="inside",
                insidetextanchor="middle",
                textfont={"size": 11},
                hovertemplate="%{y}<br>" + category + " %{x:,.0f} MB<extra></extra>",
            )
        )

    ddpTotal = sum(ddpValues)
    zeroTotal = sum(zeroValues)
    fig.add_annotation(
        x=ddpTotal + 40,
        y="DDP",
        text=f"<b>{ddpTotal:,.0f} MB</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 13},
    )
    fig.add_annotation(
        x=zeroTotal + 40,
        y="ZeRO-1",
        text=f"<b>{zeroTotal:,.0f} MB</b>",
        showarrow=False,
        xanchor="left",
        font={"size": 13, "color": COLORS["zero1"]},
    )
    fig.update_layout(barmode="stack", showlegend=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="MB per GPU (theoretical, FP32)", range=[0, 2250])
    return styleFigure(fig, height=300)


def buildMemoryChart(ddpSummary, zeroSummary):
    labels = ["DDP", "ZeRO-1"]
    allocated = [
        gb(ddpSummary["peakAllocatedBytes"]),
        gb(zeroSummary["peakAllocatedBytes"]),
    ]
    reserved = [
        gb(ddpSummary["peakReservedBytes"]),
        gb(zeroSummary["peakReservedBytes"]),
    ]

    fig = go.Figure()
    for name, values, color in [
        ("Peak allocated", allocated, COLORS["ddp"]),
        ("Peak reserved", reserved, COLORS["zero1"]),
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
    return styleFigure(fig, height=360)


def buildThroughputChart(ddpSummary, zeroSummary):
    labels = ["Steady-state", "End-to-end"]
    ddpValues = [
        ddpSummary["steadyTokensPerSecond"],
        ddpSummary["tokensPerSecond"],
    ]
    zeroValues = [
        zeroSummary["steadyTokensPerSecond"],
        zeroSummary["tokensPerSecond"],
    ]

    fig = go.Figure()
    for name, values, color in [
        ("DDP", ddpValues, COLORS["ddp"]),
        ("ZeRO-1", zeroValues, COLORS["zero1"]),
    ]:
        fig.add_trace(
            go.Bar(
                x=labels,
                y=values,
                name=name,
                marker_color=color,
                text=[f"{value/1000:,.0f}k" for value in values],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x}<br>" + name + " %{y:,.0f} tok/s<extra></extra>",
            )
        )
    for index, (ddpValue, zeroValue) in enumerate(zip(ddpValues, zeroValues)):
        gain = zeroValue / ddpValue - 1.0
        fig.add_annotation(
            x=labels[index],
            y=zeroValue + 24000,
            text=f"<b>{gain:+.1%}</b>",
            showarrow=False,
            font={"size": 12, "color": COLORS["zero1"]},
        )
    fig.update_layout(barmode="group", legend={"orientation": "h", "y": 1.12, "x": 0})
    fig.update_yaxes(title="tokens per second", range=[0, 465000])
    return styleFigure(fig, height=360)


def buildParityChart(benchmark):
    ddpRun = benchmark["runs"]["ddp"]["lossHistory"]
    zeroRun = benchmark["runs"]["zero1"]["lossHistory"]
    steps = [point["step"] for point in ddpRun]
    ddpLosses = [point["loss"] for point in ddpRun]
    zeroLosses = [point["loss"] for point in zeroRun]
    differences = [abs(left - right) for left, right in zip(ddpLosses, zeroLosses)]
    plotDifferences = [max(value, 1e-12) for value in differences]
    maxDifference = max(differences)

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
            y=zeroLosses,
            mode="lines",
            name="ZeRO-1",
            line={"color": COLORS["zero1"], "width": 2, "dash": "dash"},
            hovertemplate="step %{x}<br>loss %{y:.6f}<extra>ZeRO-1</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=plotDifferences,
            mode="lines+markers",
            name="|Δ loss|",
            line={"color": COLORS["teal"], "width": 2},
            marker={"size": 5},
            hovertemplate="step %{x}<br>|Δ| %{y:.2e}<extra></extra>",
            showlegend=False,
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
        range=[-10, -6],
        tickvals=[1e-10, 1e-9, 1e-8, 1e-7],
        ticktext=["1e-10", "1e-9", "1e-8", "1e-7"],
        row=2,
        col=1,
    )
    fig.update_xaxes(title="optimizer step", row=2, col=1)
    fig.update_layout(
        legend={"orientation": "h", "y": 1.1, "x": 0},
        hovermode="x unified",
    )
    return styleFigure(fig, height=470)


def buildValidationChart(ddpVal, zeroVal):
    allSteps = sorted(set(ddpVal) | set(zeroVal))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[step for step in allSteps if step in ddpVal],
            y=[ddpVal[step] for step in allSteps if step in ddpVal],
            mode="lines+markers",
            name="DDP",
            line={"color": COLORS["ddp"], "width": 2.5},
            marker={"size": 6, "symbol": "diamond"},
            hovertemplate="step %{x}<br>val loss %{y:.4f}<extra>DDP</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[step for step in allSteps if step in zeroVal],
            y=[zeroVal[step] for step in allSteps if step in zeroVal],
            mode="lines+markers",
            name="ZeRO-1",
            line={"color": COLORS["zero1"], "width": 2.5},
            marker={"size": 6, "symbol": "circle"},
            hovertemplate="step %{x}<br>val loss %{y:.4f}<extra>ZeRO-1</extra>",
        )
    )
    fig.update_xaxes(title="optimizer step", range=[800, 14400])
    fig.update_yaxes(title="validation loss")
    fig.update_layout(legend={"orientation": "h", "y": 1.1, "x": 0})
    return styleFigure(fig, height=400)


def buildStatCards(ddpSummary, zeroSummary):
    parameterMb = PARAMETER_COUNT * 4 / 1e6
    ddpAdamMb = PARAMETER_COUNT * 8 / 1e6
    shardMb = ddpAdamMb / WORLD_SIZE
    allocSavingGb = gb(
        ddpSummary["peakAllocatedBytes"] - zeroSummary["peakAllocatedBytes"]
    )
    steadyGain = (
        zeroSummary["steadyTokensPerSecond"]
        / ddpSummary["steadyTokensPerSecond"]
        - 1.0
    )
    checkpointGb = PARAMETER_COUNT * 12 / 1e9

    cards = [
        (
            "Peak allocated",
            f"{gb(zeroSummary['peakAllocatedBytes']):.2f} GB",
            f"DDP {gb(ddpSummary['peakAllocatedBytes']):.2f} GB · −{allocSavingGb:.2f} GB/GPU",
        ),
        (
            "Adam per GPU",
            f"{shardMb:,.0f} MB",
            f"DDP {ddpAdamMb:,.0f} MB · {ddpAdamMb/shardMb:.0f}× smaller",
        ),
        (
            "Steady throughput",
            f"{zeroSummary['steadyTokensPerSecond']:,.0f}",
            f"tokens/s · {steadyGain:+.1%} vs DDP",
        ),
        (
            "Epoch time",
            f"{zeroSummary['elapsedSeconds']/60:.1f} min",
            f"DDP {ddpSummary['elapsedSeconds']/60:.1f} min",
        ),
        (
            "Final val loss",
            f"{zeroSummary['finalValidationLoss']:.4f}",
            f"DDP {ddpSummary['finalValidationLoss']:.4f}",
        ),
        (
            "Best val loss",
            f"{zeroSummary['bestValidationLoss']:.4f}",
            f"DDP {ddpSummary['bestValidationLoss']:.4f}",
        ),
        (
            "Optimizer shard",
            f"{zeroSummary['optimizerShardNumel']/1e6:.2f}M",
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
    return (
        f"<td class='{className}'>{sign}{abs(value):,.{digits}f}{unit}</td>"
    )


def buildComparisonTable(ddpSummary, zeroSummary):
    ddpMinutes = ddpSummary["elapsedSeconds"] / 60
    zeroMinutes = zeroSummary["elapsedSeconds"] / 60
    ddpStep = ddpSummary["steadyMeanStepMs"]
    zeroStep = zeroSummary["steadyMeanStepMs"]
    ddpAlloc = gb(ddpSummary["peakAllocatedBytes"])
    zeroAlloc = gb(zeroSummary["peakAllocatedBytes"])
    ddpReserved = gb(ddpSummary["peakReservedBytes"])
    zeroReserved = gb(zeroSummary["peakReservedBytes"])

    rows = [
        (
            "Optimizer steps",
            f"{ddpSummary['globalStep']:,}",
            f"{zeroSummary['globalStep']:,}",
            "<td class='same'>same</td>",
        ),
        (
            "Training tokens",
            f"{ddpSummary['tokensCompleted']/1e6:,.1f}M",
            f"{zeroSummary['tokensCompleted']/1e6:,.1f}M",
            "<td class='same'>same</td>",
        ),
        (
            "Best val loss",
            f"{ddpSummary['bestValidationLoss']:.4f}",
            f"{zeroSummary['bestValidationLoss']:.4f}",
            deltaCell(
                zeroSummary["bestValidationLoss"]
                - ddpSummary["bestValidationLoss"],
                4,
            ),
        ),
        (
            "Final val loss",
            f"{ddpSummary['finalValidationLoss']:.4f}",
            f"{zeroSummary['finalValidationLoss']:.4f}",
            deltaCell(
                zeroSummary["finalValidationLoss"]
                - ddpSummary["finalValidationLoss"],
                4,
            ),
        ),
        (
            "Final perplexity",
            f"{ddpSummary['finalValidationPerplexity']:.2f}",
            f"{zeroSummary['finalValidationPerplexity']:.2f}",
            deltaCell(
                zeroSummary["finalValidationPerplexity"]
                - ddpSummary["finalValidationPerplexity"],
                2,
            ),
        ),
        (
            "Steady step time",
            f"{ddpStep:.2f} ms",
            f"{zeroStep:.2f} ms",
            deltaCell(zeroStep - ddpStep, 2, " ms"),
        ),
        (
            "Steady throughput",
            f"{ddpSummary['steadyTokensPerSecond']:,.0f} tok/s",
            f"{zeroSummary['steadyTokensPerSecond']:,.0f} tok/s",
            deltaCell(
                zeroSummary["steadyTokensPerSecond"]
                - ddpSummary["steadyTokensPerSecond"],
                0,
                " tok/s",
                betterWhenNegative=False,
            ),
        ),
        (
            "End-to-end throughput",
            f"{ddpSummary['tokensPerSecond']:,.0f} tok/s",
            f"{zeroSummary['tokensPerSecond']:,.0f} tok/s",
            deltaCell(
                zeroSummary["tokensPerSecond"] - ddpSummary["tokensPerSecond"],
                0,
                " tok/s",
                betterWhenNegative=False,
            ),
        ),
        (
            "Full epoch time",
            f"{ddpMinutes:.2f} min",
            f"{zeroMinutes:.2f} min",
            deltaCell(zeroMinutes - ddpMinutes, 2, " min"),
        ),
        (
            "Peak allocated",
            f"{ddpAlloc:.3f} GB",
            f"{zeroAlloc:.3f} GB",
            deltaCell(zeroAlloc - ddpAlloc, 3, " GB"),
        ),
        (
            "Peak reserved",
            f"{ddpReserved:.3f} GB",
            f"{zeroReserved:.3f} GB",
            deltaCell(zeroReserved - ddpReserved, 3, " GB"),
        ),
    ]

    body = "".join(
        f"<tr><td class='left'>{label}</td><td>{ddp}</td>"
        f"<td>{zero}</td>{delta}</tr>"
        for label, ddp, zero, delta in rows
    )
    return (
        "<table class='sweep-table'><thead><tr>"
        "<th class='left'>Metric</th><th>DDP</th><th>ZeRO-1</th>"
        "<th>Δ (ZeRO-1 − DDP)</th>"
        "</tr></thead><tbody>"
        + body
        + "</tbody></table>"
    )


def buildParityTable(parity, benchmark):
    ddpHistory = benchmark["runs"]["ddp"]["lossHistory"]
    zeroHistory = benchmark["runs"]["zero1"]["lossHistory"]
    ddpNorms = [point["gradNorm"] for point in ddpHistory]
    zeroNorms = [point["gradNorm"] for point in zeroHistory]
    normDifference = max(
        abs(left - right) for left, right in zip(ddpNorms, zeroNorms)
    )
    normScale = max(abs(value) for value in ddpNorms)
    normRelative = normDifference / normScale
    benchmarkLoss = benchmark["comparison"]["loss"]["maxAbsoluteDifference"]

    rows = [
        (
            "2× B200 NCCL",
            f"{parity['steps']}",
            f"{parity['maxLossDifference']:.2e}",
            f"{parity['gradientNormRelativeDifference']:.2e} rel",
            f"{parity['parameterRelativeL2Difference']:.2e} rel L2",
            "PASS",
        ),
        (
            "8× B200 benchmark",
            f"{len(ddpHistory)}",
            f"{benchmarkLoss:.2e}",
            f"{normRelative:.2e} rel",
            "—",
            "PASS",
        ),
        (
            "8× B200 full epoch",
            "14,108",
            "final 1.0e-3 · best 1.7e-3",
            "—",
            "—",
            "endpoint match",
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


def buildFindings(ddpSummary, zeroSummary, ddpVal, zeroVal):
    allocSaving = gb(
        ddpSummary["peakAllocatedBytes"] - zeroSummary["peakAllocatedBytes"]
    )
    reservedSaving = gb(
        ddpSummary["peakReservedBytes"] - zeroSummary["peakReservedBytes"]
    )
    steadyGain = (
        zeroSummary["steadyTokensPerSecond"]
        / ddpSummary["steadyTokensPerSecond"]
        - 1.0
    )
    ddpAdamMb = PARAMETER_COUNT * 8 / 1e6
    shardMb = ddpAdamMb / WORLD_SIZE
    common = sorted(set(ddpVal) & set(zeroVal))
    maxValDifference = max(abs(ddpVal[step] - zeroVal[step]) for step in common)

    return "".join(
        f"<li>{finding}</li>"
        for finding in [
            f"ZeRO-1 moves {ddpAdamMb:,.0f} MB of Adam moments down to {shardMb:,.0f} MB per GPU. "
            f"Measured peak allocated memory falls by {allocSaving:.2f} GB/GPU "
            f"({allocSaving / gb(ddpSummary['peakAllocatedBytes']):.1%}), and peak reserved "
            f"falls by {reservedSaving:.2f} GB.",
            "Communication volume is unchanged: reduce-scatter plus all-gather moves "
            f"{PARAMETER_COUNT * 8 * (WORLD_SIZE - 1) / WORLD_SIZE / 1e6:,.0f} MB per rank per "
            "step, the same as DDP's all-reduce. The win is memory and per-GPU optimizer work.",
            f"Steady-state throughput is {zeroSummary['steadyTokensPerSecond']:,.0f} tok/s vs "
            f"{ddpSummary['steadyTokensPerSecond']:,.0f} tok/s for DDP ({steadyGain:+.1%}), and the "
            f"epoch finishes in {zeroSummary['elapsedSeconds']/60:.1f} min instead of "
            f"{ddpSummary['elapsedSeconds']/60:.1f} min.",
            "Short-horizon numerics are effectively identical: the 20-step benchmark's loss "
            "trajectories differ by at most 2.4e-7, and the 2×B200 NCCL parity check reports "
            "4.8e-7 loss, 1.0e-7 relative gradient-norm, and 5.2e-6 relative parameter L2 differences.",
            f"The full epoch ends at {zeroSummary['finalValidationLoss']:.4f} validation loss "
            f"(best {zeroSummary['bestValidationLoss']:.4f}) vs "
            f"{ddpSummary['finalValidationLoss']:.4f} (best {ddpSummary['bestValidationLoss']:.4f}) "
            f"for DDP. Individual mid-run checkpoints differ by up to {maxValDifference:.3f} because "
            "training amplifies tiny reduction-order differences; the endpoints reconverge.",
            "Checkpointing is collective on save and local on load: rank 0 writes one consolidated "
            "1.39 GB file, and each rank slices its moments back out on resume. The state is "
            "world-size agnostic, and resuming across DDP/ZeRO-1 transfers weights only.",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dataDir = args.data_dir
    ddpSummary = loadJson(DDP_DIR / "full" / "run_summary.json")
    zeroSummary = loadJson(dataDir / "full" / "run_summary.json")
    benchmark = loadJson(dataDir / "zero1_benchmark.json")
    parity = loadJson(dataDir / "zero1_parity.json")
    if not all([ddpSummary, zeroSummary, benchmark, parity]):
        raise FileNotFoundError(
            "Missing result JSON: expected profiler_logs/ddp/full/run_summary.json, "
            "profiler_logs/zero1/full/run_summary.json, zero1_benchmark.json, "
            "and zero1_parity.json"
        )

    _, ddpVal = parseFullLog(
        DDP_DIR / "full" / "run.log", ddpSummary["globalStep"]
    )
    _, zeroVal = parseFullLog(
        dataDir / "full" / "run.log", zeroSummary["globalStep"]
    )

    figures = [
        ("MEMORY_BREAKDOWN_CHART", buildMemoryBreakdownChart()),
        ("MEMORY_CHART", buildMemoryChart(ddpSummary, zeroSummary)),
        ("THROUGHPUT_CHART", buildThroughputChart(ddpSummary, zeroSummary)),
        ("PARITY_CHART", buildParityChart(benchmark)),
        ("VAL_CHART", buildValidationChart(ddpVal, zeroVal)),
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
    allocSaving = gb(
        ddpSummary["peakAllocatedBytes"] - zeroSummary["peakAllocatedBytes"]
    )
    commMb = PARAMETER_COUNT * 8 * (WORLD_SIZE - 1) / WORLD_SIZE / 1e6

    replacements = {
        "{{GENERATED}}": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "{{STAT_CARDS}}": buildStatCards(ddpSummary, zeroSummary),
        "{{COMPARISON_TABLE}}": buildComparisonTable(ddpSummary, zeroSummary),
        "{{PARITY_TABLE}}": buildParityTable(parity, benchmark),
        "{{FINDINGS}}": buildFindings(ddpSummary, zeroSummary, ddpVal, zeroVal),
        "{{MEMORY_BREAKDOWN_CHART}}": rendered["MEMORY_BREAKDOWN_CHART"],
        "{{MEMORY_CHART}}": rendered["MEMORY_CHART"],
        "{{THROUGHPUT_CHART}}": rendered["THROUGHPUT_CHART"],
        "{{PARITY_CHART}}": rendered["PARITY_CHART"],
        "{{VAL_CHART}}": rendered["VAL_CHART"],
        "{{PARAM_MB}}": f"{parameterMb:,.0f}",
        "{{ADAM_DDP_MB}}": f"{ddpAdamMb:,.0f}",
        "{{ADAM_SHARD_MB}}": f"{shardMb:,.0f}",
        "{{ALLOC_SAVING}}": f"{allocSaving:.2f}",
        "{{COMM_MB}}": f"{commMb:,.0f}",
        "{{SHARD_MILLIONS}}": f"{zeroSummary['optimizerShardNumel']/1e6:.2f}",
        "{{DDP_BEST}}": f"{ddpSummary['bestValidationLoss']:.4f}",
        "{{Z1_BEST}}": f"{zeroSummary['bestValidationLoss']:.4f}",
        "{{DDP_FINAL}}": f"{ddpSummary['finalValidationLoss']:.4f}",
        "{{Z1_FINAL}}": f"{zeroSummary['finalValidationLoss']:.4f}",
    }

    html = TEMPLATE_PATH.read_text()
    for key, value in replacements.items():
        html = html.replace(key, value)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
