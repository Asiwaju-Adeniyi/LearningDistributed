#!/usr/bin/env python3
"""Generate a standalone explainer for the GPT-1 DDP training run and sweeps."""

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
DEFAULT_DATA_DIR = PROJECT_DIR / "profiler_logs" / "ddp"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "explainer.html"
TEMPLATE_PATH = SCRIPT_DIR / "explainer_template.html"

FULL_PARAMETER_COUNT = 116_169_216
TRAIN_TOKENS = 462_321_023
CONTEXT_LEN = 512
NUM_SAMPLES = (TRAIN_TOKENS - 1) // CONTEXT_LEN

COLORS = {
    "one": "#3b6fe0",
    "eight": "#e4572e",
    "accum": "#2a9d8f",
    "ideal": "#9aa0a6",
    "val": "#111827",
    "lr": "#8b5cf6",
    "forward": "#84a9ff",
    "loss": "#c7d7ff",
    "backward": "#3b6fe0",
    "optimizer": "#1e3a8a",
    "overhead": "#f2b134",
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


def loadJson(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def gb(value):
    return None if value is None else value / 1e9


def number(value, digits=0):
    if value is None:
        return "—"
    if digits == 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def percent(value):
    return "—" if value is None else f"{value:.1f}%"


def normalizeSweep(data):
    if not data:
        return {"micro": {}, "accum": {}, "allreduce": None, "prefix": None}
    if "micro" in data:
        return data
    return {"micro": data, "accum": {}, "allreduce": None, "prefix": None}


def validSummary(summary):
    return isinstance(summary, dict) and "error" not in summary


def runMetrics(summary):
    if not validSummary(summary):
        return None
    worldSize = summary.get("worldSize")
    microBatchSize = summary.get("microBatchSize")
    gradAccumSteps = summary.get("gradAccumSteps")
    if worldSize is None or microBatchSize is None or gradAccumSteps is None:
        return None
    stepMs = summary.get("steadyMeanStepMs")
    tokS = summary.get("steadyTokensPerSecond")
    memoryGb = gb(summary.get("peakAllocatedBytes"))
    tokensPerStep = summary.get("tokensPerStep")
    if tokensPerStep is None:
        tokensPerStep = worldSize * microBatchSize * gradAccumSteps * CONTEXT_LEN
    if not stepMs or not tokS:
        return None
    return {
        "worldSize": worldSize,
        "microBatchSize": microBatchSize,
        "gradAccumSteps": gradAccumSteps,
        "globalBatch": worldSize * microBatchSize * gradAccumSteps,
        "tokensPerStep": tokensPerStep,
        "stepMs": stepMs,
        "tokS": tokS,
        "perGpuTokS": tokS / worldSize,
        "memoryGb": memoryGb,
        "stepsCompleted": summary.get("stepsCompleted"),
        "steadySteps": summary.get("steadySteps"),
        "bestVal": summary.get("bestValidationLoss"),
        "finalVal": summary.get("finalValidationLoss"),
    }


def collectPoints(sweep, section):
    points = {}
    for name, summary in (sweep.get(section) or {}).items():
        metrics = runMetrics(summary)
        if metrics is not None:
            points[name] = metrics
    return points


def microByBatch(points):
    result = {}
    for metrics in points.values():
        if metrics["gradAccumSteps"] == 1:
            result[metrics["microBatchSize"]] = metrics
    return result


def emptyFigure(message):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": "#6b7280"},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=220, margin={"l": 20, "r": 20, "t": 20, "b": 20})
    return fig


def styleFigure(fig, height=380, title=None):
    fig.update_layout(
        height=height,
        margin={"l": 60, "r": 30, "t": 50 if title else 20, "b": 55},
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={"family": "system-ui, -apple-system, sans-serif", "size": 13},
        title={"text": title, "x": 0.01, "xanchor": "left"} if title else None,
        hoverlabel={"font": {"family": "system-ui, -apple-system, sans-serif"}},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eef0f3", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eef0f3", zeroline=False)
    return fig


def buildHardwareFigure(cpuTokS, oneTokS, eightTokS):
    labels = ["CPU (B=1)", "1× B200 (B=8)", "8× B200 (B=8)"]
    values = [cpuTokS, oneTokS, eightTokS]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=["#9aa0a6", COLORS["one"], COLORS["eight"]],
            text=[f"{value:,.0f} tok/s" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,.0f} tokens/s<extra></extra>",
        )
    )
    fig.update_xaxes(
        type="log",
        title="tokens per second (log scale)",
        tickvals=[100, 1000, 10000, 100000, 1000000],
        ticktext=["100", "1k", "10k", "100k", "1M"],
        minor={"ticks": ""},
        range=[1.5, 6.2],
    )
    fig.update_layout(showlegend=False)
    return styleFigure(fig, height=250)


def buildPhaseFigure(profileSummary, fullSummary, oneB8Metrics):
    regions = (profileSummary or {}).get("regionsMs") or {}
    forward = regions.get("forward")
    loss = regions.get("loss")
    backward = regions.get("backward")
    optimizer = regions.get("optimizer_step")
    if None in (forward, loss, backward, optimizer):
        return emptyFigure("Phase timings unavailable.")

    oneStepMs = (oneB8Metrics or {}).get("stepMs")
    fullStepMs = fullSummary.get("steadyMeanStepMs") if fullSummary else None
    phaseTotal = forward + loss + backward + optimizer
    oneOverhead = max(0.0, (oneStepMs or phaseTotal) - phaseTotal)
    fullOverhead = oneOverhead
    if fullStepMs:
        fullOverhead = max(0.0, fullStepMs - (oneStepMs or phaseTotal)) + oneOverhead

    fig = go.Figure()
    overheadText = [f"{oneOverhead:.1f} ms", f"{fullOverhead:.1f} ms"]
    for label, values, color, texts in [
        ("Forward", [forward, forward], COLORS["forward"], [f"{forward:.1f} ms"] * 2),
        ("Loss", [loss, loss], COLORS["loss"], [f"{loss:.1f} ms"] * 2),
        ("Backward", [backward, backward], COLORS["backward"], [f"{backward:.1f} ms"] * 2),
        ("Optimizer", [optimizer, optimizer], COLORS["optimizer"], [f"{optimizer:.1f} ms"] * 2),
        (
            "Measurement + DDP overhead",
            [oneOverhead, fullOverhead],
            COLORS["overhead"],
            overheadText,
        ),
    ]:
        fig.add_trace(
            go.Bar(
                y=["1× B200", "8× B200"],
                x=values,
                name=label,
                orientation="h",
                marker_color=color,
                text=[text if value else "" for value, text in zip(values, texts)],
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y}<br>%{x:.2f} ms<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack", showlegend=True)
    fig.update_xaxes(title="milliseconds per optimizer step")
    fig.update_layout(
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0}
    )
    return styleFigure(fig, height=300)


def buildAllreduceFigure(allreduce):
    results = (allreduce or {}).get("results") or []
    if not results:
        return emptyFigure("All-reduce benchmark not available.")

    mib = [row["mib"] for row in results]
    latency = [row["meanMs"] for row in results]
    busGbps = [row["busGBps"] for row in results]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=mib,
            y=latency,
            mode="lines+markers",
            name="latency",
            line={"color": COLORS["eight"], "width": 3},
            marker={"size": 9},
            hovertemplate="%{x:.1f} MiB<br>%{y:.3f} ms<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=mib,
            y=busGbps,
            mode="lines+markers",
            name="bus bandwidth",
            line={"color": COLORS["one"], "width": 2, "dash": "dot"},
            marker={"size": 7, "symbol": "square"},
            hovertemplate="%{x:.1f} MiB<br>%{y:.1f} GB/s<extra></extra>",
        ),
        secondary_y=True,
    )

    fullRow = next(
        (row for row in results if row["bytes"] == (allreduce or {}).get("gradientBytes")),
        results[-1],
    )
    fig.add_annotation(
        x=fullRow["mib"],
        y=fullRow["meanMs"],
        text=f"full gradient<br>{fullRow['meanMs']:.2f} ms · {fullRow['busGBps']:.0f} GB/s",
        showarrow=True,
        arrowhead=2,
        ax=40,
        ay=-50,
        font={"size": 12},
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#d1d5db",
    )
    tickMib = [row["mib"] for row in results]
    tickLabels = [f"{row['mib']:.0f}" for row in results]
    fig.update_xaxes(
        type="log",
        title="message size (MiB, log scale)",
        tickvals=tickMib,
        ticktext=tickLabels,
        minor={"ticks": ""},
    )
    fig.update_yaxes(
        type="log",
        title="latency per all-reduce (ms)",
        secondary_y=False,
        tickvals=[0.05, 0.1, 0.2, 0.5, 1, 2],
        ticktext=["0.05", "0.1", "0.2", "0.5", "1", "2"],
        minor={"ticks": ""},
    )
    fig.update_yaxes(
        title="effective ring bus bandwidth (GB/s)",
        secondary_y=True,
        range=[0, 750],
        tickvals=[0, 200, 400, 600],
    )
    fig.update_layout(legend={"orientation": "h", "y": 1.08, "x": 0})
    return styleFigure(fig, height=390)


def buildScalingFigure(onePoints, eightPoints, scale2, scale4):
    oneByB = microByBatch(onePoints)
    eightByB = microByBatch(eightPoints)
    common = sorted(set(oneByB) & set(eightByB))
    if not common:
        return emptyFigure("Micro-batch sweep not available.")

    oneTok = [oneByB[b]["tokS"] for b in common]
    eightTok = [eightByB[b]["tokS"] for b in common]
    efficiency = [100.0 * eightByB[b]["tokS"] / (8.0 * oneByB[b]["tokS"]) for b in common]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Throughput vs per-GPU micro-batch", "8-GPU scaling efficiency"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(
            x=common,
            y=oneTok,
            mode="lines+markers",
            name="1× B200",
            line={"color": COLORS["one"], "width": 3},
            marker={"size": 9},
            text=[f"{value/1000:,.1f}k" for value in oneTok],
            textposition="bottom center",
            hovertemplate="B=%{x}<br>%{y:,.0f} tok/s<extra>1 GPU</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=common,
            y=eightTok,
            mode="lines+markers",
            name="8× B200",
            line={"color": COLORS["eight"], "width": 3},
            marker={"size": 9},
            text=[f"{value/1000:,.0f}k" for value in eightTok],
            textposition="top center",
            hovertemplate="B=%{x}<br>%{y:,.0f} tok/s<extra>8 GPUs</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=common,
            y=[8.0 * value for value in oneTok],
            mode="lines",
            name="ideal 8×",
            line={"color": COLORS["ideal"], "width": 2, "dash": "dash"},
            hovertemplate="B=%{x}<br>%{y:,.0f} tok/s ideal<extra></extra>",
        ),
        row=1,
        col=1,
    )

    for label, metrics, color, symbol in [
        ("2× B200", scale2, "#6b8e23", "diamond"),
        ("4× B200", scale4, "#b8860b", "triangle-up"),
    ]:
        if metrics and metrics["microBatchSize"] in common:
            fig.add_trace(
                go.Scatter(
                    x=[metrics["microBatchSize"]],
                    y=[metrics["tokS"]],
                    mode="markers+text",
                    name=label,
                    marker={"size": 12, "color": color, "symbol": symbol},
                    text=[f"{metrics['tokS']/1000:,.0f}k"],
                    textposition="middle right",
                    hovertemplate="%{y:,.0f} tok/s<extra>" + label + "</extra>",
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=common,
            y=efficiency,
            mode="lines+markers",
            name="efficiency",
            line={"color": COLORS["accum"], "width": 3},
            marker={"size": 9},
            text=[f"{value:.1f}%" for value in efficiency],
            textposition="top center",
            hovertemplate="B=%{x}<br>%{y:.1f}% of linear<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_hline(
        y=100,
        line={"color": COLORS["ideal"], "dash": "dash", "width": 1.5},
        row=1,
        col=2,
    )
    for column in (1, 2):
        fig.update_xaxes(
            type="log",
            title="per-GPU micro-batch B (log scale)",
            tickvals=common,
            ticktext=[str(value) for value in common],
            minor={"ticks": ""},
            row=1,
            col=column,
        )
    fig.update_yaxes(title="tokens/s", row=1, col=1)
    fig.update_yaxes(title="% of linear", range=[0, 110], row=1, col=2)
    fig.update_layout(legend={"orientation": "h", "y": 1.13, "x": 0})
    return styleFigure(fig, height=430)


def buildMemoryFigure(onePoints, eightPoints):
    oneByB = microByBatch(onePoints)
    eightByB = microByBatch(eightPoints)
    if not oneByB:
        return emptyFigure("Memory sweep not available.")

    fig = go.Figure()
    for label, points, color in [
        ("1× B200", oneByB, COLORS["one"]),
        ("8× B200", eightByB, COLORS["eight"]),
    ]:
        batches = sorted(points)
        values = [points[b]["memoryGb"] for b in batches]
        fig.add_trace(
            go.Scatter(
                x=batches,
                y=values,
                mode="lines+markers",
                name=label,
                line={"color": color, "width": 3},
                marker={"size": 9},
                text=[f"{value:.1f}" for value in values],
                textposition="top center",
                hovertemplate="B=%{x}<br>%{y:.2f} GB/GPU<extra>" + label + "</extra>",
            )
        )
    batches = sorted(set(oneByB) | set(eightByB))
    fig.update_xaxes(
        type="log",
        title="per-GPU micro-batch B (log scale)",
        tickvals=batches,
        ticktext=[str(value) for value in batches],
        minor={"ticks": ""},
    )
    fig.update_yaxes(title="peak allocated memory (GB per GPU)")
    fig.update_layout(legend={"orientation": "h", "y": 1.1, "x": 0})
    return styleFigure(fig, height=360)


def buildEpochTimeFigure(onePoints, eightPoints):
    oneByB = microByBatch(onePoints)
    eightByB = microByBatch(eightPoints)
    common = sorted(set(oneByB) & set(eightByB))
    if not common:
        return emptyFigure("Epoch-time projection not available.")

    oneMinutes = [TRAIN_TOKENS / oneByB[b]["tokS"] / 60.0 for b in common]
    eightMinutes = [TRAIN_TOKENS / eightByB[b]["tokS"] / 60.0 for b in common]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[str(b) for b in common],
            y=oneMinutes,
            name="1× B200",
            marker_color=COLORS["one"],
            text=[f"{value/60:.2f} h" for value in oneMinutes],
            textposition="outside",
            hovertemplate="B=%{x}<br>%{y:.1f} min<extra>1 GPU</extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[str(b) for b in common],
            y=eightMinutes,
            name="8× B200",
            marker_color=COLORS["eight"],
            text=[f"{value:.1f} min" for value in eightMinutes],
            textposition="outside",
            hovertemplate="B=%{x}<br>%{y:.1f} min<extra>8 GPUs</extra>",
        )
    )
    fig.update_xaxes(title="per-GPU micro-batch B")
    fig.update_yaxes(title="minutes for one 462M-token epoch")
    fig.update_layout(barmode="group", legend={"orientation": "h", "y": 1.1, "x": 0})
    return styleFigure(fig, height=390)


def buildAccumFigure(accumPoints, microEightB8):
    rows = []
    for metrics in accumPoints.values():
        rows.append(metrics)
    if microEightB8:
        rows.append(microEightB8)
    if not rows:
        return emptyFigure("Accumulation sweep not available.")
    rows.sort(key=lambda item: item["microBatchSize"])

    labels = [f"B={row['microBatchSize']}, A={row['gradAccumSteps']}" for row in rows]
    stepMs = [row["stepMs"] for row in rows]
    memory = [row["memoryGb"] for row in rows]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=labels,
            y=stepMs,
            name="step time",
            marker_color=COLORS["accum"],
            text=[f"{value:.0f} ms" for value in stepMs],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.1f} ms/step<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=memory,
            mode="lines+markers",
            name="peak memory",
            line={"color": COLORS["eight"], "width": 2},
            marker={"size": 9},
            text=[f"{value:.1f} GB" for value in memory],
            textposition="top center",
            hovertemplate="%{x}<br>%{y:.2f} GB/GPU<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_yaxes(
        title="optimizer step time (ms)",
        secondary_y=False,
        rangemode="tozero",
    )
    fig.update_yaxes(
        title="peak memory (GB/GPU)",
        secondary_y=True,
        range=[0, 14],
        tickvals=[0, 2, 4, 6, 8, 10, 12, 14],
    )
    fig.update_layout(
        legend={"orientation": "h", "y": 1.08, "x": 0},
        xaxis={"title": "fixed global batch 64 on 8 GPUs"},
    )
    return styleFigure(fig, height=410)


def buildLossFigure(prefixTrain, prefixVal, fullTrain, fullVal, finalStep):
    if not prefixTrain and not fullTrain and not fullVal:
        return emptyFigure("Loss history not available.")

    train = {}
    for point in prefixTrain:
        train[point["step"]] = point
    for point in fullTrain:
        train[point["step"]] = point

    values = {}
    for point in prefixVal:
        values[point["step"]] = point
    for point in fullVal:
        values[point["step"]] = point

    lr = {}
    for point in prefixTrain + fullTrain:
        if "lr" in point:
            lr[point["step"]] = point["lr"]
    for point in prefixVal + fullVal:
        if "lr" in point:
            lr.setdefault(point["step"], point["lr"])

    steps = sorted(train)
    lossValues = [train[step]["loss"] for step in steps]
    valSteps = sorted(values)
    valValues = [values[step]["valLoss"] for step in valSteps]
    lrSteps = sorted(lr)
    lrValues = [lr[step] for step in lrSteps]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=lossValues,
            mode="lines",
            name="training loss",
            line={"color": COLORS["one"], "width": 1.5},
            hovertemplate="step %{x}<br>loss %{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=valSteps,
            y=valValues,
            mode="lines+markers",
            name="validation loss",
            line={"color": COLORS["val"], "width": 2.5},
            marker={"size": 9, "symbol": "diamond"},
            hovertemplate="step %{x}<br>val loss %{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=lrSteps,
            y=lrValues,
            mode="lines",
            name="learning rate",
            line={"color": COLORS["lr"], "width": 2, "dash": "dot"},
            hovertemplate="step %{x}<br>lr %{y:.2e}<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.add_vrect(
        x0=0,
        x1=2000,
        fillcolor="#f59e0b",
        opacity=0.08,
        line_width=0,
        annotation_text="warmup",
        annotation_position="top left",
        annotation_font={"size": 11, "color": "#92400e"},
    )
    fig.add_vline(x=2000, line={"color": "#f59e0b", "width": 1, "dash": "dash"})
    if valSteps:
        bestStep = min(valSteps, key=lambda step: values[step]["valLoss"])
        bestLoss = values[bestStep]["valLoss"]
        fig.add_vline(x=bestStep, line={"color": COLORS["accum"], "width": 1, "dash": "dot"})
        fig.add_annotation(
            x=bestStep,
            y=bestLoss,
            text=f"best val {bestLoss:.4f} @ {bestStep:,}",
            showarrow=True,
            arrowhead=2,
            ax=90,
            ay=-80,
            font={"size": 12},
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#d1d5db",
        )

    fig.update_xaxes(title="optimizer step", range=[0, finalStep or 14108])
    fig.update_yaxes(title="loss", secondary_y=False)
    fig.update_yaxes(
        title="learning rate",
        secondary_y=True,
        showgrid=False,
        tickformat=".1e",
    )
    fig.update_layout(
        legend={"orientation": "h", "y": 1.1, "x": 0},
        hovermode="x unified",
    )
    return styleFigure(fig, height=470)


def buildSweepTable(onePoints, eightPoints, accumPoints, scale2, scale4):
    oneByB = microByBatch(onePoints)
    eightByB = microByBatch(eightPoints)

    rows = []
    for name in sorted(onePoints, key=lambda item: onePoints[item]["microBatchSize"]):
        rows.append((name, onePoints[name], oneByB))
    for name in sorted(eightPoints, key=lambda item: eightPoints[item]["microBatchSize"]):
        rows.append((name, eightPoints[name], oneByB))
    for name in sorted(accumPoints, key=lambda item: accumPoints[item]["microBatchSize"]):
        rows.append((name, accumPoints[name], oneByB))
    for name, metrics in [("2× scaling", scale2), ("4× scaling", scale4)]:
        if metrics:
            rows.append((name, metrics, oneByB))

    body = []
    for name, metrics, oneBaseline in rows:
        baseline = oneBaseline.get(metrics["microBatchSize"])
        scaling = None
        if baseline and metrics["worldSize"] > 1 and metrics["gradAccumSteps"] == 1:
            scaling = metrics["tokS"] / baseline["tokS"]
        scalingText = "—" if scaling is None else f"{scaling:.2f}×"
        memoryText = "—" if metrics["memoryGb"] is None else f"{metrics['memoryGb']:.2f}"
        body.append(
            "<tr>"
            f"<td class='left'>{name}</td>"
            f"<td>{metrics['worldSize']}</td>"
            f"<td>{metrics['microBatchSize']}</td>"
            f"<td>{metrics['gradAccumSteps']}</td>"
            f"<td>{metrics['globalBatch']}</td>"
            f"<td>{metrics['tokensPerStep']:,}</td>"
            f"<td>{number(metrics['stepsCompleted'])}</td>"
            f"<td>{metrics['stepMs']:.1f}</td>"
            f"<td>{metrics['tokS']:,.0f}</td>"
            f"<td>{metrics['perGpuTokS']:,.0f}</td>"
            f"<td>{scalingText}</td>"
            f"<td>{memoryText}</td>"
            "</tr>"
        )
    if not body:
        body.append("<tr><td colspan='12'>No sweep data yet.</td></tr>")

    return (
        "<table class='sweep-table'><thead><tr>"
        "<th class='left'>Run</th><th>GPUs</th><th>B</th><th>A</th>"
        "<th>Global batch</th><th>Tokens/step</th><th>Steps</th>"
        "<th>Step ms</th><th>Tokens/s</th><th>Per-GPU tok/s</th>"
        "<th>Scaling</th><th>Peak GB/GPU</th>"
        "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def parseLossJsonl(path: Path):
    train = []
    values = []
    if not path.exists():
        return train, values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "valLoss" in record:
            values.append(record)
        elif "loss" in record:
            train.append(record)
    return train, values


def parseFullLog(path: Path, finalStep):
    train = []
    values = []
    if not path.exists():
        return train, values
    for rawLine in path.read_text().splitlines():
        line = ANSI_RE.sub("", rawLine)
        match = TRAIN_RE.search(line)
        if match:
            train.append(
                {
                    "step": int(match.group(1)),
                    "loss": float(match.group(2)),
                    "lr": float(match.group(3)),
                    "gradNorm": float(match.group(4)),
                }
            )
            continue
        match = VAL_RE.search(line)
        if match:
            values.append(
                {
                    "step": int(match.group(1)),
                    "valLoss": float(match.group(2)),
                    "valPerplexity": float(match.group(3)),
                }
            )
            continue
        match = EPOCH_VAL_RE.search(line)
        if match:
            values.append(
                {
                    "step": finalStep,
                    "valLoss": float(match.group(2)),
                    "valPerplexity": float(match.group(3)),
                }
            )
    return train, values


def buildStatCards(fullSummary, oneB8, eightB8, bestVal):
    cards = []
    if fullSummary:
        cards.append(("Model", "116.2M", "GPT-1 parameters, FP32"))
        cards.append(("Tokens", f"{fullSummary.get('tokensCompleted', 0)/1e6:.1f}M", "one TinyStories epoch"))
        cards.append(("Optimizer steps", f"{fullSummary.get('globalStep', 0):,}", "32,768 tokens per step"))
        cards.append(("Training loop", f"{fullSummary.get('elapsedSeconds', 0)/60:.1f} min", "8× B200, no activation checkpointing"))
        cards.append(("Steady throughput", f"{fullSummary.get('steadyTokensPerSecond', 0):,.0f}", "tokens/s at B=8 per GPU"))
        if oneB8 and eightB8:
            cards.append(("Node speedup", f"{eightB8['tokS']/oneB8['tokS']:.2f}×", "vs one B200 at the same B"))
        cards.append(("Peak memory", f"{gb(fullSummary.get('peakAllocatedBytes')):.2f} GB", "allocated per GPU"))
        if bestVal is not None:
            cards.append(("Best val loss", f"{bestVal:.3f}", f"final {fullSummary.get('finalValidationLoss', 0):.3f}"))
    return "".join(
        f"<div class='stat'><div class='stat-label'>{label}</div>"
        f"<div class='stat-value'>{value}</div><div class='stat-note'>{note}</div></div>"
        for label, value, note in cards
    )


def buildFindings(onePoints, eightPoints, accumPoints, fullSummary, allreduce=None):
    findings = []
    oneByB = microByBatch(onePoints)
    eightByB = microByBatch(eightPoints)

    if oneByB:
        smallest = min(oneByB)
        largest = max(oneByB)
        findings.append(
            f"On one B200, throughput rises from {oneByB[smallest]['tokS']:,.0f} tok/s at B={smallest} "
            f"to {oneByB[largest]['tokS']:,.0f} tok/s at B={largest}, while peak memory grows from "
            f"{oneByB[smallest]['memoryGb']:.1f} GB to {oneByB[largest]['memoryGb']:.1f} GB."
        )
        if 16 in oneByB and largest > 16:
            gain = oneByB[largest]["tokS"] / oneByB[16]["tokS"] - 1.0
            findings.append(
                f"Beyond B=16 the single-GPU curve flattens: B={largest} buys only {gain:.1%} more "
                f"throughput for {oneByB[largest]['memoryGb']/oneByB[16]['memoryGb']:.1f}× the memory."
            )

    if 8 in oneByB and 8 in eightByB:
        speedup = eightByB[8]["tokS"] / oneByB[8]["tokS"]
        findings.append(
            f"At B=8, eight B200s sustain {eightByB[8]['tokS']:,.0f} tok/s, or {speedup:.2f}× one GPU "
            f"({speedup/8:.1%} of linear scaling)."
        )

    if accumPoints:
        fastest = max(accumPoints.values(), key=lambda row: row["tokS"])
        slowest = min(accumPoints.values(), key=lambda row: row["tokS"])
        findings.append(
            f"At a fixed global batch of 64, B={fastest['microBatchSize']}/A={fastest['gradAccumSteps']} "
            f"is fastest at {fastest['tokS']:,.0f} tok/s; B={slowest['microBatchSize']}/A={slowest['gradAccumSteps']} "
            f"uses {slowest['memoryGb']:.1f} GB instead of {fastest['memoryGb']:.1f} GB but drops to "
            f"{slowest['tokS']:,.0f} tok/s."
        )

    oneFixed64 = next(
        (
            metrics
            for metrics in onePoints.values()
            if metrics["globalBatch"] == 64 and metrics["gradAccumSteps"] == 8
        ),
        None,
    )
    eightFixed64 = eightByB.get(8)
    if oneFixed64 and eightFixed64:
        findings.append(
            f"At the same global batch of 64, the node sustains {eightFixed64['tokS']/oneFixed64['tokS']:.2f}× "
            f"one GPU doing eight accumulation passes ({eightFixed64['tokS']:,.0f} vs "
            f"{oneFixed64['tokS']:,.0f} tok/s)."
        )

    if fullSummary:
        findings.append(
            f"The actual run used {fullSummary.get('globalStep', 0):,} steps at "
            f"{fullSummary.get('steadyMeanStepMs', 0):.1f} ms each. With validation, its loop took "
            f"{fullSummary.get('elapsedSeconds', 0)/60:.1f} minutes."
        )

    allreduceRows = (allreduce or {}).get("results") or []
    gradientBytes = (allreduce or {}).get("gradientBytes")
    fullRow = next(
        (row for row in allreduceRows if row.get("bytes") == gradientBytes),
        None,
    )
    if fullRow:
        findings.append(
            f"A standalone all-reduce of the full 465 MB gradient vector took "
            f"{fullRow['meanMs']:.2f} ms on eight B200s, an effective ring bus bandwidth of "
            f"{fullRow['busGBps']:.0f} GB/s. In training it overlaps with backward; the measured "
            f"6.9% step penalty also includes bucket bookkeeping, gradient copies, barriers, and jitter."
        )

    return "".join(f"<li>{finding}</li>" for finding in findings)


def buildPlaygroundData(onePoints, eightPoints, scale2, scale4):
    def pack(points):
        byB = microByBatch(points)
        return [
            {
                "B": batch,
                "stepMs": byB[batch]["stepMs"],
                "tokS": byB[batch]["tokS"],
                "memGb": byB[batch]["memoryGb"],
            }
            for batch in sorted(byB)
        ]

    data = {
        "numSamples": NUM_SAMPLES,
        "contextLen": CONTEXT_LEN,
        "trainTokens": TRAIN_TOKENS,
        "one": pack(onePoints),
        "eight": pack(eightPoints),
        "twoAtB8": scale2,
        "fourAtB8": scale4,
    }
    return json.dumps(data)


def renderFigures(figures):
    rendered = {}
    first = True
    for name, fig in figures:
        rendered[name] = (
            f"<div class='chart' id='{name}'>"
            f"{fig.to_html(full_html=False, include_plotlyjs=first, config={'displaylogo': False, 'responsive': True})}"
            "</div>"
        )
        first = False
    return rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dataDir = args.data_dir
    sweep1 = normalizeSweep(loadJson(dataDir / "sweep1_summary.json"))
    sweep8 = normalizeSweep(loadJson(dataDir / "sweep8_summary.json"))
    scale2Summary = loadJson(dataDir / "scale2.json")
    scale4Summary = loadJson(dataDir / "scale4.json")
    ref1Summary = loadJson(dataDir / "ref1" / "run_summary.json")
    fullSummary = loadJson(dataDir / "full" / "run_summary.json")
    profileSummary = loadJson(
        PROJECT_DIR / "profiler_logs" / "b200" / "seq512_b8" / "summary.json"
    )
    cpuSummary = loadJson(
        PROJECT_DIR / "profiler_logs" / "cpu" / "baseline" / "summary.json"
    )
    allreduce = sweep8.get("allreduce")
    if not allreduce or "error" in allreduce:
        allreduce = loadJson(dataDir / "allreduce.json")

    onePoints = collectPoints(sweep1, "micro")
    eightPoints = collectPoints(sweep8, "micro")
    accumPoints = collectPoints(sweep8, "accum")
    scale2 = runMetrics(scale2Summary)
    scale4 = runMetrics(scale4Summary)
    ref1 = runMetrics(ref1Summary)
    oneByB = microByBatch(onePoints)
    eightByB = microByBatch(eightPoints)
    oneB8 = oneByB.get(8)
    eightB8 = eightByB.get(8)

    prefixTrain, prefixVal = parseLossJsonl(
        dataDir / "prefix" / "loss_history.jsonl"
    )
    finalStep = int((fullSummary or {}).get("globalStep") or 14108)
    fullTrain, fullVal = parseFullLog(dataDir / "full" / "run.log", finalStep)

    bestVal = None
    allVals = prefixVal + fullVal
    if allVals:
        bestVal = min(point["valLoss"] for point in allVals)
    elif fullSummary:
        bestVal = fullSummary.get("bestValidationLoss")

    sweepSpeedup = None
    if oneB8 and eightB8:
        sweepSpeedup = eightB8["tokS"] / oneB8["tokS"]
    refSpeedup = None
    if fullSummary and ref1:
        refSpeedup = (
            fullSummary.get("steadyTokensPerSecond", 0.0) / ref1["tokS"]
        )
    ddpPenalty = None
    if fullSummary and ref1:
        ddpPenalty = (
            fullSummary.get("steadyMeanStepMs", 0.0) / ref1["stepMs"] - 1.0
        ) * 100.0

    figures = [
        ("hardware-chart", buildHardwareFigure(
            (cpuSummary or {}).get("tokensPerSecond") or 229.7,
            oneB8["tokS"] if oneB8 else 0,
            eightB8["tokS"] if eightB8 else 0,
        )),
        ("phase-chart", buildPhaseFigure(profileSummary, fullSummary, ref1 or oneB8)),
        ("allreduce-chart", buildAllreduceFigure(allreduce)),
        ("scaling-chart", buildScalingFigure(onePoints, eightPoints, scale2, scale4)),
        ("memory-chart", buildMemoryFigure(onePoints, eightPoints)),
        ("epoch-chart", buildEpochTimeFigure(onePoints, eightPoints)),
        ("accum-chart", buildAccumFigure(accumPoints, eightB8)),
        ("loss-chart", buildLossFigure(prefixTrain, prefixVal, fullTrain, fullVal, finalStep)),
    ]
    figureHtml = renderFigures(figures)

    template = TEMPLATE_PATH.read_text()
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    replacements = {
        "{{GENERATED}}": generated,
        "{{STAT_CARDS}}": buildStatCards(fullSummary, oneB8, eightB8, bestVal),
        "{{FINDINGS}}": buildFindings(
            onePoints, eightPoints, accumPoints, fullSummary, allreduce
        ),
        "{{SWEEP_TABLE}}": buildSweepTable(
            onePoints, eightPoints, accumPoints, scale2, scale4
        ),
        "{{HARDWARE_CHART}}": figureHtml["hardware-chart"],
        "{{PHASE_CHART}}": figureHtml["phase-chart"],
        "{{ALLREDUCE_CHART}}": figureHtml["allreduce-chart"],
        "{{SCALING_CHART}}": figureHtml["scaling-chart"],
        "{{MEMORY_CHART}}": figureHtml["memory-chart"],
        "{{EPOCH_CHART}}": figureHtml["epoch-chart"],
        "{{ACCUM_CHART}}": figureHtml["accum-chart"],
        "{{LOSS_CHART}}": figureHtml["loss-chart"],
        "{{PLAYGROUND_DATA}}": buildPlaygroundData(
            onePoints, eightPoints, scale2, scale4
        ),
        "{{PREFIX_COUNT}}": f"{len(prefixTrain):,}",
        "{{FULL_LOG_COUNT}}": f"{len(fullTrain):,}",
        "{{SWEEP_SPEEDUP}}": "—" if sweepSpeedup is None else f"{sweepSpeedup:.2f}",
        "{{SWEEP_EFFICIENCY}}": "—" if sweepSpeedup is None else f"{sweepSpeedup/8*100:.1f}",
        "{{REF_SPEEDUP}}": "—" if refSpeedup is None else f"{refSpeedup:.2f}",
        "{{REF_EFFICIENCY}}": "—" if refSpeedup is None else f"{refSpeedup/8*100:.1f}",
        "{{DDP_PENALTY}}": "—" if ddpPenalty is None else f"{ddpPenalty:.1f}",
        "{{FULL_STEP_MS}}": (
            "—" if not fullSummary else f"{fullSummary.get('steadyMeanStepMs', 0):.2f}"
        ),
        "{{REF_STEP_MS}}": "—" if not ref1 else f"{ref1['stepMs']:.2f}",
        "{{LOSS_NOTE}}": (
            "The first 1,000 steps were replayed with the full-run LR schedule to recover "
            "the early loss curve; the remainder comes from the original run log."
            if prefixTrain
            else "The original run's early log lines were rotated out of Modal's buffer, so the "
            "curve starts at the first retained point."
        ),
    }
    html = template
    for key, value in replacements.items():
        html = html.replace(key, value)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
