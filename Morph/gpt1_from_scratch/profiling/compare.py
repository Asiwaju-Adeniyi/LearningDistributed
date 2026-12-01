"""Build a standalone comparison dashboard from profiler summaries."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


SCRIPT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LOGS_DIR = SCRIPT_DIR / "profiler_logs" / "b200"

GROUP_DEFINITIONS = (
    (
        "Reciprocal sweep",
        "Constant 512 tokens per step: sequence length goes down while "
        "batch size goes up.",
        ("seq512_b1_steady", "seq256_b2", "seq128_b4", "seq64_b8"),
    ),
    (
        "Micro-batch sweep",
        "Sequence fixed at 512: batch size and tokens per step grow.",
        (
            "seq512_b1_steady",
            "seq512_b2",
            "seq512_b4",
            "seq512_b8",
            "seq512_b16",
        ),
    ),
    (
        "Sequence sweep",
        "Batch fixed at 1: sequence length grows.",
        (
            "seq128_b1",
            "seq256_b1",
            "seq512_b1_steady",
            "seq1024_b1",
            "seq2048_b1",
        ),
    ),
)

CHECKPOINT_PAIRS = (
    ("seq512_b1_steady", "seq512_b1_ckpt", "seq 512, batch 1"),
    ("seq512_b8", "seq512_b8_ckpt", "seq 512, batch 8"),
    ("seq2048_b1", "seq2048_b1_ckpt", "seq 2048, batch 1"),
)

SEQ_COLORS = {
    64: "#636EFA",
    128: "#00CC96",
    256: "#AB63FA",
    512: "#EF553B",
    1024: "#FFA15A",
    2048: "#19D3F3",
}

STYLE = """
body{font-family:system-ui,-apple-system,sans-serif;margin:2rem auto;
max-width:1500px;padding:0 1.5rem;color:#202124;line-height:1.45}
h1{margin-bottom:.2rem}h2{margin-top:2.4rem;margin-bottom:.4rem}
h3{margin-top:1.8rem;margin-bottom:.2rem}
p.note{color:#4b5563;max-width:72rem}
table{border-collapse:collapse;margin:.8rem 0 1.8rem;width:100%;
font-size:.92rem}
th,td{border:1px solid #dcdfe4;padding:.42rem .62rem;text-align:right;
font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
th{background:#f3f5f7;font-weight:600}
tbody tr:nth-child(even) td{background:#fafbfc}
td.best{color:#0a7a33;font-weight:700}
td.delta{color:#0a7a33}
ul.findings{max-width:76rem}ul.findings li{margin:.45rem 0}
code{background:#f3f5f7;padding:.1rem .3rem;border-radius:3px}
.caption{color:#5f6368;font-size:.9rem;margin-top:-.4rem}
"""


def load_summaries(logs_dir: Path) -> dict[str, dict]:
    summaries = {}
    for path in sorted(logs_dir.glob("*/summary.json")):
        summary = json.loads(path.read_text())
        variant = summary.get("variant") or path.parent.name
        summaries[variant] = summary
    return summaries


def seq_len(summary: dict) -> int:
    return int(summary.get("seqLen") or summary.get("contextLen") or 0)


def is_warm(summary: dict) -> bool:
    return bool(summary.get("profileWarmupSteps", 0))


def is_checkpointed(summary: dict) -> bool:
    return bool(summary.get("checkpointing", False))


def tokens_per_step(summary: dict) -> int:
    tokens = summary.get("tokensPerStep")
    if tokens:
        return int(tokens)
    return int(summary["batchSize"]) * seq_len(summary)


def gb(value) -> float | None:
    return None if value is None else value / 1e9


def dynamic_gb(summary: dict) -> float | None:
    return gb(summary.get("dynamicAtLossBytes"))


def mb_per_token(summary: dict) -> float | None:
    value = summary.get("dynamicAtLossBytesPerToken")
    return None if value is None else value / 1e6


def fmt(value, spec: str, suffix: str = "") -> str:
    if value is None:
        return "&mdash;"
    return format(value, spec) + suffix


def hover(summary: dict) -> str:
    peak = gb(summary.get("peakAllocatedBytes"))
    dynamic = dynamic_gb(summary)
    return (
        f"<b>{escape(summary['variant'])}</b><br>"
        f"seq {seq_len(summary)} &times; batch {summary['batchSize']} "
        f"= {tokens_per_step(summary):,} tokens<br>"
        f"step {summary['stepTimeMs']:.2f} ms | "
        f"{summary['tokensPerSecond']:,.0f} tok/s<br>"
        f"peak allocated {fmt(peak, '.3f', ' GB')}<br>"
        f"dynamic at loss {fmt(dynamic, '.3f', ' GB')}"
    )


def experiment_table(variants, summaries: dict) -> str:
    available = [summaries[v] for v in variants if v in summaries]
    if not available:
        return "<p class='note'>No runs found.</p>"

    best_throughput = max(s["tokensPerSecond"] for s in available)
    rows = []
    for summary in available:
        throughput_class = (
            " class='best'"
            if summary["tokensPerSecond"] == best_throughput
            else ""
        )
        rows.append(
            "<tr>"
            f"<td>{escape(summary['variant'])}</td>"
            f"<td>{seq_len(summary)}</td>"
            f"<td>{summary['batchSize']}</td>"
            f"<td>{tokens_per_step(summary):,}</td>"
            f"<td>{summary['stepTimeMs']:.2f}</td>"
            f"<td{throughput_class}>"
            f"{summary['tokensPerSecond']:,.0f}</td>"
            f"<td>{fmt(gb(summary.get('peakAllocatedBytes')), '.3f')}</td>"
            f"<td>{fmt(gb(summary.get('peakReservedBytes')), '.3f')}</td>"
            f"<td>{fmt(dynamic_gb(summary), '.3f')}</td>"
            f"<td>{fmt(mb_per_token(summary), '.2f')}</td>"
            f"<td>{fmt(gb(summary.get('optimizerStateBytes')), '.3f')}</td>"
            "</tr>"
        )

    return (
        "<table><thead><tr>"
        "<th>Run</th><th>Seq</th><th>Batch</th><th>Tokens/step</th>"
        "<th>Step (ms)</th><th>Tok/s</th>"
        "<th>Peak alloc (GB)</th><th>Peak reserved (GB)</th>"
        "<th>Dynamic @ loss (GB)</th><th>MB/token</th>"
        "<th>Adam state (GB)</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def checkpoint_table(summaries: dict) -> str:
    rows = []
    for base_name, checkpoint_name, label in CHECKPOINT_PAIRS:
        base = summaries.get(base_name)
        checkpointed = summaries.get(checkpoint_name)
        if base is None or checkpointed is None:
            continue

        base_peak = gb(base["peakAllocatedBytes"])
        checkpoint_peak = gb(checkpointed["peakAllocatedBytes"])
        base_dynamic = dynamic_gb(base)
        checkpoint_dynamic = dynamic_gb(checkpointed)
        peak_change = 1 - checkpoint_peak / base_peak
        dynamic_change = 1 - checkpoint_dynamic / base_dynamic
        slowdown = checkpointed["stepTimeMs"] / base["stepTimeMs"] - 1

        rows.append(
            "<tr>"
            f"<td>{label}</td>"
            f"<td>{fmt(base_peak, '.3f')}</td>"
            f"<td>{fmt(checkpoint_peak, '.3f')}</td>"
            f"<td class='delta'>{peak_change:.1%}</td>"
            f"<td>{fmt(base_dynamic, '.3f')}</td>"
            f"<td>{fmt(checkpoint_dynamic, '.3f')}</td>"
            f"<td class='delta'>{dynamic_change:.1%}</td>"
            f"<td>{base['stepTimeMs']:.2f}</td>"
            f"<td>{checkpointed['stepTimeMs']:.2f}</td>"
            f"<td>{slowdown:+.0%}</td>"
            "</tr>"
        )

    return (
        "<table><thead><tr>"
        "<th>Configuration</th>"
        "<th>Peak base (GB)</th><th>Peak ckpt (GB)</th><th>Peak drop</th>"
        "<th>Dynamic base (GB)</th><th>Dynamic ckpt (GB)</th>"
        "<th>Dynamic drop</th>"
        "<th>Step base (ms)</th><th>Step ckpt (ms)</th><th>Slowdown</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _scatter_trace(runs, y_field, name, symbol, show_colorbar) -> go.Scatter:
    marker = {
        "size": 12,
        "symbol": symbol,
        "color": [seq_len(s) for s in runs],
        "colorscale": "Viridis",
        "cmin": 64,
        "cmax": 2048,
        "line": {"width": 1, "color": "#333333"},
    }
    if show_colorbar:
        marker["colorbar"] = {"title": "seq len", "x": 1.02, "len": 0.45}

    return go.Scatter(
        x=[tokens_per_step(s) for s in runs],
        y=[s[y_field] / 1e9 for s in runs],
        mode="markers",
        name=name,
        marker=marker,
        customdata=[[hover(s)] for s in runs],
        hovertemplate="%{customdata[0]}<extra></extra>",
        showlegend=False,
    )


def _throughput_trace(runs, name, symbol, show_colorbar) -> go.Scatter:
    marker = {
        "size": 12,
        "symbol": symbol,
        "color": [seq_len(s) for s in runs],
        "colorscale": "Viridis",
        "cmin": 64,
        "cmax": 2048,
        "line": {"width": 1, "color": "#333333"},
    }
    if show_colorbar:
        marker["colorbar"] = {"title": "seq len", "x": 1.02, "len": 0.45}

    return go.Scatter(
        x=[tokens_per_step(s) for s in runs],
        y=[s["tokensPerSecond"] for s in runs],
        mode="markers",
        name=name,
        marker=marker,
        customdata=[[hover(s)] for s in runs],
        hovertemplate="%{customdata[0]}<extra></extra>",
        showlegend=False,
    )


def build_figure(summaries: dict) -> go.Figure:
    warm = [s for s in summaries.values() if is_warm(s)]
    plain = [s for s in warm if not is_checkpointed(s)]
    checkpointed = [s for s in warm if is_checkpointed(s)]

    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Peak allocated memory vs work per step",
            "Throughput vs work per step",
            "Activation memory per token vs sequence length",
            "Checkpointing: peak allocated memory",
        ),
        horizontal_spacing=0.1,
        vertical_spacing=0.15,
    )

    figure.add_trace(
        _scatter_trace(
            plain,
            "peakAllocatedBytes",
            "No checkpointing",
            "circle",
            True,
        ),
        row=1,
        col=1,
    )
    if checkpointed:
        figure.add_trace(
            _scatter_trace(
                checkpointed,
                "peakAllocatedBytes",
                "Checkpointing",
                "x",
                False,
            ),
            row=1,
            col=1,
        )

    baseline = summaries.get("baseline")
    if baseline is not None:
        figure.add_trace(
            go.Scatter(
                x=[tokens_per_step(baseline)],
                y=[baseline["peakAllocatedBytes"] / 1e9],
                mode="markers",
                name="Cold baseline",
                marker={
                    "size": 13,
                    "symbol": "diamond-open",
                    "color": "#9aa0a6",
                    "line": {"width": 2, "color": "#5f6368"},
                },
                customdata=[[hover(baseline)]],
                hovertemplate="%{customdata[0]}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    figure.add_trace(
        _throughput_trace(plain, "No checkpointing", "circle", False),
        row=1,
        col=2,
    )
    if checkpointed:
        figure.add_trace(
            _throughput_trace(checkpointed, "Checkpointing", "x", False),
            row=1,
            col=2,
        )

    # The scatter traces use a sequence-length color scale, so their legend
    # swatches would not represent a single color. Add neutral proxies once.
    for symbol, label in (("circle", "No checkpointing"), ("x", "Checkpointing")):
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=label,
                marker={"size": 10, "color": "#6b7280", "symbol": symbol},
                hoverinfo="skip",
                showlegend=True,
            ),
            row=1,
            col=1,
        )

    def batch_one(variants):
        return [summaries[v] for v in variants if v in summaries]

    plain_seq = batch_one(
        (
            "seq128_b1",
            "seq256_b1",
            "seq512_b1_steady",
            "seq1024_b1",
            "seq2048_b1",
        )
    )
    ckpt_seq = batch_one(("seq512_b1_ckpt", "seq2048_b1_ckpt"))
    plain_batch = [
        s
        for s in plain
        if s["batchSize"] > 1 and seq_len(s) in (128, 256, 512)
    ]
    ckpt_batch = [s for s in checkpointed if s["batchSize"] > 1]

    if plain_seq:
        figure.add_trace(
            go.Scatter(
                x=[seq_len(s) for s in plain_seq],
                y=[mb_per_token(s) for s in plain_seq],
                mode="lines+markers",
                name="No checkpointing, batch 1",
                line={"color": "#EF553B", "width": 2},
                marker={"size": 9},
                customdata=[[hover(s)] for s in plain_seq],
                hovertemplate="%{customdata[0]}<extra></extra>",
            ),
            row=2,
            col=1,
        )
    if ckpt_seq:
        figure.add_trace(
            go.Scatter(
                x=[seq_len(s) for s in ckpt_seq],
                y=[mb_per_token(s) for s in ckpt_seq],
                mode="lines+markers",
                name="Checkpointing, batch 1",
                line={"color": "#636EFA", "width": 2, "dash": "dash"},
                marker={"size": 9, "symbol": "x"},
                customdata=[[hover(s)] for s in ckpt_seq],
                hovertemplate="%{customdata[0]}<extra></extra>",
            ),
            row=2,
            col=1,
        )
    if plain_batch or ckpt_batch:
        batch_runs = plain_batch + ckpt_batch
        figure.add_trace(
            go.Scatter(
                x=[seq_len(s) for s in batch_runs],
                y=[mb_per_token(s) for s in batch_runs],
                mode="markers",
                name="Batch > 1",
                marker={
                    "size": 10,
                    "symbol": [
                        "x" if is_checkpointed(s) else "circle"
                        for s in batch_runs
                    ],
                    "color": "#9aa0a6",
                    "line": {"width": 1, "color": "#444444"},
                },
                customdata=[[hover(s)] for s in batch_runs],
                hovertemplate="%{customdata[0]}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    pair_labels = []
    base_peaks = []
    checkpoint_peaks = []
    pair_hover = []
    for base_name, checkpoint_name, label in CHECKPOINT_PAIRS:
        base = summaries.get(base_name)
        checkpoint = summaries.get(checkpoint_name)
        if base is None or checkpoint is None:
            continue
        pair_labels.append(label)
        base_peaks.append(base["peakAllocatedBytes"] / 1e9)
        checkpoint_peaks.append(checkpoint["peakAllocatedBytes"] / 1e9)
        pair_hover.append(
            f"<b>{label}</b><br>"
            f"base: {base['stepTimeMs']:.2f} ms, "
            f"{base['tokensPerSecond']:,.0f} tok/s<br>"
            f"checkpointed: {checkpoint['stepTimeMs']:.2f} ms, "
            f"{checkpoint['tokensPerSecond']:,.0f} tok/s"
        )

    if pair_labels:
        figure.add_trace(
            go.Bar(
                x=pair_labels,
                y=base_peaks,
                name="No checkpointing",
                marker_color="#EF553B",
                text=[f"{value:.2f}" for value in base_peaks],
                textposition="outside",
                customdata=[[value] for value in pair_hover],
                hovertemplate="%{customdata[0]}<extra></extra>",
                showlegend=False,
            ),
            row=2,
            col=2,
        )
        figure.add_trace(
            go.Bar(
                x=pair_labels,
                y=checkpoint_peaks,
                name="Checkpointing",
                marker_color="#636EFA",
                text=[f"{value:.2f}" for value in checkpoint_peaks],
                textposition="outside",
                customdata=[[value] for value in pair_hover],
                hovertemplate="%{customdata[0]}<extra></extra>",
                showlegend=False,
            ),
            row=2,
            col=2,
        )

    figure.update_xaxes(
        title_text="Tokens per step",
        tickvals=[128, 256, 512, 1024, 2048, 4096, 8192],
        row=1,
        col=1,
    )
    figure.update_xaxes(
        title_text="Tokens per step",
        tickvals=[128, 256, 512, 1024, 2048, 4096, 8192],
        row=1,
        col=2,
    )
    figure.update_xaxes(
        title_text="Sequence length",
        tickvals=[128, 256, 512, 1024, 2048],
        row=2,
        col=1,
    )
    figure.update_xaxes(title_text="", row=2, col=2)
    figure.update_yaxes(title_text="Peak allocated (GB)", row=1, col=1)
    figure.update_yaxes(title_text="Tokens per second", row=1, col=2)
    figure.update_yaxes(
        title_text="Dynamic activation memory (MB/token)",
        row=2,
        col=1,
    )
    figure.update_yaxes(title_text="Peak allocated (GB)", row=2, col=2)

    figure.update_layout(
        height=1050,
        template="plotly_white",
        hovermode="closest",
        legend={"orientation": "h", "y": 1.08, "x": 0},
        margin={"t": 90},
        bargap=0.25,
    )
    return figure


def key_findings(summaries: dict) -> list[str]:
    findings = []

    base_batch = summaries.get("seq512_b1_steady")
    large_batch = summaries.get("seq512_b16")
    if base_batch and large_batch:
        throughput_gain = (
            large_batch["tokensPerSecond"] / base_batch["tokensPerSecond"]
        )
        memory_gain = (
            large_batch["peakAllocatedBytes"]
            / base_batch["peakAllocatedBytes"]
        )
        findings.append(
            "At <code>seq=512</code>, raising batch size from 1 to 16 "
            f"raises throughput {throughput_gain:.1f}&times; "
            f"({base_batch['tokensPerSecond']:,.0f} &rarr; "
            f"{large_batch['tokensPerSecond']:,.0f} tok/s) while peak "
            f"allocated memory grows {memory_gain:.1f}&times; "
            f"({gb(base_batch['peakAllocatedBytes']):.2f} &rarr; "
            f"{gb(large_batch['peakAllocatedBytes']):.2f} GB). "
            "The B200 is underutilized at batch 1."
        )

    seq512_runs = [
        s
        for s in summaries.values()
        if is_warm(s)
        and not is_checkpointed(s)
        and seq_len(s) == 512
    ]
    if len(seq512_runs) > 1:
        per_token = [mb_per_token(s) for s in seq512_runs]
        average = sum(per_token) / len(per_token)
        spread = max(per_token) / min(per_token) - 1
        findings.append(
            "At <code>seq=512</code>, dynamic activation memory is "
            f"{average:.2f} MB/token for every batch size from 1 to 16 "
            f"(spread {spread:.0%}). Activation memory therefore scales "
            "with tokens per step, not with the number of micro-batches."
        )

    short = summaries.get("seq512_b1_steady")
    long = summaries.get("seq2048_b1")
    if short and long:
        token_growth = mb_per_token(long) / mb_per_token(short)
        peak_growth = (
            long["peakAllocatedBytes"] / short["peakAllocatedBytes"]
        )
        findings.append(
            "At batch 1, going from <code>seq=512</code> to "
            f"<code>seq=2048</code> raises activation memory per token "
            f"{token_growth:.1f}&times; "
            f"({mb_per_token(short):.2f} &rarr; "
            f"{mb_per_token(long):.2f} MB/token) and peak allocated "
            f"memory {peak_growth:.1f}&times; "
            f"({gb(short['peakAllocatedBytes']):.2f} &rarr; "
            f"{gb(long['peakAllocatedBytes']):.2f} GB). The attention "
            "score/softmax buffers introduce the super-linear term."
        )

    base = summaries.get("seq2048_b1")
    checkpointed = summaries.get("seq2048_b1_ckpt")
    if base and checkpointed:
        peak_drop = 1 - (
            checkpointed["peakAllocatedBytes"] / base["peakAllocatedBytes"]
        )
        dynamic_drop = 1 - (
            checkpointed["dynamicAtLossBytes"] / base["dynamicAtLossBytes"]
        )
        slowdown = checkpointed["stepTimeMs"] / base["stepTimeMs"] - 1
        findings.append(
            "Activation checkpointing at <code>seq=2048</code>, batch 1 "
            f"cuts peak allocated memory {peak_drop:.0%} "
            f"({gb(base['peakAllocatedBytes']):.2f} &rarr; "
            f"{gb(checkpointed['peakAllocatedBytes']):.2f} GB) and "
            f"dynamic activation memory {dynamic_drop:.0%} for a "
            f"{slowdown:.0%} step-time cost. It turns the long-sequence "
            "regime from memory-bound into compute-bound."
        )

    base_b8 = summaries.get("seq512_b8")
    ckpt_b8 = summaries.get("seq512_b8_ckpt")
    if base_b8 and ckpt_b8:
        peak_drop = 1 - (
            ckpt_b8["peakAllocatedBytes"] / base_b8["peakAllocatedBytes"]
        )
        slowdown = ckpt_b8["stepTimeMs"] / base_b8["stepTimeMs"] - 1
        findings.append(
            "At <code>seq=512</code>, batch 8, checkpointing cuts peak "
            f"memory {peak_drop:.0%} "
            f"({gb(base_b8['peakAllocatedBytes']):.2f} &rarr; "
            f"{gb(ckpt_b8['peakAllocatedBytes']):.2f} GB) for a "
            f"{slowdown:.0%} step-time cost. This is the trade to use "
            "when a larger micro-batch would otherwise not fit."
        )

    baseline = summaries.get("baseline")
    if baseline and short:
        findings.append(
            "The cold baseline peaks at "
            f"{gb(baseline['peakAllocatedBytes']):.2f} GB, below the "
            f"steady-state {gb(short['peakAllocatedBytes']):.2f} GB. "
            "The measured step is the first one, so Adam state is "
            "allocated after backward and is not resident during the "
            "forward pass. Use the warm runs for capacity planning."
        )

    return findings


def write_comparison(logs_dir: Path, output_path: Path) -> None:
    summaries = load_summaries(logs_dir)
    if not summaries:
        raise FileNotFoundError(f"No summary.json files found under {logs_dir}")

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    findings_html = "".join(
        f"<li>{finding}</li>" for finding in key_findings(summaries)
    )

    group_sections = []
    for title, description, variants in GROUP_DEFINITIONS:
        group_sections.append(
            f"<h3>{title}</h3>"
            f"<p class='caption'>{description}</p>"
            + experiment_table(variants, summaries)
        )

    baseline_table = experiment_table(("baseline",), summaries)

    figure = build_figure(summaries)
    figure_html = figure.to_html(
        full_html=False,
        include_plotlyjs=True,
        config={"displaylogo": False, "responsive": True},
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>GPT-1 B200 profiling comparison</title>"
        f"<style>{STYLE}</style></head><body>"
        "<h1>GPT-1 B200 memory and throughput comparison</h1>"
        f"<p class='note'>Generated {generated} from "
        f"<code>{escape(str(logs_dir))}</code>. "
        f"{len(summaries)} profiled runs. FP32, dropout 0.1, one warmup "
        "step, one profiled step, three timed steps.</p>"
        "<h2>Key findings</h2>"
        f"<ul class='findings'>{findings_html}</ul>"
        "<h2>Experiment tables</h2>"
        + "".join(group_sections)
        + "<h2>Activation checkpointing</h2>"
        "<p class='caption'>Green columns are reductions; the last column "
        "is the step-time cost of checkpointing.</p>"
        + checkpoint_table(summaries)
        + "<h2>Cold baseline vs steady state</h2>"
        "<p class='caption'>The original baseline profiled the first-ever "
        "step. The steady runs profile a step after Adam state already "
        "exists, which is the realistic training footprint.</p>"
        + baseline_table
        + "<h2>Charts</h2>"
        "<p class='caption'>Color encodes sequence length; circles are "
        "uncheckpointed runs and &times; marks checkpointed runs. The "
        "cold baseline is the hollow diamond.</p>"
        + figure_html
        + "<h2>Measurement notes</h2>"
        "<ul class='findings'>"
        "<li><strong>Dynamic at loss</strong> is the CUDA allocated total "
        "after the loss, minus parameters, inputs, labels, and resident "
        "Adam state. It is measured by phase probes around the step. It "
        "includes the logits tensor.</li>"
        "<li>The PyTorch profiler's own <code>activation</code> category "
        "is unreliable on B200: it reports about 50 KB while the phase "
        "probes show roughly 1.1 GB of dynamic memory at "
        "<code>seq=512</code>, batch 1. The comparison uses the probe "
        "value, not the profiler category.</li>"
        "<li>The model context length stays 512 for every run up to "
        "<code>seq=512</code>, so parameter count and Adam state are "
        "fixed. At 1024 and 2048 the context and position embeddings "
        "grow, so Adam state rises slightly.</li>"
        "<li><strong>Peak allocated</strong> is PyTorch's allocator "
        "high-water mark. <strong>Peak reserved</strong> is the caching "
        "allocator's reservation and can be higher.</li>"
        "<li>Timing is the median of three measured steps and includes "
        "the optimizer step. Short-sequence timings are noisy because "
        "the GPU clocks are still ramping.</li>"
        "</ul>"
        "</body></html>"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a comparison dashboard from GPT-1 profiler runs"
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help="Directory containing <variant>/summary.json files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path (default: <logs-dir>/comparison.html)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target = args.output or args.logs_dir / "comparison.html"
    write_comparison(args.logs_dir, target)
    print(f"Wrote {target}")
