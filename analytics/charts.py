"""
analytics/charts.py — Premium Plotly chart builders for the Edge AI dashboard.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.express as px

# ── Colour palette ────────────────────────────────────────────────────────────

_INDIGO   = "#6366f1"
_VIOLET   = "#8b5cf6"
_PINK     = "#ec4899"
_EMERALD  = "#10b981"
_AMBER    = "#f59e0b"
_SKY      = "#0ea5e9"
_ROSE     = "#f43f5e"
_SLATE    = "#1e293b"
_BG       = "#080c14"
_GRID     = "rgba(99,102,241,0.12)"
_ZERO     = "rgba(99,102,241,0.25)"

_CLASS_COLOURS = [
    _INDIGO, _VIOLET, _PINK, _EMERALD, _AMBER,
    _SKY, _ROSE, "#a3e635", "#fb923c", "#34d399",
]

# ── Shared layout ─────────────────────────────────────────────────────────────

_BASE = dict(
    plot_bgcolor  = _BG,
    paper_bgcolor = _BG,
    font          = dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
    margin        = dict(l=16, r=16, t=48, b=16),
    hoverlabel    = dict(
        bgcolor    = "#1e293b",
        bordercolor= _INDIGO,
        font_color = "#e2e8f0",
        font_size  = 12,
    ),
)

_AXIS_STYLE = dict(
    gridcolor     = _GRID,
    zerolinecolor = _ZERO,
    tickcolor     = "#475569",
    tickfont      = dict(color="#94a3b8", size=11),
    title_font    = dict(color="#94a3b8", size=12),
    linecolor     = "rgba(99,102,241,0.2)",
)


def _fig(title: str, height: int = 280) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title = dict(
            text      = title,
            font      = dict(color="#a5b4fc", size=14, family="Inter, sans-serif"),
            x         = 0.0,
            xanchor   = "left",
            pad       = dict(l=4),
        ),
        height = height,
        **_BASE,
    )
    return fig


# ── Chart builders ────────────────────────────────────────────────────────────

def bar_chart_counts(counts: dict) -> go.Figure:
    """Horizontal bar chart: class → count."""
    fig = _fig("🎯  Object Counts", height=max(220, 60 + len(counts) * 38))

    if not counts:
        fig.add_annotation(
            text      = "No detections yet",
            xref      = "paper", yref = "paper",
            x=0.5, y=0.5, showarrow=False,
            font      = dict(color="#475569", size=14),
        )
        return fig

    classes = list(counts.keys())
    values  = list(counts.values())
    colours = [_CLASS_COLOURS[i % len(_CLASS_COLOURS)] for i in range(len(classes))]

    fig.add_trace(go.Bar(
        x           = values,
        y           = classes,
        orientation = "h",
        marker      = dict(
            color   = colours,
            line    = dict(color="rgba(0,0,0,0)", width=0),
            opacity = 0.9,
        ),
        text          = values,
        textposition  = "outside",
        textfont      = dict(color="#e2e8f0", size=12, family="Inter"),
        hovertemplate = "<b>%{y}</b><br>Count: %{x}<extra></extra>",
    ))

    fig.update_xaxes(**_AXIS_STYLE, showgrid=True)
    fig.update_yaxes(**_AXIS_STYLE, showgrid=False)
    return fig


def fps_time_series(history: list[dict]) -> go.Figure:
    """Filled line chart: FPS over time."""
    fig = _fig("⚡  FPS Over Time", height=240)

    if not history:
        return fig

    fps_vals = [s.get("fps", 0.0)        for s in history]
    x_vals   = list(range(len(fps_vals)))

    # Target FPS reference line
    fig.add_hline(
        y           = 25,
        line_dash   = "dot",
        line_color  = "rgba(99,102,241,0.4)",
        line_width  = 1,
        annotation_text      = "Target 25 fps",
        annotation_font_color= "#6366f1",
        annotation_position  = "top right",
    )

    fig.add_trace(go.Scatter(
        x           = x_vals,
        y           = fps_vals,
        mode        = "lines",
        line        = dict(color=_EMERALD, width=2.5, shape="spline", smoothing=0.8),
        fill        = "tozeroy",
        fillcolor   = "rgba(16,185,129,0.07)",
        name        = "FPS",
        hovertemplate = "Sample %{x}<br><b>%{y:.1f} fps</b><extra></extra>",
    ))

    fig.update_xaxes(**_AXIS_STYLE, title="Sample")
    fig.update_yaxes(**_AXIS_STYLE, title="FPS", rangemode="tozero")
    return fig


def cpu_gpu_gauge(cpu_pct: float, gpu_pct: float) -> go.Figure:
    """Side-by-side CPU and GPU gauge indicators."""
    fig = _fig("🖥️  System Utilisation", height=240)

    def _gauge(value, label, colour, domain_x):
        pct = min(max(value, 0), 100)
        bar_colour = _ROSE if pct > 85 else (_AMBER if pct > 60 else colour)
        return go.Indicator(
            mode   = "gauge+number+delta",
            value  = pct,
            delta  = dict(reference=50, valueformat=".1f",
                          increasing_color=_ROSE, decreasing_color=_EMERALD),
            number = dict(suffix="%", font=dict(color="#e2e8f0", size=22)),
            title  = dict(text=label, font=dict(color="#94a3b8", size=13)),
            gauge  = dict(
                axis  = dict(
                    range     = [0, 100],
                    tickcolor = "#475569",
                    tickfont  = dict(color="#94a3b8", size=10),
                ),
                bar   = dict(color=bar_colour, thickness=0.28),
                bgcolor     = "#0d1526",
                borderwidth = 1,
                bordercolor = "rgba(99,102,241,0.25)",
                steps = [
                    dict(range=[0,  60],  color="rgba(30,41,59,0.6)"),
                    dict(range=[60, 85],  color="rgba(245,158,11,0.08)"),
                    dict(range=[85, 100], color="rgba(244,63,94,0.12)"),
                ],
                threshold = dict(
                    line      = dict(color=_ROSE, width=2),
                    thickness = 0.75,
                    value     = 85,
                ),
            ),
            domain = dict(x=domain_x, y=[0.05, 0.95]),
        )

    fig.add_trace(_gauge(cpu_pct, "CPU", _INDIGO, [0.0, 0.44]))
    fig.add_trace(_gauge(gpu_pct, "GPU", _VIOLET, [0.56, 1.0]))
    return fig


def inference_time_series(history: list[dict]) -> go.Figure:
    """Filled line chart: inference latency (ms) over samples."""
    fig = _fig("🧠  Inference Latency (ms)", height=240)

    if not history:
        return fig

    ms_vals = [s.get("inference_ms", 0.0) for s in history]
    x_vals  = list(range(len(ms_vals)))

    # 33 ms = 30 fps budget line
    fig.add_hline(
        y           = 33,
        line_dash   = "dot",
        line_color  = "rgba(245,158,11,0.5)",
        line_width  = 1,
        annotation_text      = "33 ms (30 fps budget)",
        annotation_font_color= _AMBER,
        annotation_position  = "top right",
    )

    fig.add_trace(go.Scatter(
        x           = x_vals,
        y           = ms_vals,
        mode        = "lines",
        line        = dict(color=_AMBER, width=2.5, shape="spline", smoothing=0.8),
        fill        = "tozeroy",
        fillcolor   = "rgba(245,158,11,0.07)",
        name        = "Inference ms",
        hovertemplate = "Sample %{x}<br><b>%{y:.1f} ms</b><extra></extra>",
    ))

    fig.update_xaxes(**_AXIS_STYLE, title="Sample")
    fig.update_yaxes(**_AXIS_STYLE, title="ms", rangemode="tozero")
    return fig


def class_pie_chart(counts: dict) -> go.Figure:
    """Donut chart: class distribution."""
    fig = _fig("🍩  Class Distribution", height=280)

    if not counts:
        return fig

    labels  = list(counts.keys())
    values  = list(counts.values())
    colours = [_CLASS_COLOURS[i % len(_CLASS_COLOURS)] for i in range(len(labels))]

    fig.add_trace(go.Pie(
        labels          = labels,
        values          = values,
        hole            = 0.55,
        textfont        = dict(color="white", size=12),
        marker          = dict(
            colors      = colours,
            line        = dict(color=_BG, width=3),
        ),
        hovertemplate   = "<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
        rotation        = 90,
    ))

    total = sum(values)
    fig.add_annotation(
        text       = f"<b>{total}</b><br><span style='font-size:11px;color:#94a3b8'>total</span>",
        x=0.5, y=0.5, showarrow=False,
        font       = dict(size=22, color="#e2e8f0"),
        xref="paper", yref="paper",
    )

    fig.update_layout(
        legend = dict(
            font        = dict(color="#cbd5e1", size=11),
            bgcolor     = "rgba(0,0,0,0)",
            bordercolor = "rgba(0,0,0,0)",
        )
    )
    return fig


def comparison_bar(baseline_stats: dict, optimised_stats: dict) -> go.Figure:
    """Grouped bar: baseline vs optimised across key metrics."""
    fig = _fig("⚖️  Baseline vs Optimised", height=320)

    metrics = ["avg_fps", "avg_inference_ms", "avg_cpu"]
    labels  = ["Avg FPS", "Avg Inference (ms)", "Avg CPU %"]

    b_vals = [round(baseline_stats.get(m, 0.0),  2) for m in metrics]
    o_vals = [round(optimised_stats.get(m, 0.0), 2) for m in metrics]

    fig.add_trace(go.Bar(
        name          = "Baseline",
        x             = labels,
        y             = b_vals,
        marker        = dict(
            color     = _SKY,
            opacity   = 0.85,
            line      = dict(color="rgba(0,0,0,0)", width=0),
        ),
        text          = b_vals,
        textposition  = "outside",
        textfont      = dict(color="#e2e8f0", size=12),
        hovertemplate = "<b>Baseline</b><br>%{x}: %{y}<extra></extra>",
    ))

    fig.add_trace(go.Bar(
        name          = "Optimised",
        x             = labels,
        y             = o_vals,
        marker        = dict(
            color     = _EMERALD,
            opacity   = 0.85,
            line      = dict(color="rgba(0,0,0,0)", width=0),
        ),
        text          = o_vals,
        textposition  = "outside",
        textfont      = dict(color="#e2e8f0", size=12),
        hovertemplate = "<b>Optimised</b><br>%{x}: %{y}<extra></extra>",
    ))

    fig.update_layout(
        barmode = "group",
        bargap  = 0.25,
        legend  = dict(
            font        = dict(color="#cbd5e1", size=12),
            bgcolor     = "rgba(14,18,30,0.8)",
            bordercolor = "rgba(99,102,241,0.3)",
            borderwidth = 1,
        ),
    )
    fig.update_xaxes(**_AXIS_STYLE)
    fig.update_yaxes(**_AXIS_STYLE)
    return fig


def ram_gauge(ram_used_gb: float, ram_total_gb: float) -> go.Figure:
    """Single gauge for RAM usage."""
    fig = _fig("💾  RAM Usage", height=200)

    pct = (ram_used_gb / ram_total_gb * 100) if ram_total_gb > 0 else 0
    colour = _ROSE if pct > 85 else (_AMBER if pct > 65 else _INDIGO)

    fig.add_trace(go.Indicator(
        mode   = "gauge+number",
        value  = round(ram_used_gb, 2),
        number = dict(suffix=" GB", font=dict(color="#e2e8f0", size=24)),
        title  = dict(
            text = f"RAM  ({ram_total_gb:.1f} GB total)",
            font = dict(color="#94a3b8", size=12),
        ),
        gauge  = dict(
            axis  = dict(
                range     = [0, ram_total_gb],
                tickcolor = "#475569",
                tickfont  = dict(color="#94a3b8", size=10),
            ),
            bar         = dict(color=colour, thickness=0.28),
            bgcolor     = "#0d1526",
            borderwidth = 1,
            bordercolor = "rgba(99,102,241,0.25)",
            steps = [
                dict(range=[0,                  ram_total_gb*0.65], color="rgba(30,41,59,0.6)"),
                dict(range=[ram_total_gb*0.65,  ram_total_gb*0.85], color="rgba(245,158,11,0.08)"),
                dict(range=[ram_total_gb*0.85,  ram_total_gb],      color="rgba(244,63,94,0.12)"),
            ],
        ),
        domain = dict(x=[0.1, 0.9], y=[0, 1]),
    ))
    return fig
