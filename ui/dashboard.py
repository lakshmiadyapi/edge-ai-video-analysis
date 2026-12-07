"""
ui/dashboard.py — Premium UI components for the Edge AI dashboard.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import cv2
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from analytics.charts import (
    bar_chart_counts,
    fps_time_series,
    comparison_bar,
    ram_gauge,
)


# ── Metric cards ──────────────────────────────────────────────────────────────

def render_metrics_row(latest: dict, is_running: bool = False) -> None:
    """Four glowing metric cards: FPS · CPU · GPU · RAM."""
    fps  = latest.get("fps",          0.0)
    cpu  = latest.get("cpu_percent",  0.0)
    gpu  = latest.get("gpu_percent",  0.0)
    ram  = latest.get("ram_used_gb",  0.0)

    # Status badge
    if is_running:
        st.markdown(
            '<span class="status-live"><span class="pulse"></span>LIVE</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-idle">● IDLE</span>',
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "⚡ FPS",
            f"{fps:.1f}",
            delta=f"{fps - 15:.1f}" if fps > 0 else None,
            delta_color="normal",
            help="Frames processed per second",
        )
    with c2:
        st.metric(
            "🖥️ CPU",
            f"{cpu:.0f}%",
            delta=None,
            help="CPU utilisation",
        )
    with c3:
        st.metric(
            "🎮 GPU",
            f"{gpu:.0f}%",
            delta=None,
            help="GPU utilisation (NVIDIA RTX 2050)",
        )
    with c4:
        st.metric(
            "💾 RAM",
            f"{ram:.1f} GB",
            delta=None,
            help="RAM currently in use",
        )


# ── Annotated video feed ──────────────────────────────────────────────────────

def render_annotated_feed(frame: np.ndarray, placeholder) -> None:
    """Display a BGR OpenCV frame in a Streamlit placeholder."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    placeholder.image(rgb, channels="RGB", use_container_width=True)


# ── Detection history table ───────────────────────────────────────────────────

def render_detection_table(records: list[dict], max_rows: int = 100) -> None:
    """Styled detection history dataframe."""
    import pandas as pd

    if not records:
        st.markdown(
            '<div class="info-card" style="text-align:center;color:#475569;">'
            '🔍 No detections recorded yet. Start the feed to begin logging.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    rows = []
    for r in list(records)[:max_rows]:
        rows.append({
            "🎞 Frame":     r.get("frame_number", ""),
            "🕐 Time":      str(r.get("timestamp", ""))[:19],
            "🏷 Class":     r.get("class_name",   ""),
            "🔢 Track ID":  r.get("track_id",     "—"),
            "📊 Conf":      f"{r.get('confidence', 0):.2f}",
            "x1": f"{r.get('x1', 0):.0f}",
            "y1": f"{r.get('y1', 0):.0f}",
            "x2": f"{r.get('x2', 0):.0f}",
            "y2": f"{r.get('y2', 0):.0f}",
        })

    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        use_container_width = True,
        height              = 340,
        hide_index          = True,
    )


# ── Comparison section ────────────────────────────────────────────────────────

def render_comparison(baseline_stats: dict, optimised_stats: dict) -> None:
    """Comparison bar chart + delta table."""
    if not baseline_stats or not optimised_stats:
        st.markdown(
            '<div class="info-card">'
            '<p style="margin:0;color:#94a3b8;font-size:0.9rem;">'
            '⚖️ Run the pipeline once in <b>Baseline</b> mode and once in '
            '<b>Optimised</b> mode, then stop — this chart will appear.'
            '</p></div>',
            unsafe_allow_html=True,
        )
        return

    st.plotly_chart(
        comparison_bar(baseline_stats, optimised_stats),
        use_container_width=True,
    )

    import pandas as pd

    rows = []
    for metric, label in [
        ("avg_fps",          "Avg FPS"),
        ("avg_inference_ms", "Avg Inference (ms)"),
        ("avg_cpu",          "Avg CPU %"),
    ]:
        b = baseline_stats.get(metric, 0.0)
        o = optimised_stats.get(metric, 0.0)
        if metric == "avg_fps":
            delta = ((o - b) / b * 100) if b else 0.0
            better = "✅ Optimised" if o >= b else "✅ Baseline"
        else:
            delta = ((b - o) / b * 100) if b else 0.0
            better = "✅ Optimised" if o <= b else "✅ Baseline"

        rows.append({
            "Metric":    label,
            "Baseline":  round(b, 2),
            "Optimised": round(o, 2),
            "Δ %":       f"{delta:+.1f}%",
            "Winner":    better,
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
