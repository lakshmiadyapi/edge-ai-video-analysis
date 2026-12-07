"""
ui/sidebar.py — Premium sidebar controls for the Edge AI dashboard.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))


def render_sidebar() -> dict:
    """Render sidebar and return settings dict."""

    # ── Branding ────────────────────────────────────────────────────────
    st.sidebar.markdown(
        """
        <div style="text-align:center; padding: 12px 0 20px 0;">
            <div style="font-size:2.4rem; margin-bottom:4px;">🎯</div>
            <div style="font-size:1.1rem; font-weight:700;
                        background: linear-gradient(90deg,#6366f1,#a855f7,#ec4899);
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                        background-clip:text;">
                Edge AI Vision
            </div>
            <div style="font-size:0.72rem; color:#475569; margin-top:2px;
                        letter-spacing:0.1em; text-transform:uppercase;">
                Real-Time Analysis
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        '<hr style="border-color:rgba(99,102,241,0.2); margin:0 0 16px 0;">',
        unsafe_allow_html=True,
    )

    # ── Video source ────────────────────────────────────────────────────
    st.sidebar.markdown(
        '<p style="color:#94a3b8; font-size:0.72rem; font-weight:600; '
        'letter-spacing:0.1em; text-transform:uppercase; margin-bottom:6px;">'
        '📡  VIDEO SOURCE</p>',
        unsafe_allow_html=True,
    )

    source_choice = st.sidebar.radio(
        "Video Source",
        options=["📷  Webcam", "📁  Video File"],
        index=0,
        label_visibility="collapsed",
    )

    source_type = "webcam" if "Webcam" in source_choice else "file"
    video_path: str | None = None

    if source_type == "file":
        uploaded = st.sidebar.file_uploader(
            "Upload video (MP4 · AVI · MOV)",
            type=["mp4", "avi", "mov"],
            help="Supported formats: MP4, AVI, MOV",
        )
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".mp4"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="edgeai_")
            tmp.write(uploaded.read())
            tmp.flush()
            tmp.close()
            video_path = tmp.name
            st.sidebar.success(f"✅ {uploaded.name}")

    st.sidebar.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Processing mode ─────────────────────────────────────────────────
    st.sidebar.markdown(
        '<p style="color:#94a3b8; font-size:0.72rem; font-weight:600; '
        'letter-spacing:0.1em; text-transform:uppercase; margin-bottom:6px;">'
        '⚙️  PROCESSING MODE</p>',
        unsafe_allow_html=True,
    )

    mode_choice = st.sidebar.selectbox(
        "Mode",
        options=["Optimised  🚀", "Baseline  📐"],
        index=0,
        label_visibility="collapsed",
        help="Optimised: frame-skip + resolution scale.\nBaseline: full resolution, every frame.",
    )
    mode = "optimised" if "Optimised" in mode_choice else "baseline"

    st.sidebar.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Detection settings ───────────────────────────────────────────────
    st.sidebar.markdown(
        '<p style="color:#94a3b8; font-size:0.72rem; font-weight:600; '
        'letter-spacing:0.1em; text-transform:uppercase; margin-bottom:6px;">'
        '🔍  DETECTION</p>',
        unsafe_allow_html=True,
    )

    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
        help="Discard detections below this score",
    )

    st.sidebar.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

    # ── Display options ──────────────────────────────────────────────────
    st.sidebar.markdown(
        '<p style="color:#94a3b8; font-size:0.72rem; font-weight:600; '
        'letter-spacing:0.1em; text-transform:uppercase; margin:12px 0 6px 0;">'
        '🎨  DISPLAY</p>',
        unsafe_allow_html=True,
    )

    show_labels    = st.sidebar.checkbox("Show class labels",  value=True)
    show_track_ids = st.sidebar.checkbox("Show track IDs",     value=True)

    # ── History ──────────────────────────────────────────────────────────
    max_history_rows = st.sidebar.number_input(
        "History rows",
        min_value=50,
        max_value=500,
        value=100,
        step=25,
        help="Max rows shown in Detection History tab",
    )

    # ── Hardware badge ───────────────────────────────────────────────────
    st.sidebar.markdown(
        '<hr style="border-color:rgba(99,102,241,0.2); margin:16px 0 12px 0;">',
        unsafe_allow_html=True,
    )

    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram     = torch.cuda.get_device_properties(0).total_memory / 1e9
            hw_html  = (
                f'<div style="background:rgba(16,185,129,0.1);border:1px solid '
                f'rgba(16,185,129,0.3);border-radius:10px;padding:10px 12px;">'
                f'<div style="color:#34d399;font-size:0.72rem;font-weight:600;'
                f'letter-spacing:0.08em;text-transform:uppercase;">🟢 CUDA Active</div>'
                f'<div style="color:#94a3b8;font-size:0.75rem;margin-top:4px;">'
                f'{gpu_name}<br>{vram:.1f} GB VRAM</div></div>'
            )
        else:
            hw_html  = (
                '<div style="background:rgba(245,158,11,0.1);border:1px solid '
                'rgba(245,158,11,0.3);border-radius:10px;padding:10px 12px;">'
                '<div style="color:#fbbf24;font-size:0.72rem;font-weight:600;'
                'letter-spacing:0.08em;text-transform:uppercase;">🟡 CPU Mode</div>'
                '<div style="color:#94a3b8;font-size:0.75rem;margin-top:4px;">'
                'No GPU detected</div></div>'
            )
    except ImportError:
        hw_html = '<div style="color:#475569;font-size:0.8rem;">PyTorch not found</div>'

    st.sidebar.markdown(hw_html, unsafe_allow_html=True)

    st.sidebar.markdown(
        '<div style="text-align:center;color:#334155;font-size:0.68rem;'
        'margin-top:20px;letter-spacing:0.05em;">Edge AI · Fully Offline · v1.0</div>',
        unsafe_allow_html=True,
    )

    return {
        "source_type":       source_type,
        "video_path":        video_path,
        "mode":              mode,
        "confidence":        float(confidence),
        "show_labels":       show_labels,
        "show_track_ids":    show_track_ids,
        "max_history_rows":  int(max_history_rows),
    }
