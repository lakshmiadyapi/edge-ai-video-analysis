"""
app.py — Edge AI Video Analysis · Premium Dashboard

Run with:
    streamlit run app.py

One-frame-per-rerun architecture:
  - cv2.VideoCapture is kept open in st.session_state between reruns
  - Exactly one frame is processed per script execution
  - st.rerun() triggers the next frame immediately
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).parent.resolve()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2
import numpy as np
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title            = "Edge AI · Video Analysis",
    layout                = "wide",
    page_icon             = "🎯",
    initial_sidebar_state = "expanded",
)

# ── Project imports ───────────────────────────────────────────────────────────

from ui.theme    import inject_theme
from ui.sidebar  import render_sidebar
from ui.dashboard import (
    render_metrics_row,
    render_annotated_feed,
    render_detection_table,
    render_comparison,
)
from analytics.charts import (
    bar_chart_counts,
    fps_time_series,
    cpu_gpu_gauge,
    inference_time_series,
    class_pie_chart,
    ram_gauge,
)

inject_theme(st)

# ── Header ────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div style="display:flex; align-items:center; gap:16px; padding:8px 0 4px 0;">
        <div style="font-size:2.6rem;">🎯</div>
        <div>
            <h1 style="margin:0; padding:0; line-height:1.1;">
                Edge AI — Real-Time Video Analysis
            </h1>
            <p style="margin:4px 0 0 2px; color:#475569; font-size:0.82rem;
                      letter-spacing:0.05em;">
                YOLOv8n · ByteTrack · NVIDIA RTX 2050 · 100% Offline
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<hr style="border-color:rgba(99,102,241,0.2); margin:10px 0 20px 0;">',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

settings = render_sidebar()

# ── Session state defaults ────────────────────────────────────────────────────

_DEFAULTS = {
    "running":         False,
    "frame_num":       0,
    "cap":             None,
    "detector":        None,
    "tracker":         None,
    "counter":         None,
    "performance":     None,
    "fps_counter":     None,
    "database":        None,
    "optimizer":       None,
    "last_frame":      None,
    "last_counts":     {},
    "last_perf":       {},
    "last_history":    [],
    "db_batch":        [],
    "baseline_stats":  {},
    "optimised_stats": {},
    "total_frames":    0,
    "session_dets":    0,
    "session_ids":     0,
}

for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Pipeline helpers ──────────────────────────────────────────────────────────

def _load_pipeline(settings: dict) -> bool:
    from core.detector          import Detector
    from core.tracker           import Tracker
    from core.optimizer         import FrameOptimizer
    from core.database          import DatabaseManager
    from analytics.counter      import ObjectCounter
    from analytics.performance  import PerformanceMonitor, FPSCounter

    if st.session_state.detector is not None:
        try:
            st.session_state.detector.unload()
        except Exception:
            pass

    try:
        det = Detector(confidence=settings["confidence"])
        det.load()
    except Exception as exc:
        st.error(f"❌ Failed to load model: {exc}")
        return False

    st.session_state.detector    = det
    st.session_state.tracker     = Tracker()
    st.session_state.counter     = ObjectCounter()
    st.session_state.performance = PerformanceMonitor(history_size=200)
    st.session_state.fps_counter = FPSCounter(window=30)
    st.session_state.database    = DatabaseManager()
    st.session_state.optimizer   = FrameOptimizer(mode=settings["mode"])
    st.session_state.frame_num   = 0
    st.session_state.db_batch    = []
    st.session_state.session_dets = 0
    st.session_state.session_ids  = 0
    return True


def _open_capture(settings: dict) -> bool:
    source = 0 if settings["source_type"] == "webcam" else settings["video_path"]
    cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    if not cap.isOpened():
        return False
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS,          30)
    st.session_state.cap          = cap
    st.session_state.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return True


def _release_capture():
    if st.session_state.cap is not None:
        st.session_state.cap.release()
        st.session_state.cap = None


# ── Annotation helper ─────────────────────────────────────────────────────────

_COLOURS = [
    (99,  102, 241),   # indigo
    (139,  92, 246),   # violet
    (236,  72, 153),   # pink
    ( 16, 185, 129),   # emerald
    (245, 158,  11),   # amber
    ( 14, 165, 233),   # sky
    (244,  63,  94),   # rose
    (163, 230,  53),   # lime
    (251, 146,  60),   # orange
    ( 52, 211, 153),   # teal
]


def _annotate(frame, tracked, show_labels, show_track_ids):
    out = frame.copy()
    for obj in tracked:
        det   = obj.detection
        x1, y1, x2, y2 = [int(v) for v in det.box_xyxy]
        color = _COLOURS[obj.track_id % len(_COLOURS)]
        bgr   = (color[2], color[1], color[0])

        # Filled semi-transparent box overlay
        overlay = out.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bgr, -1)
        cv2.addWeighted(overlay, 0.07, out, 0.93, 0, out)

        # Border with rounded feel (thick + thin for glow)
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 2)
        cv2.rectangle(out, (x1-1, y1-1), (x2+1, y2+1),
                      (bgr[0]//2, bgr[1]//2, bgr[2]//2), 1)

        # Label pill
        parts = []
        if show_labels:
            parts.append(f"{det.class_name} {det.confidence:.2f}")
        if show_track_ids:
            parts.append(f"#{obj.track_id}")
        label = "  ".join(parts)

        if label:
            font       = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.52
            thickness  = 1
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            pad = 5
            # Pill background
            cv2.rectangle(out,
                          (x1, y1 - th - pad*2 - baseline),
                          (x1 + tw + pad*2, y1),
                          bgr, -1)
            # Text
            cv2.putText(out, label,
                        (x1 + pad, y1 - pad - baseline),
                        font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        # Corner accent dots
        dot_r = 4
        for px, py in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
            cv2.circle(out, (px, py), dot_r, bgr, -1)

    return out


# ── Start / Stop controls ─────────────────────────────────────────────────────

ctrl_l, ctrl_r, ctrl_info = st.columns([1, 1, 4])

with ctrl_l:
    start = st.button(
        "▶  Start",
        disabled         = st.session_state.running,
        use_container_width = True,
        help             = "Begin video analysis",
    )

with ctrl_r:
    stop = st.button(
        "⏹  Stop",
        disabled         = not st.session_state.running,
        use_container_width = True,
        help             = "Stop and save session stats",
    )

with ctrl_info:
    if st.session_state.running:
        fn  = st.session_state.frame_num
        det = st.session_state.session_dets
        ids = st.session_state.session_ids
        st.markdown(
            f'<div style="display:flex;gap:24px;align-items:center;'
            f'padding:8px 0;color:#94a3b8;font-size:0.82rem;">'
            f'<span>🎞 Frame <b style="color:#a5b4fc">{fn}</b></span>'
            f'<span>🔍 Detections <b style="color:#a5b4fc">{det}</b></span>'
            f'<span>🔢 Unique IDs <b style="color:#a5b4fc">{ids}</b></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

# ── Handle button presses ─────────────────────────────────────────────────────

if start and not st.session_state.running:
    if settings["source_type"] == "file" and not settings["video_path"]:
        st.warning("⚠️ Please upload a video file in the sidebar first.")
    else:
        with st.spinner("Loading YOLOv8n on RTX 2050…"):
            ok = _load_pipeline(settings)
        if ok:
            if _open_capture(settings):
                st.session_state.running = True
                st.rerun()
            else:
                st.error("❌ Cannot open video source. Check your webcam or file.")

if stop and st.session_state.running:
    _release_capture()
    perf = st.session_state.performance
    if perf:
        avgs = perf.averages()
        key  = f"{settings['mode']}_stats"
        st.session_state[key] = {
            "avg_fps":          avgs.get("avg_fps", 0.0),
            "avg_inference_ms": avgs.get("avg_inference_ms", 0.0),
            "avg_cpu":          avgs.get("avg_cpu", 0.0),
        }
    st.session_state.running = False
    st.rerun()

# ── Main layout placeholders ──────────────────────────────────────────────────

metrics_ph = st.empty()

st.markdown(
    '<hr style="border-color:rgba(99,102,241,0.15); margin:4px 0 16px 0;">',
    unsafe_allow_html=True,
)

col_feed, col_right = st.columns([6, 4], gap="medium")

with col_feed:
    st.markdown(
        '<h3 style="margin-bottom:8px;">📹 Live Feed</h3>',
        unsafe_allow_html=True,
    )
    feed_ph = st.empty()

with col_right:
    st.markdown(
        '<h3 style="margin-bottom:8px;">🎯 Object Counts</h3>',
        unsafe_allow_html=True,
    )
    counts_ph = st.empty()

    st.markdown(
        '<h3 style="margin-bottom:8px; margin-top:16px;">🍩 Class Split</h3>',
        unsafe_allow_html=True,
    )
    pie_ph = st.empty()

st.markdown(
    '<hr style="border-color:rgba(99,102,241,0.15); margin:16px 0;">',
    unsafe_allow_html=True,
)

fps_chart_ph = st.empty()

st.markdown(
    '<hr style="border-color:rgba(99,102,241,0.15); margin:16px 0;">',
    unsafe_allow_html=True,
)

tab_hist, tab_perf, tab_comp = st.tabs(
    ["🗂️  Detection History", "📈  Performance", "⚖️  Comparison"]
)

with tab_hist:
    table_ph = st.empty()

with tab_perf:
    gauge_ph = st.empty()
    inf_ph   = st.empty()
    ram_ph   = st.empty()

with tab_comp:
    comp_ph  = st.empty()


# ── Idle UI ───────────────────────────────────────────────────────────────────

def _idle_ui():
    lp = st.session_state.last_perf
    if lp:
        with metrics_ph.container():
            render_metrics_row(lp, is_running=False)
    else:
        with metrics_ph.container():
            render_metrics_row({}, is_running=False)

    if st.session_state.last_frame is not None:
        render_annotated_feed(st.session_state.last_frame, feed_ph)
    else:
        with feed_ph.container():
            st.markdown(
                '<div style="background:linear-gradient(135deg,#0d1526,#111827);'
                'border:1px dashed rgba(99,102,241,0.3);border-radius:14px;'
                'display:flex;flex-direction:column;align-items:center;'
                'justify-content:center;height:320px;gap:12px;">'
                '<div style="font-size:3rem;">📷</div>'
                '<div style="color:#475569;font-size:0.95rem;font-weight:500;">'
                'Press <b style="color:#6366f1">▶ Start</b> to begin live analysis'
                '</div>'
                '<div style="color:#334155;font-size:0.78rem;">'
                'Configure your source in the sidebar'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    counts_ph.plotly_chart(
        bar_chart_counts(st.session_state.last_counts),
        use_container_width=True,
    )
    pie_ph.plotly_chart(
        class_pie_chart(st.session_state.last_counts),
        use_container_width=True,
    )
    fps_chart_ph.plotly_chart(
        fps_time_series(st.session_state.last_history),
        use_container_width=True,
    )

    with tab_perf:
        if lp:
            gauge_ph.plotly_chart(
                cpu_gpu_gauge(lp.get("cpu_percent", 0), lp.get("gpu_percent", 0)),
                use_container_width=True,
            )
            inf_ph.plotly_chart(
                inference_time_series(st.session_state.last_history),
                use_container_width=True,
            )
            ram_ph.plotly_chart(
                ram_gauge(lp.get("ram_used_gb", 0), lp.get("ram_total_gb", 8)),
                use_container_width=True,
            )

    with tab_comp:
        with comp_ph.container():
            render_comparison(
                st.session_state.baseline_stats,
                st.session_state.optimised_stats,
            )


# ── Single-frame processor ────────────────────────────────────────────────────

def _process_one_frame() -> bool:
    cap         = st.session_state.cap
    detector    = st.session_state.detector
    tracker     = st.session_state.tracker
    counter     = st.session_state.counter
    performance = st.session_state.performance
    fps_counter = st.session_state.fps_counter
    database    = st.session_state.database
    optimizer   = st.session_state.optimizer
    frame_num   = st.session_state.frame_num

    if cap is None or not cap.isOpened():
        st.session_state.running = False
        return False

    ret, frame = cap.read()
    if not ret:
        _release_capture()
        st.session_state.running = False
        return False

    # Frame-skip gate
    if not optimizer.should_process(frame_num):
        st.session_state.frame_num += 1
        return True

    # Pipeline
    small      = optimizer.resize(frame)
    detections = detector.detect(small)
    detections = optimizer.restore_boxes(detections, optimizer.scale)
    tracked    = tracker.update(detections)
    counter.update(tracked)

    # Perf
    fps = fps_counter.tick()
    performance.update_fps(fps)
    performance.update_inference_ms(detector.stats()["last_inference_ms"])
    latest = performance.sample()

    # Session counters
    st.session_state.session_dets += len(detections)
    st.session_state.session_ids   = counter.unique_id_count()

    # DB batch
    st.session_state.db_batch.append((frame_num, detections, tracked))
    if len(st.session_state.db_batch) >= 30:
        for fn, dets, trk in st.session_state.db_batch:
            try:
                database.insert(fn, dets, trk)
            except Exception:
                pass
        st.session_state.db_batch = []

    # Annotate
    annotated = _annotate(
        frame, tracked,
        settings["show_labels"],
        settings["show_track_ids"],
    )

    # Cache
    st.session_state.last_frame   = annotated
    st.session_state.last_counts  = counter.current_counts()
    st.session_state.last_perf    = latest
    st.session_state.last_history = performance.history()
    st.session_state.frame_num   += 1

    # ── Render ────────────────────────────────────────────────────────
    with metrics_ph.container():
        render_metrics_row(latest, is_running=True)

    render_annotated_feed(annotated, feed_ph)

    counts_ph.plotly_chart(
        bar_chart_counts(counter.current_counts()),
        use_container_width=True,
    )
    pie_ph.plotly_chart(
        class_pie_chart(counter.current_counts()),
        use_container_width=True,
    )
    fps_chart_ph.plotly_chart(
        fps_time_series(performance.history()),
        use_container_width=True,
    )

    if frame_num % 5 == 0:
        with tab_perf:
            gauge_ph.plotly_chart(
                cpu_gpu_gauge(
                    latest.get("cpu_percent", 0),
                    latest.get("gpu_percent", 0),
                ),
                use_container_width=True,
            )
            inf_ph.plotly_chart(
                inference_time_series(performance.history()),
                use_container_width=True,
            )
            ram_ph.plotly_chart(
                ram_gauge(
                    latest.get("ram_used_gb", 0),
                    latest.get("ram_total_gb", 8),
                ),
                use_container_width=True,
            )

    if frame_num % 10 == 0:
        with tab_hist:
            with table_ph.container():
                try:
                    records = database.query_recent(limit=settings["max_history_rows"])
                    render_detection_table(records, settings["max_history_rows"])
                except Exception:
                    pass

    # Progress bar for file sources
    total = st.session_state.total_frames
    if total > 0:
        st.progress(
            min(frame_num / total, 1.0),
            text=f"Frame {frame_num} / {total}",
        )

    with tab_comp:
        with comp_ph.container():
            render_comparison(
                st.session_state.baseline_stats,
                st.session_state.optimised_stats,
            )

    return True


# ── Main dispatch ─────────────────────────────────────────────────────────────

if st.session_state.running:
    try:
        keep_going = _process_one_frame()
    except Exception as exc:
        st.error(f"⚠️ Pipeline error: {exc}")
        _release_capture()
        st.session_state.running = False
        keep_going = False

    if keep_going:
        time.sleep(0.001)
        st.rerun()
    else:
        # Stream ended — summary
        perf    = st.session_state.performance
        counter = st.session_state.counter
        if perf and counter:
            st.markdown(
                '<hr style="border-color:rgba(99,102,241,0.2); margin:24px 0 16px 0;">',
                unsafe_allow_html=True,
            )
            with st.expander("📋  Session Summary", expanded=True):
                avgs   = perf.averages()
                totals = counter.total_counts()
                ca, cb, cc = st.columns(3)
                with ca:
                    st.markdown("**⚡ Performance**")
                    for k, v in avgs.items():
                        st.markdown(
                            f'<div style="color:#94a3b8;font-size:0.82rem;">'
                            f'{k.replace("_"," ").title()}: '
                            f'<b style="color:#a5b4fc">{round(v,2)}</b></div>',
                            unsafe_allow_html=True,
                        )
                with cb:
                    st.markdown("**🎯 Object Counts**")
                    for cls, cnt in totals.items():
                        st.markdown(
                            f'<div style="color:#94a3b8;font-size:0.82rem;">'
                            f'{cls}: <b style="color:#a5b4fc">{cnt}</b></div>',
                            unsafe_allow_html=True,
                        )
                with cc:
                    st.markdown("**🔢 Tracking**")
                    st.markdown(
                        f'<div style="color:#94a3b8;font-size:0.82rem;">'
                        f'Unique IDs: <b style="color:#a5b4fc">'
                        f'{counter.unique_id_count()}</b></div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div style="color:#94a3b8;font-size:0.82rem;">'
                        f'Total detections: <b style="color:#a5b4fc">'
                        f'{st.session_state.session_dets}</b></div>',
                        unsafe_allow_html=True,
                    )
else:
    _idle_ui()
