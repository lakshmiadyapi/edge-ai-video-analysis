"""
analytics/performance.py — Real-time system metrics collector.

Provides two classes:

    FPSCounter
        Tracks per-frame timestamps in a rolling window and reports live FPS.

    PerformanceMonitor
        Samples CPU, RAM, GPU, FPS and inference latency into a fixed-size
        rolling history.  Consumers call sample() on each frame and query
        latest() / averages() for display or logging.

Usage
-----
    from analytics.performance import PerformanceMonitor, FPSCounter

    fps_counter = FPSCounter()
    monitor     = PerformanceMonitor()

    # In your capture loop:
    fps = fps_counter.tick()
    monitor.update_fps(fps)
    monitor.update_inference_ms(detector_ms)
    monitor.sample()

    print(monitor.latest())
    print(monitor.averages())
"""

from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: F401 — ensures project root on path; config values used by other modules


# ─── FPSCounter ────────────────────────────────────────────────────────────────

class FPSCounter:
    """
    Rolling-window FPS estimator.

    Records the wall-clock timestamp of each call to tick() and derives
    frames-per-second from the spread between the oldest and newest
    timestamps in the window.

    Parameters
    ----------
    window : int
        Number of recent frame timestamps to keep.  Larger windows give
        smoother readings; smaller windows react faster to changes.
    """

    def __init__(self, window: int = 30) -> None:
        self._window: int = window
        self._timestamps: Deque[float] = deque(maxlen=window)

    # ------------------------------------------------------------------ #

    def tick(self) -> float:
        """
        Record the current timestamp for this frame.

        Returns
        -------
        float
            Current FPS calculated from the rolling window.
        """
        self._timestamps.append(time.perf_counter())
        return self.fps()

    def fps(self) -> float:
        """
        Return current FPS.

        Returns 0.0 when fewer than two timestamps have been recorded.
        """
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Clear all recorded timestamps."""
        self._timestamps.clear()

    def __repr__(self) -> str:
        return f"FPSCounter(window={self._window}, fps={self.fps():.1f})"


# ─── PerformanceMonitor ────────────────────────────────────────────────────────

class PerformanceMonitor:
    """
    Periodic system-metric sampler with a fixed-size rolling history.

    Call sample() once per frame (or at whatever cadence you like).
    Set the FPS and inference values beforehand via update_fps() and
    update_inference_ms() so they appear in the snapshot.

    Parameters
    ----------
    history_size : int
        Maximum number of samples to retain.  Older entries are
        dropped automatically as new ones arrive.
    """

    def __init__(self, history_size: int = 60) -> None:
        self._history_size = history_size
        self._history: Deque[dict] = deque(maxlen=history_size)

        # Values set by the caller between samples
        self._current_fps: float = 0.0
        self._current_inference_ms: float = 0.0

        # Lazy-import heavy libraries so the module loads even if they are absent
        self._psutil  = None
        self._GPUtil  = None
        self._import_deps()

    # ------------------------------------------------------------------ #
    #  Dependency loading
    # ------------------------------------------------------------------ #

    def _import_deps(self) -> None:
        """Import psutil and GPUtil once; store None if not installed."""
        try:
            import psutil as _psutil
            self._psutil = _psutil
        except ImportError:
            self._psutil = None

        try:
            import GPUtil as _GPUtil
            self._GPUtil = _GPUtil
        except ImportError:
            self._GPUtil = None

    # ------------------------------------------------------------------ #
    #  Setters
    # ------------------------------------------------------------------ #

    def update_fps(self, fps: float) -> None:
        """Set the FPS value that will be recorded in the next sample()."""
        self._current_fps = float(fps)

    def update_inference_ms(self, ms: float) -> None:
        """Set the inference latency (ms) for the next sample()."""
        self._current_inference_ms = float(ms)

    # ------------------------------------------------------------------ #
    #  Sampling
    # ------------------------------------------------------------------ #

    def sample(self) -> dict:
        """
        Capture one reading of all metrics and append it to the history.

        Metrics collected
        -----------------
        timestamp        : wall time (seconds since epoch)
        fps              : value set by update_fps()
        cpu_percent      : system-wide CPU utilisation (0–100)
        ram_used_gb      : RAM currently in use
        ram_total_gb     : total installed RAM
        gpu_percent      : GPU compute load (0–100); 0 if no GPU
        gpu_mem_used_gb  : GPU memory in use; 0 if no GPU
        gpu_mem_total_gb : total GPU memory; 0 if no GPU
        inference_ms     : value set by update_inference_ms()

        Returns
        -------
        dict
            The snapshot that was just appended.
        """
        # --- CPU / RAM ---------------------------------------------------
        if self._psutil is not None:
            cpu_percent = self._psutil.cpu_percent(interval=None)
            ram         = self._psutil.virtual_memory()
            ram_used_gb  = ram.used  / 1024 ** 3
            ram_total_gb = ram.total / 1024 ** 3
        else:
            cpu_percent  = 0.0
            ram_used_gb  = 0.0
            ram_total_gb = 0.0

        # --- GPU ---------------------------------------------------------
        if self._GPUtil is not None:
            gpus = self._GPUtil.getGPUs()
            if gpus:
                gpu              = gpus[0]
                gpu_percent      = gpu.load * 100
                gpu_mem_used_gb  = gpu.memoryUsed  / 1024
                gpu_mem_total_gb = gpu.memoryTotal / 1024
            else:
                gpu_percent      = 0.0
                gpu_mem_used_gb  = 0.0
                gpu_mem_total_gb = 0.0
        else:
            gpu_percent      = 0.0
            gpu_mem_used_gb  = 0.0
            gpu_mem_total_gb = 0.0

        snapshot = {
            "timestamp":        time.time(),
            "fps":              self._current_fps,
            "cpu_percent":      cpu_percent,
            "ram_used_gb":      round(ram_used_gb,  3),
            "ram_total_gb":     round(ram_total_gb, 3),
            "gpu_percent":      gpu_percent,
            "gpu_mem_used_gb":  round(gpu_mem_used_gb,  3),
            "gpu_mem_total_gb": round(gpu_mem_total_gb, 3),
            "inference_ms":     self._current_inference_ms,
        }

        self._history.append(snapshot)
        return snapshot

    # ------------------------------------------------------------------ #
    #  Queries
    # ------------------------------------------------------------------ #

    def latest(self) -> dict:
        """
        Return the most recent sample.

        Returns an empty dict if no samples have been taken yet.
        """
        if not self._history:
            return {}
        return dict(self._history[-1])

    def history(self) -> list[dict]:
        """Return all samples in the rolling window (oldest first)."""
        return list(self._history)

    def averages(self) -> dict:
        """
        Return averages across the current rolling window.

        Keys
        ----
        avg_fps, avg_cpu, avg_ram_gb, avg_gpu, avg_inference_ms

        Returns all zeros if the history is empty.
        """
        if not self._history:
            return {
                "avg_fps":          0.0,
                "avg_cpu":          0.0,
                "avg_ram_gb":       0.0,
                "avg_gpu":          0.0,
                "avg_inference_ms": 0.0,
            }

        n = len(self._history)
        return {
            "avg_fps":          sum(s["fps"]          for s in self._history) / n,
            "avg_cpu":          sum(s["cpu_percent"]  for s in self._history) / n,
            "avg_ram_gb":       sum(s["ram_used_gb"]  for s in self._history) / n,
            "avg_gpu":          sum(s["gpu_percent"]  for s in self._history) / n,
            "avg_inference_ms": sum(s["inference_ms"] for s in self._history) / n,
        }

    def reset(self) -> None:
        """Clear the rolling history and reset FPS / inference counters."""
        self._history.clear()
        self._current_fps          = 0.0
        self._current_inference_ms = 0.0

    # ------------------------------------------------------------------ #
    #  Dunder
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._history)

    def __repr__(self) -> str:
        return (
            f"PerformanceMonitor("
            f"history_size={self._history_size}, "
            f"samples={len(self._history)})"
        )
