"""
core/optimizer.py — Frame processing optimisation.

Provides FrameOptimizer, which controls two knobs that trade inference
quality for speed:

    frame_skip   Process every Nth frame; skip the rest.
    scale        Downscale frames before inference, then map boxes back.

Two built-in modes are defined in config:

    "baseline"   frame_skip=FRAME_SKIP_BASELINE, scale=SCALE_BASELINE
    "optimised"  frame_skip=FRAME_SKIP_OPTIMISED, scale=SCALE_OPTIMISED

Usage
-----
    from core.optimizer import FrameOptimizer

    opt = FrameOptimizer("optimised")

    for i, frame in enumerate(frames):
        if not opt.should_process(i):
            continue
        small       = opt.resize(frame)
        detections  = detector.detect(small)
        detections  = opt.restore_boxes(detections, opt.scale)
        # detections now have coordinates in the original resolution
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
import cv2
import numpy as np
from core.detector import Detection


# ─── FrameOptimizer ───────────────────────────────────────────────────────────

class FrameOptimizer:
    """
    Runtime frame-processing optimiser.

    Parameters
    ----------
    mode : str
        "baseline"  — full resolution, every frame (no optimisation).
        "optimised" — reduced resolution and frame skipping.
    """

    _VALID_MODES = ("baseline", "optimised")

    def __init__(self, mode: str = "optimised") -> None:
        self._frames_seen:      int = 0
        self._frames_processed: int = 0

        # Defaults in case set_mode triggers a lookup before attrs exist
        self.frame_skip: int   = 1
        self.scale:      float = 1.0

        self.set_mode(mode)

    # ------------------------------------------------------------------ #
    #  Mode management
    # ------------------------------------------------------------------ #

    @property
    def mode(self) -> str:
        """Active optimisation mode ("baseline" or "optimised")."""
        return self._mode

    def set_mode(self, mode: str) -> None:
        """
        Switch modes at runtime.

        Parameters
        ----------
        mode : str
            "baseline" or "optimised".

        Raises
        ------
        ValueError
            If an unrecognised mode string is provided.
        """
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"Unknown mode {mode!r}. Choose from {self._VALID_MODES}."
            )
        self._mode = mode
        if mode == "baseline":
            self.frame_skip = config.FRAME_SKIP_BASELINE
            self.scale      = config.SCALE_BASELINE
        else:  # "optimised"
            self.frame_skip = config.FRAME_SKIP_OPTIMISED
            self.scale      = config.SCALE_OPTIMISED

    # ------------------------------------------------------------------ #
    #  Frame gating
    # ------------------------------------------------------------------ #

    def should_process(self, frame_number: int) -> bool:
        """
        Decide whether this frame should be sent for inference.

        A frame is processed when ``frame_number % frame_skip == 0``.
        With frame_skip=1 every frame is processed; with frame_skip=2
        every second frame is processed.

        The method also updates internal counters (frames_seen,
        frames_processed, frames_skipped).

        Parameters
        ----------
        frame_number : int
            Zero-based index of the frame in the current stream.

        Returns
        -------
        bool
        """
        self._frames_seen += 1
        process = (frame_number % self.frame_skip) == 0
        if process:
            self._frames_processed += 1
        return process

    # ------------------------------------------------------------------ #
    #  Resolution scaling
    # ------------------------------------------------------------------ #

    def resize(self, frame: np.ndarray) -> np.ndarray:
        """
        Downscale *frame* by the active scale factor.

        When scale == 1.0 the original array is returned unchanged (no copy).

        Parameters
        ----------
        frame : np.ndarray
            BGR image as returned by OpenCV.

        Returns
        -------
        np.ndarray
            Resized frame (or the original when scale == 1.0).
        """
        if self.scale == 1.0:
            return frame

        h, w = frame.shape[:2]
        new_w = max(1, int(w * self.scale))
        new_h = max(1, int(h * self.scale))
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def restore_boxes(self, detections: list[Detection], scale: float) -> list[Detection]:
        """
        Map bounding-box coordinates back to the original (pre-resize) resolution.

        Each coordinate in box_xyxy is divided by *scale*.  When scale == 1.0
        the detections list is returned as-is.

        Parameters
        ----------
        detections : list[Detection]
            Detections whose boxes are in the *scaled* coordinate space.
        scale : float
            The scale factor that was applied before inference.

        Returns
        -------
        list[Detection]
            New Detection objects with box_xyxy in the original resolution.
            The input list is not mutated.
        """
        if scale == 1.0:
            return detections

        inv = 1.0 / scale
        restored: list[Detection] = []
        for det in detections:
            x1, y1, x2, y2 = det.box_xyxy
            restored.append(
                Detection(
                    box_xyxy   = [x1 * inv, y1 * inv, x2 * inv, y2 * inv],
                    confidence = det.confidence,
                    class_id   = det.class_id,
                    class_name = det.class_name,
                )
            )
        return restored

    # ------------------------------------------------------------------ #
    #  Statistics
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        """
        Return a snapshot of optimiser activity.

        Keys
        ----
        mode, frame_skip, scale,
        frames_seen, frames_processed, frames_skipped, skip_ratio
        """
        skipped   = self._frames_seen - self._frames_processed
        skip_ratio = (
            skipped / self._frames_seen if self._frames_seen > 0 else 0.0
        )
        return {
            "mode":             self._mode,
            "frame_skip":       self.frame_skip,
            "scale":            self.scale,
            "frames_seen":      self._frames_seen,
            "frames_processed": self._frames_processed,
            "frames_skipped":   skipped,
            "skip_ratio":       round(skip_ratio, 4),
        }

    # ------------------------------------------------------------------ #
    #  Dunder
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        return (
            f"FrameOptimizer("
            f"mode={self._mode!r}, "
            f"frame_skip={self.frame_skip}, "
            f"scale={self.scale})"
        )
