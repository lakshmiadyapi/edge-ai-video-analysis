"""
core/tracker.py — ByteTrack multi-object tracker.

Implements the ByteTrack algorithm (Zhang et al., 2022) using:
  - Kalman filter per track  (filterpy)
  - Hungarian / LAPJV assignment  (lapx / scipy)

Accepts list[Detection] from core/detector.py and returns list[TrackedObject],
each carrying the original Detection plus a stable integer track_id.

Usage
-----
    from core.tracker import Tracker, TrackedObject

    tracker = Tracker()

    # Per frame:
    tracked = tracker.update(detections)
    for obj in tracked:
        print(obj.track_id, obj.detection.class_name, obj.detection.box_xyxy)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.detector import Detection
import config

logger = logging.getLogger(__name__)


# ─── Public result type ───────────────────────────────────────────────────────

@dataclass
class TrackedObject:
    """
    A detection that has been assigned a persistent track ID.

    Attributes
    ----------
    track_id  : unique integer, stable across frames while the object is visible
    detection : the Detection from this frame paired to this track
    age       : how many frames this track has existed
    hits      : consecutive frames with a matched detection
    """
    track_id:  int
    detection: Detection
    age:       int = 0
    hits:      int = 0

    def __repr__(self) -> str:
        return (
            f"TrackedObject(id={self.track_id}, "
            f"class={self.detection.class_name!r}, "
            f"conf={self.detection.confidence:.2f})"
        )


# ─── Internal Kalman track ────────────────────────────────────────────────────

class _KalmanTrack:
    """
    Single track maintained by a constant-velocity Kalman filter.

    State vector: [cx, cy, area, aspect_ratio, vx, vy, v_area, v_ar]
    where (cx, cy) = box centre, area = w*h, aspect_ratio = w/h.
    """

    _id_counter: int = 0

    # Kalman filter matrices (shared across instances)
    _F = np.array([          # state transition
        [1, 0, 0, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 1],
    ], dtype=float)

    _H = np.array([          # measurement matrix (we observe cx,cy,area,ar)
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
    ], dtype=float)

    def __init__(self, detection: Detection) -> None:
        _KalmanTrack._id_counter += 1
        self.track_id = _KalmanTrack._id_counter

        # State: [cx, cy, area, ar, vx, vy, v_area, v_ar]
        cx, cy, area, ar = self._det_to_state(detection)
        self._x = np.array(
            [cx, cy, area, ar, 0.0, 0.0, 0.0, 0.0], dtype=float
        )

        # Error covariance
        self._P = np.eye(8, dtype=float) * 10.0
        self._P[4:, 4:] *= 1000.0   # high velocity uncertainty at start

        # Noise matrices
        self._Q = np.eye(8, dtype=float)   # process noise
        self._Q[4:, 4:] *= 0.01

        self._R = np.eye(4, dtype=float) * 1.0  # measurement noise

        self.hits       = 1
        self.age        = 1
        self.time_since_update = 0
        self.detection  = detection

    # ---- Kalman predict ----

    def predict(self) -> None:
        """Advance state one step."""
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        self.age += 1
        self.time_since_update += 1

    # ---- Kalman update ----

    def update(self, detection: Detection) -> None:
        """Correct state with a new measurement."""
        z = np.array(self._det_to_state(detection), dtype=float)

        S = self._H @ self._P @ self._H.T + self._R          # innovation cov
        K = self._P @ self._H.T @ np.linalg.inv(S)           # Kalman gain

        y = z - self._H @ self._x                            # innovation
        self._x = self._x + K @ y
        self._P = (np.eye(8) - K @ self._H) @ self._P

        self.time_since_update = 0
        self.hits += 1
        self.detection = detection

    # ---- Convert to/from box ----

    @staticmethod
    def _det_to_state(det: Detection):
        x1, y1, x2, y2 = det.box_xyxy
        w  = max(x2 - x1, 1.0)
        h  = max(y2 - y1, 1.0)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        area = w * h
        ar   = w / h
        return cx, cy, area, ar

    def predicted_box_xyxy(self) -> list[float]:
        """Return current state estimate as [x1, y1, x2, y2]."""
        cx, cy, area, ar = self._x[:4]
        area = max(area, 1.0)
        ar   = max(ar,   0.1)
        w = np.sqrt(area * ar)
        h = area / w
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


# ─── IoU helpers ─────────────────────────────────────────────────────────────

def _iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Compute IoU between every pair of boxes.

    boxes_a : (N, 4)  [x1, y1, x2, y2]
    boxes_b : (M, 4)
    Returns  : (N, M) IoU matrix
    """
    ax1, ay1, ax2, ay2 = (boxes_a[:, i] for i in range(4))
    bx1, by1, bx2, by2 = (boxes_b[:, i] for i in range(4))

    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])

    inter_w = np.maximum(inter_x2 - inter_x1, 0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0)
    inter   = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union   = area_a[:, None] + area_b[None, :] - inter

    return np.where(union > 0, inter / union, 0.0)


def _linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """
    Solve the linear assignment problem.
    Returns array of shape (K, 2): matched [row, col] pairs.
    """
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return np.stack([row_ind, col_ind], axis=1)


# ─── Tracker ─────────────────────────────────────────────────────────────────

class Tracker:
    """
    ByteTrack-style multi-object tracker.

    Two-stage matching:
      1. High-confidence detections matched to existing tracks by IoU.
      2. Low-confidence detections matched to unmatched tracks (second chance).

    Parameters
    ----------
    track_buffer     : frames to keep a lost track alive
    min_box_area     : pixel² — detections smaller than this are ignored
    high_conf        : confidence threshold for stage-1 matching
    low_conf         : minimum confidence accepted for stage-2 matching
    iou_threshold    : minimum IoU to accept a match
    min_hits         : frames a new track needs before it is reported
    """

    def __init__(
        self,
        track_buffer:   int   = config.TRACK_BUFFER,
        min_box_area:   float = config.MIN_BOX_AREA,
        high_conf:      float = 0.60,
        low_conf:       float = config.CONFIDENCE_THRESHOLD,
        iou_threshold:  float = 0.30,
        min_hits:       int   = 2,
    ) -> None:
        self.track_buffer  = track_buffer
        self.min_box_area  = min_box_area
        self.high_conf     = high_conf
        self.low_conf      = low_conf
        self.iou_threshold = iou_threshold
        self.min_hits      = min_hits

        self._tracks: list[_KalmanTrack] = []
        self._frame_count = 0

        # Reset the class-level ID counter so tests are reproducible
        _KalmanTrack._id_counter = 0

    # ------------------------------------------------------------------ #
    #  Main update — called once per frame
    # ------------------------------------------------------------------ #

    def update(self, detections: list[Detection]) -> list[TrackedObject]:
        """
        Process one frame's detections and return tracked objects.

        Parameters
        ----------
        detections : list[Detection]
            Output of Detector.detect() for this frame.

        Returns
        -------
        list[TrackedObject]
            One entry per detection that was matched or initialised as a
            confirmed track (age >= min_hits).
        """
        self._frame_count += 1

        # ── 0. Filter out tiny boxes ────────────────────────────────────
        detections = [d for d in detections if d.area >= self.min_box_area]

        # ── 1. Predict all existing tracks one step forward ─────────────
        for t in self._tracks:
            t.predict()

        # ── 2. Split detections into high / low confidence ──────────────
        high_dets = [d for d in detections if d.confidence >= self.high_conf]
        low_dets  = [d for d in detections
                     if self.low_conf <= d.confidence < self.high_conf]

        # ── 3. Stage-1: match high-conf dets to all tracks ──────────────
        matched_track_ids, unmatched_high, unmatched_tracks = \
            self._match(high_dets, self._tracks)

        # Update matched tracks
        for t_idx, d_idx in matched_track_ids:
            self._tracks[t_idx].update(high_dets[d_idx])

        # ── 4. Stage-2: match low-conf dets to unmatched tracks ─────────
        remaining_tracks = [self._tracks[i] for i in unmatched_tracks]
        matched2, _, still_unmatched = self._match(low_dets, remaining_tracks)

        for t_idx, d_idx in matched2:
            remaining_tracks[t_idx].update(low_dets[d_idx])

        # ── 5. Initialise new tracks for unmatched high-conf detections ──
        for d_idx in unmatched_high:
            self._tracks.append(_KalmanTrack(high_dets[d_idx]))

        # ── 6. Remove stale tracks ───────────────────────────────────────
        self._tracks = [
            t for t in self._tracks
            if t.time_since_update <= self.track_buffer
        ]

        # ── 7. Collect confirmed tracks ─────────────────────────────────
        output: list[TrackedObject] = []
        for t in self._tracks:
            if t.hits >= self.min_hits or self._frame_count <= self.min_hits:
                output.append(TrackedObject(
                    track_id  = t.track_id,
                    detection = t.detection,
                    age       = t.age,
                    hits      = t.hits,
                ))

        logger.debug(
            "frame=%d  dets=%d  tracks=%d  output=%d",
            self._frame_count, len(detections), len(self._tracks), len(output),
        )
        return output

    # ------------------------------------------------------------------ #
    #  Matching helpers
    # ------------------------------------------------------------------ #

    def _match(
        self,
        dets:   list[Detection],
        tracks: list[_KalmanTrack],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """
        Match detections to tracks by IoU cost matrix.

        Returns
        -------
        matched       : list of (track_index, det_index)
        unmatched_det : detection indices with no match
        unmatched_trk : track indices with no match
        """
        if not dets or not tracks:
            return [], list(range(len(dets))), list(range(len(tracks)))

        pred_boxes = np.array(
            [t.predicted_box_xyxy() for t in tracks], dtype=float
        )
        det_boxes = np.array(
            [d.box_xyxy for d in dets], dtype=float
        )

        iou_matrix = _iou_batch(pred_boxes, det_boxes)   # (T, D)
        cost_matrix = 1.0 - iou_matrix                   # minimise cost

        # Solve assignment
        pairs = _linear_assignment(cost_matrix)

        matched, unmatched_det, unmatched_trk = [], [], []

        matched_d = set()
        matched_t = set()

        for t_idx, d_idx in pairs:
            if iou_matrix[t_idx, d_idx] >= self.iou_threshold:
                matched.append((t_idx, d_idx))
                matched_t.add(t_idx)
                matched_d.add(d_idx)

        unmatched_det = [i for i in range(len(dets))   if i not in matched_d]
        unmatched_trk = [i for i in range(len(tracks)) if i not in matched_t]

        return matched, unmatched_det, unmatched_trk

    # ------------------------------------------------------------------ #
    #  Utilities
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Clear all tracks and reset frame counter."""
        self._tracks.clear()
        self._frame_count = 0
        _KalmanTrack._id_counter = 0

    def active_track_count(self) -> int:
        """Number of tracks currently alive."""
        return len(self._tracks)

    def stats(self) -> dict:
        return {
            "frame_count":        self._frame_count,
            "active_tracks":      self.active_track_count(),
            "total_ids_assigned": _KalmanTrack._id_counter,
        }

    def __repr__(self) -> str:
        return (
            f"Tracker(active={self.active_track_count()}, "
            f"frames={self._frame_count})"
        )
