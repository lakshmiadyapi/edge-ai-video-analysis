"""
analytics/counter.py — Per-class object counting with rolling history.

Tracks how many objects of each class appear in each frame, maintains a
cumulative total across all processed frames, remembers every unique
track_id seen, and keeps a rolling window of per-frame counts for
time-series charts.

Usage
-----
    from analytics.counter import ObjectCounter

    counter = ObjectCounter()
    counter.update(tracked_objects)   # call once per frame
    print(counter.current_counts())   # {"person": 2, "car": 1}
    print(counter.total_counts())     # cumulative across all frames
    print(counter.unique_id_count())  # distinct track IDs ever seen
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Deque

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from core.tracker import TrackedObject


class ObjectCounter:
    """
    Accumulates per-class counts from a stream of tracked objects.

    Parameters
    ----------
    history_size : int
        Maximum number of per-frame count dicts to retain in the rolling
        history window.  Defaults to ``config.CHART_HISTORY_FRAMES``.
    """

    def __init__(self, history_size: int = config.CHART_HISTORY_FRAMES) -> None:
        self._history_size: int = history_size

        # Count dict for the most recently processed frame
        self._current_counts: dict[str, int] = {}

        # Cumulative counts across all frames
        self._total_counts: dict[str, int] = {}

        # All track IDs ever seen
        self._unique_ids: set[int] = set()

        # Rolling history of per-frame count dicts
        self._history: Deque[dict[str, int]] = deque(maxlen=history_size)

        # Number of frames processed since last reset
        self._frames_processed: int = 0

    # ------------------------------------------------------------------ #
    #  Update
    # ------------------------------------------------------------------ #

    def update(self, tracked_objects: list[TrackedObject]) -> None:
        """
        Process one frame's tracked objects.

        Counts how many objects of each class appear, adds to cumulative
        totals, registers any new track IDs, and appends the frame's
        counts to the history window.

        Parameters
        ----------
        tracked_objects : list of TrackedObject
            Output of ``Tracker.update()`` for the current frame.
        """
        frame_counts: dict[str, int] = {}

        for obj in tracked_objects:
            cls = obj.detection.class_name
            frame_counts[cls] = frame_counts.get(cls, 0) + 1
            self._total_counts[cls] = self._total_counts.get(cls, 0) + 1
            self._unique_ids.add(obj.track_id)

        self._current_counts = frame_counts
        self._history.append(dict(frame_counts))  # store a copy
        self._frames_processed += 1

    # ------------------------------------------------------------------ #
    #  Accessors
    # ------------------------------------------------------------------ #

    def current_counts(self) -> dict[str, int]:
        """Return class → count for the most recently processed frame."""
        return dict(self._current_counts)

    def total_counts(self) -> dict[str, int]:
        """Return class → cumulative count across all frames since last reset."""
        return dict(self._total_counts)

    def unique_ids(self) -> set[int]:
        """Return the set of all track_ids ever seen since last reset."""
        return set(self._unique_ids)

    def unique_id_count(self) -> int:
        """Return the number of distinct track IDs ever seen."""
        return len(self._unique_ids)

    def history(self) -> list[dict[str, int]]:
        """
        Return the rolling window of per-frame count dicts.

        The list contains at most *history_size* entries, oldest first.
        Each entry is a fresh copy so callers cannot mutate stored state.
        """
        return [dict(frame) for frame in self._history]

    # ------------------------------------------------------------------ #
    #  Maintenance
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Clear all accumulated state (counts, IDs, history)."""
        self._current_counts = {}
        self._total_counts = {}
        self._unique_ids = set()
        self._history.clear()
        self._frames_processed = 0

    def summary(self) -> dict:
        """
        Return a snapshot of the counter's current state.

        Keys
        ----
        current_counts    : counts from the last frame
        total_counts      : cumulative counts across all frames
        unique_ids_seen   : number of distinct track IDs
        frames_processed  : number of frames processed since last reset
        """
        return {
            "current_counts":   self.current_counts(),
            "total_counts":     self.total_counts(),
            "unique_ids_seen":  self.unique_id_count(),
            "frames_processed": self._frames_processed,
        }
