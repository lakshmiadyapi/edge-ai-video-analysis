"""
tests/test_counter.py — Pytest suite for analytics/counter.py

Covers:
  - Empty update returns empty counts
  - Single class counted correctly
  - Multiple classes counted
  - unique_ids() tracks all IDs
  - unique_id_count() returns correct int
  - history() length bounded by history_size
  - history() entries are copies (not references)
  - reset() clears all state
  - summary() contains required keys and correct values
  - cumulative total_counts grows over multiple frames
  - current_counts() reflects only the latest frame
  - frames_processed counter increments correctly
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from analytics.counter import ObjectCounter
from core.detector import Detection
from core.tracker import TrackedObject


# ─── Helpers ─────────────────────────────────────────────────────────────────

def make_tracked(class_name: str, track_id: int, class_id: int = 0) -> TrackedObject:
    det = Detection(
        box_xyxy=[10.0, 20.0, 110.0, 220.0],
        confidence=0.85,
        class_id=class_id,
        class_name=class_name,
    )
    return TrackedObject(track_id=track_id, detection=det, age=1, hits=1)


# ─── 1. Empty update ─────────────────────────────────────────────────────────

class TestEmptyUpdate:
    def test_empty_update_current_counts_empty(self) -> None:
        counter = ObjectCounter()
        counter.update([])
        assert counter.current_counts() == {}

    def test_empty_update_total_counts_empty(self) -> None:
        counter = ObjectCounter()
        counter.update([])
        assert counter.total_counts() == {}

    def test_empty_update_unique_ids_empty(self) -> None:
        counter = ObjectCounter()
        counter.update([])
        assert counter.unique_ids() == set()

    def test_empty_update_still_adds_to_history(self) -> None:
        counter = ObjectCounter()
        counter.update([])
        assert len(counter.history()) == 1
        assert counter.history()[0] == {}

    def test_no_update_means_no_history(self) -> None:
        counter = ObjectCounter()
        assert counter.history() == []


# ─── 2. Single class ─────────────────────────────────────────────────────────

class TestSingleClass:
    def test_one_object_counted(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        assert counter.current_counts() == {"person": 1}

    def test_two_objects_same_class(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1), make_tracked("person", 2)])
        assert counter.current_counts() == {"person": 2}

    def test_total_counts_accumulates(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.update([make_tracked("person", 2)])
        assert counter.total_counts()["person"] == 2


# ─── 3. Multiple classes ─────────────────────────────────────────────────────

class TestMultipleClasses:
    def test_counts_multiple_classes_in_one_frame(self) -> None:
        counter = ObjectCounter()
        counter.update([
            make_tracked("person", 1),
            make_tracked("car", 2, class_id=2),
            make_tracked("car", 3, class_id=2),
        ])
        counts = counter.current_counts()
        assert counts["person"] == 1
        assert counts["car"] == 2

    def test_total_counts_covers_all_classes(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.update([make_tracked("car", 2, class_id=2)])
        totals = counter.total_counts()
        assert totals["person"] == 1
        assert totals["car"] == 1

    def test_current_counts_only_last_frame(self) -> None:
        """current_counts() must NOT include classes absent from last frame."""
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.update([make_tracked("car", 2, class_id=2)])
        current = counter.current_counts()
        assert "person" not in current
        assert current.get("car") == 1


# ─── 4. unique_ids() and unique_id_count() ───────────────────────────────────

class TestUniqueIds:
    def test_single_id_tracked(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 42)])
        assert 42 in counter.unique_ids()

    def test_multiple_ids_across_frames(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1), make_tracked("car", 2, class_id=2)])
        counter.update([make_tracked("person", 3)])
        assert counter.unique_ids() == {1, 2, 3}

    def test_same_id_across_frames_not_double_counted(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.update([make_tracked("person", 1)])
        assert counter.unique_id_count() == 1

    def test_unique_id_count_correct(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 10), make_tracked("car", 20, class_id=2)])
        assert counter.unique_id_count() == 2


# ─── 5. history() ────────────────────────────────────────────────────────────

class TestHistory:
    def test_history_length_grows_with_frames(self) -> None:
        counter = ObjectCounter(history_size=10)
        for i in range(5):
            counter.update([make_tracked("person", i)])
        assert len(counter.history()) == 5

    def test_history_bounded_by_history_size(self) -> None:
        counter = ObjectCounter(history_size=3)
        for i in range(10):
            counter.update([make_tracked("person", i)])
        assert len(counter.history()) == 3

    def test_history_contains_correct_counts(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1), make_tracked("person", 2)])
        counter.update([make_tracked("car", 3, class_id=2)])
        h = counter.history()
        assert h[0] == {"person": 2}
        assert h[1] == {"car": 1}

    def test_history_entries_are_independent_copies(self) -> None:
        """Mutating a returned history entry must not affect the stored state."""
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        h = counter.history()
        h[0]["person"] = 999
        # The stored history should still show 1
        assert counter.history()[0]["person"] == 1


# ─── 6. reset() ──────────────────────────────────────────────────────────────

class TestReset:
    def test_reset_clears_current_counts(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.reset()
        assert counter.current_counts() == {}

    def test_reset_clears_total_counts(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.reset()
        assert counter.total_counts() == {}

    def test_reset_clears_unique_ids(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.reset()
        assert counter.unique_ids() == set()

    def test_reset_clears_history(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.reset()
        assert counter.history() == []

    def test_counter_usable_after_reset(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.reset()
        counter.update([make_tracked("car", 2, class_id=2)])
        assert counter.current_counts() == {"car": 1}


# ─── 7. summary() ────────────────────────────────────────────────────────────

class TestSummary:
    REQUIRED_KEYS = {"current_counts", "total_counts", "unique_ids_seen", "frames_processed"}

    def test_summary_has_required_keys(self) -> None:
        counter = ObjectCounter()
        s = counter.summary()
        assert self.REQUIRED_KEYS.issubset(s.keys())

    def test_summary_current_counts_correct(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        s = counter.summary()
        assert s["current_counts"] == {"person": 1}

    def test_summary_total_counts_correct(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1)])
        counter.update([make_tracked("person", 1)])
        s = counter.summary()
        assert s["total_counts"]["person"] == 2

    def test_summary_unique_ids_seen_correct(self) -> None:
        counter = ObjectCounter()
        counter.update([make_tracked("person", 1), make_tracked("car", 2, class_id=2)])
        s = counter.summary()
        assert s["unique_ids_seen"] == 2

    def test_summary_frames_processed_correct(self) -> None:
        counter = ObjectCounter()
        counter.update([])
        counter.update([make_tracked("person", 1)])
        s = counter.summary()
        assert s["frames_processed"] == 2
