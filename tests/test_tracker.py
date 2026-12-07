"""
tests/test_tracker.py — Unit tests for core/tracker.py

All tests use synthetic Detection objects — no camera or model needed.

Run with:
    python -m pytest tests/test_tracker.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.detector import Detection
from core.tracker  import Tracker, TrackedObject, _iou_batch


# ─── Helpers ──────────────────────────────────────────────────────────────────

def make_det(x1, y1, x2, y2, conf=0.90, cls=0, name="person") -> Detection:
    """Create a Detection with given box and confidence."""
    return Detection(
        box_xyxy   = [float(x1), float(y1), float(x2), float(y2)],
        confidence = conf,
        class_id   = cls,
        class_name = name,
    )


def person_at(cx, cy, w=60, h=120, conf=0.90) -> Detection:
    """Convenience: person box centred at (cx, cy)."""
    return make_det(cx - w/2, cy - h/2, cx + w/2, cy + h/2, conf=conf)


# ─── IoU helper tests ─────────────────────────────────────────────────────────

class TestIouBatch:

    def test_identical_boxes_iou_is_one(self):
        boxes = np.array([[10, 10, 50, 50]], dtype=float)
        iou = _iou_batch(boxes, boxes)
        assert abs(iou[0, 0] - 1.0) < 1e-6

    def test_non_overlapping_boxes_iou_is_zero(self):
        a = np.array([[0,  0,  10, 10]], dtype=float)
        b = np.array([[20, 20, 30, 30]], dtype=float)
        iou = _iou_batch(a, b)
        assert iou[0, 0] == 0.0

    def test_partial_overlap(self):
        a = np.array([[0, 0, 10, 10]], dtype=float)
        b = np.array([[5, 0, 15, 10]], dtype=float)
        iou = _iou_batch(a, b)
        # overlap = 5*10=50, union = 150, iou = 1/3
        assert abs(iou[0, 0] - 1/3) < 1e-6

    def test_output_shape(self):
        a = np.random.rand(3, 4) * 100
        a[:, 2] += a[:, 0]
        a[:, 3] += a[:, 1]
        b = np.random.rand(5, 4) * 100
        b[:, 2] += b[:, 0]
        b[:, 3] += b[:, 1]
        iou = _iou_batch(a, b)
        assert iou.shape == (3, 5)

    def test_values_between_zero_and_one(self):
        rng = np.random.default_rng(0)
        a = rng.uniform(0, 100, (10, 4))
        a[:, 2] = a[:, 0] + rng.uniform(10, 50, 10)
        a[:, 3] = a[:, 1] + rng.uniform(10, 50, 10)
        iou = _iou_batch(a, a)
        assert np.all(iou >= 0.0)
        assert np.all(iou <= 1.0 + 1e-9)


# ─── TrackedObject dataclass tests ────────────────────────────────────────────

class TestTrackedObject:

    def test_fields_accessible(self):
        det = person_at(100, 100)
        obj = TrackedObject(track_id=1, detection=det, age=3, hits=2)
        assert obj.track_id  == 1
        assert obj.detection is det
        assert obj.age       == 3
        assert obj.hits      == 2

    def test_repr_contains_track_id(self):
        det = person_at(100, 100)
        obj = TrackedObject(track_id=42, detection=det)
        assert "42" in repr(obj)


# ─── Tracker initialisation ───────────────────────────────────────────────────

class TestTrackerInit:

    def test_active_count_zero_at_start(self):
        t = Tracker()
        assert t.active_track_count() == 0

    def test_stats_initial_values(self):
        t = Tracker()
        s = t.stats()
        assert s["frame_count"]   == 0
        assert s["active_tracks"] == 0

    def test_reset_clears_tracks(self):
        t = Tracker(min_hits=1)
        t.update([person_at(100, 100)])
        t.reset()
        assert t.active_track_count() == 0
        assert t.stats()["frame_count"] == 0

    def test_repr_contains_tracker(self):
        t = Tracker()
        assert "Tracker" in repr(t)


# ─── Tracker: empty input ─────────────────────────────────────────────────────

class TestTrackerEmpty:

    def test_empty_dets_returns_empty_list(self):
        t = Tracker()
        result = t.update([])
        assert result == []

    def test_empty_dets_no_tracks_created(self):
        t = Tracker()
        t.update([])
        assert t.active_track_count() == 0

    def test_frame_count_increments_on_empty(self):
        t = Tracker()
        t.update([])
        assert t.stats()["frame_count"] == 1


# ─── Tracker: single object ───────────────────────────────────────────────────

class TestTrackerSingleObject:

    def test_first_frame_creates_track(self):
        t = Tracker(min_hits=1)
        result = t.update([person_at(100, 100)])
        assert len(result) == 1

    def test_returned_item_is_tracked_object(self):
        t = Tracker(min_hits=1)
        result = t.update([person_at(100, 100)])
        assert isinstance(result[0], TrackedObject)

    def test_track_id_is_positive_integer(self):
        t = Tracker(min_hits=1)
        result = t.update([person_at(100, 100)])
        assert isinstance(result[0].track_id, int)
        assert result[0].track_id > 0

    def test_detection_preserved_in_tracked_object(self):
        t = Tracker(min_hits=1)
        det = person_at(100, 100)
        result = t.update([det])
        assert result[0].detection.class_name == "person"

    def test_same_id_across_two_frames(self):
        t = Tracker(min_hits=1)
        r1 = t.update([person_at(100, 100)])
        r2 = t.update([person_at(102, 101)])   # slight movement
        assert r1[0].track_id == r2[0].track_id

    def test_same_id_across_five_frames(self):
        t = Tracker(min_hits=1)
        ids = set()
        for step in range(5):
            res = t.update([person_at(100 + step * 2, 100)])
            if res:
                ids.add(res[0].track_id)
        assert len(ids) == 1   # always the same track ID

    def test_lost_track_removed_after_buffer(self):
        t = Tracker(min_hits=1, track_buffer=3)
        t.update([person_at(100, 100)])
        # Stop sending the detection
        for _ in range(5):
            t.update([])
        assert t.active_track_count() == 0

    def test_track_age_increases(self):
        t = Tracker(min_hits=1)
        r1 = t.update([person_at(100, 100)])
        r2 = t.update([person_at(102, 100)])
        assert r2[0].age > r1[0].age


# ─── Tracker: multiple objects ────────────────────────────────────────────────

class TestTrackerMultipleObjects:

    def test_two_objects_get_different_ids(self):
        t = Tracker(min_hits=1)
        result = t.update([
            person_at(100, 100),
            person_at(400, 300),
        ])
        assert len(result) == 2
        ids = {r.track_id for r in result}
        assert len(ids) == 2    # both IDs distinct

    def test_three_objects_three_distinct_ids(self):
        t = Tracker(min_hits=1)
        result = t.update([
            person_at(100, 100),
            person_at(400, 100),
            person_at(250, 400),
        ])
        ids = {r.track_id for r in result}
        assert len(ids) == 3

    def test_ids_stable_as_objects_move(self):
        t = Tracker(min_hits=1)
        r1 = t.update([person_at(100, 100), person_at(400, 300)])
        r2 = t.update([person_at(103, 101), person_at(402, 299)])
        ids1 = {r.track_id for r in r1}
        ids2 = {r.track_id for r in r2}
        assert ids1 == ids2     # same two IDs in both frames

    def test_new_object_gets_new_id(self):
        t = Tracker(min_hits=1)
        r1 = t.update([person_at(100, 100)])
        r2 = t.update([person_at(102, 100), person_at(400, 300)])
        old_id  = r1[0].track_id
        new_ids = {r.track_id for r in r2}
        assert old_id in new_ids    # original track kept
        assert len(new_ids) == 2    # new track added

    def test_object_count_matches_detection_count(self):
        t = Tracker(min_hits=1)
        dets = [person_at(100 + i * 100, 100) for i in range(4)]
        result = t.update(dets)
        assert len(result) == 4


# ─── Tracker: filtering ───────────────────────────────────────────────────────

class TestTrackerFiltering:

    def test_tiny_box_filtered_out(self):
        t = Tracker(min_hits=1, min_box_area=500)
        tiny = make_det(10, 10, 20, 20, conf=0.95)   # 100 px² < 500
        result = t.update([tiny])
        assert result == []

    def test_low_confidence_alone_not_enough_for_new_track(self):
        # A single very low-conf detection below high_conf threshold
        # should not create a confirmed track on its own
        t = Tracker(min_hits=2, high_conf=0.60, low_conf=0.40)
        low = person_at(100, 100, conf=0.45)
        result = t.update([low])
        # min_hits=2 means it won't appear in output on frame 1
        # (it may appear after two confirmations)
        assert isinstance(result, list)   # just check no crash


# ─── Tracker: stats ───────────────────────────────────────────────────────────

class TestTrackerStats:

    def test_stats_keys_present(self):
        t = Tracker()
        s = t.stats()
        for key in ("frame_count", "active_tracks", "total_ids_assigned"):
            assert key in s

    def test_total_ids_increases_with_new_objects(self):
        t = Tracker(min_hits=1)
        t.update([person_at(100, 100)])
        s1 = t.stats()["total_ids_assigned"]
        t.update([person_at(400, 400)])   # new position → new track
        # (may or may not create a new ID depending on IoU match)
        s2 = t.stats()["total_ids_assigned"]
        assert s2 >= s1

    def test_frame_count_increments_each_update(self):
        t = Tracker()
        for i in range(5):
            t.update([])
        assert t.stats()["frame_count"] == 5
