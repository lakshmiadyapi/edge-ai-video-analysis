"""
tests/test_database.py — Pytest suite for core/database.py

Covers:
  - Table creation on init
  - insert() with detections only
  - insert() with tracked_objects
  - query_recent() returns list of dicts
  - query_recent() respects limit
  - query_by_class() filters correctly
  - count_by_class() returns correct counts
  - total_records() correct after inserts
  - clear() removes all rows
  - context manager opens and closes
  - edge cases (empty list, multiple frames, duplicate classes)

All tests use an in-memory SQLite DB via pytest fixtures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.database import DatabaseManager
from core.detector import Detection
from core.tracker import TrackedObject


# ─── Helpers ─────────────────────────────────────────────────────────────────

def make_detection(
    class_name: str = "person",
    class_id: int = 0,
    confidence: float = 0.90,
    box: list[float] | None = None,
) -> Detection:
    if box is None:
        box = [10.0, 20.0, 110.0, 220.0]
    return Detection(
        box_xyxy=box,
        confidence=confidence,
        class_id=class_id,
        class_name=class_name,
    )


def make_tracked(
    detection: Detection,
    track_id: int = 1,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        detection=detection,
        age=1,
        hits=1,
    )


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def db() -> DatabaseManager:
    """Fresh in-memory DatabaseManager for each test."""
    return DatabaseManager(db_path=":memory:")


@pytest.fixture
def db_with_data(db: DatabaseManager) -> DatabaseManager:
    """DB pre-loaded with two 'person' rows and one 'car' row."""
    p1 = make_detection("person", 0)
    p2 = make_detection("person", 0, confidence=0.75)
    c1 = make_detection("car", 2)
    db.insert(frame_number=0, detections=[p1, p2])
    db.insert(frame_number=1, detections=[c1])
    return db


# ─── 1. Initialisation ───────────────────────────────────────────────────────

class TestInit:
    def test_table_created_on_init(self, db: DatabaseManager) -> None:
        """Engine must be ready and table must exist so total_records() works."""
        assert db.total_records() == 0

    def test_engine_attribute_exists(self, db: DatabaseManager) -> None:
        assert db.engine is not None

    def test_fresh_db_has_zero_records(self, db: DatabaseManager) -> None:
        assert db.total_records() == 0

    def test_count_by_class_empty_on_fresh_db(self, db: DatabaseManager) -> None:
        assert db.count_by_class() == {}


# ─── 2. insert() — detections only ───────────────────────────────────────────

class TestInsertDetectionsOnly:
    def test_single_detection_inserted(self, db: DatabaseManager) -> None:
        det = make_detection()
        db.insert(frame_number=0, detections=[det])
        assert db.total_records() == 1

    def test_multiple_detections_same_frame(self, db: DatabaseManager) -> None:
        dets = [make_detection(), make_detection("car", 2)]
        db.insert(frame_number=0, detections=dets)
        assert db.total_records() == 2

    def test_track_id_is_none_without_tracked_objects(self, db: DatabaseManager) -> None:
        det = make_detection()
        db.insert(frame_number=0, detections=[det])
        rows = db.query_recent()
        assert rows[0]["track_id"] is None

    def test_insert_empty_list_is_no_op(self, db: DatabaseManager) -> None:
        db.insert(frame_number=0, detections=[])
        assert db.total_records() == 0

    def test_frame_number_stored(self, db: DatabaseManager) -> None:
        det = make_detection()
        db.insert(frame_number=42, detections=[det])
        rows = db.query_recent()
        assert rows[0]["frame_number"] == 42

    def test_confidence_stored(self, db: DatabaseManager) -> None:
        det = make_detection(confidence=0.88)
        db.insert(frame_number=0, detections=[det])
        rows = db.query_recent()
        assert abs(rows[0]["confidence"] - 0.88) < 1e-5

    def test_bounding_box_stored(self, db: DatabaseManager) -> None:
        det = make_detection(box=[5.0, 10.0, 50.0, 100.0])
        db.insert(frame_number=0, detections=[det])
        rows = db.query_recent()
        row = rows[0]
        assert row["x1"] == pytest.approx(5.0)
        assert row["y1"] == pytest.approx(10.0)
        assert row["x2"] == pytest.approx(50.0)
        assert row["y2"] == pytest.approx(100.0)

    def test_class_name_stored(self, db: DatabaseManager) -> None:
        det = make_detection(class_name="bicycle")
        db.insert(frame_number=0, detections=[det])
        rows = db.query_recent()
        assert rows[0]["class_name"] == "bicycle"

    def test_class_id_stored(self, db: DatabaseManager) -> None:
        det = make_detection(class_id=7)
        db.insert(frame_number=0, detections=[det])
        rows = db.query_recent()
        assert rows[0]["class_id"] == 7


# ─── 3. insert() — with tracked_objects ──────────────────────────────────────

class TestInsertWithTrackedObjects:
    def test_track_id_mapped_correctly(self, db: DatabaseManager) -> None:
        det = make_detection()
        to = make_tracked(det, track_id=99)
        db.insert(frame_number=0, detections=[det], tracked_objects=[to])
        rows = db.query_recent()
        assert rows[0]["track_id"] == 99

    def test_multiple_track_ids_mapped(self, db: DatabaseManager) -> None:
        det1 = make_detection("person")
        det2 = make_detection("car", 2)
        to1 = make_tracked(det1, track_id=1)
        to2 = make_tracked(det2, track_id=2)
        db.insert(frame_number=0, detections=[det1, det2], tracked_objects=[to1, to2])
        rows = db.query_recent()
        ids = {r["track_id"] for r in rows}
        assert ids == {1, 2}

    def test_unmatched_detection_gets_none_track_id(self, db: DatabaseManager) -> None:
        """A detection NOT in tracked_objects should have track_id = None."""
        det_tracked = make_detection("person")
        det_untracked = make_detection("dog", 16)
        to = make_tracked(det_tracked, track_id=5)
        db.insert(
            frame_number=0,
            detections=[det_tracked, det_untracked],
            tracked_objects=[to],
        )
        rows = db.query_recent(limit=10)
        track_ids = {r["track_id"] for r in rows}
        assert None in track_ids
        assert 5 in track_ids


# ─── 4. query_recent() ───────────────────────────────────────────────────────

class TestQueryRecent:
    def test_returns_list_of_dicts(self, db_with_data: DatabaseManager) -> None:
        rows = db_with_data.query_recent()
        assert isinstance(rows, list)
        assert len(rows) > 0
        # Each element should behave like a dict
        assert "class_name" in rows[0]

    def test_most_recent_first(self, db: DatabaseManager) -> None:
        db.insert(frame_number=0, detections=[make_detection("person")])
        db.insert(frame_number=1, detections=[make_detection("car", 2)])
        rows = db.query_recent()
        assert rows[0]["frame_number"] == 1
        assert rows[1]["frame_number"] == 0

    def test_limit_respected(self, db_with_data: DatabaseManager) -> None:
        rows = db_with_data.query_recent(limit=1)
        assert len(rows) == 1

    def test_default_limit_at_most_100(self, db: DatabaseManager) -> None:
        for i in range(120):
            db.insert(frame_number=i, detections=[make_detection()])
        rows = db.query_recent()
        assert len(rows) == 100

    def test_returns_empty_list_on_empty_db(self, db: DatabaseManager) -> None:
        assert db.query_recent() == []


# ─── 5. query_by_class() ─────────────────────────────────────────────────────

class TestQueryByClass:
    def test_filters_to_correct_class(self, db_with_data: DatabaseManager) -> None:
        rows = db_with_data.query_by_class("person")
        assert all(r["class_name"] == "person" for r in rows)

    def test_returns_correct_count(self, db_with_data: DatabaseManager) -> None:
        rows = db_with_data.query_by_class("person")
        assert len(rows) == 2

    def test_nonexistent_class_returns_empty(self, db_with_data: DatabaseManager) -> None:
        rows = db_with_data.query_by_class("unicorn")
        assert rows == []

    def test_limit_respected_in_class_query(self, db: DatabaseManager) -> None:
        for _ in range(10):
            db.insert(frame_number=0, detections=[make_detection("person")])
        rows = db.query_by_class("person", limit=3)
        assert len(rows) == 3


# ─── 6. count_by_class() ─────────────────────────────────────────────────────

class TestCountByClass:
    def test_returns_dict(self, db_with_data: DatabaseManager) -> None:
        result = db_with_data.count_by_class()
        assert isinstance(result, dict)

    def test_counts_correct(self, db_with_data: DatabaseManager) -> None:
        result = db_with_data.count_by_class()
        assert result["person"] == 2
        assert result["car"] == 1

    def test_all_classes_present(self, db_with_data: DatabaseManager) -> None:
        result = db_with_data.count_by_class()
        assert set(result.keys()) == {"person", "car"}

    def test_empty_db_returns_empty_dict(self, db: DatabaseManager) -> None:
        assert db.count_by_class() == {}


# ─── 7. total_records() ──────────────────────────────────────────────────────

class TestTotalRecords:
    def test_increments_with_each_insert(self, db: DatabaseManager) -> None:
        assert db.total_records() == 0
        db.insert(0, [make_detection()])
        assert db.total_records() == 1
        db.insert(1, [make_detection(), make_detection("car", 2)])
        assert db.total_records() == 3

    def test_correct_after_multiple_frames(self, db_with_data: DatabaseManager) -> None:
        # fixture inserts 2 person + 1 car = 3 rows
        assert db_with_data.total_records() == 3


# ─── 8. clear() ──────────────────────────────────────────────────────────────

class TestClear:
    def test_clear_removes_all_rows(self, db_with_data: DatabaseManager) -> None:
        db_with_data.clear()
        assert db_with_data.total_records() == 0

    def test_table_still_usable_after_clear(self, db_with_data: DatabaseManager) -> None:
        db_with_data.clear()
        db_with_data.insert(0, [make_detection()])
        assert db_with_data.total_records() == 1

    def test_query_recent_empty_after_clear(self, db_with_data: DatabaseManager) -> None:
        db_with_data.clear()
        assert db_with_data.query_recent() == []


# ─── 9. Context manager ──────────────────────────────────────────────────────

class TestContextManager:
    def test_context_manager_returns_db_instance(self) -> None:
        with DatabaseManager(db_path=":memory:") as db:
            assert isinstance(db, DatabaseManager)

    def test_context_manager_works_for_insert_and_query(self) -> None:
        with DatabaseManager(db_path=":memory:") as db:
            db.insert(0, [make_detection()])
            assert db.total_records() == 1

    def test_close_disposes_engine(self) -> None:
        db = DatabaseManager(db_path=":memory:")
        db.close()
        # After close, engine is disposed; creating a new connection should
        # succeed because SQLAlchemy recreates the pool on demand.
        # We just verify no exception is raised during close.
