"""
core/database.py — SQLite persistence layer for object detections.

Uses SQLAlchemy Core (no ORM) to store every detection produced by the
pipeline so the dashboard can query history, counts, and trends.

Usage
-----
    from core.database import DatabaseManager

    db = DatabaseManager()
    db.insert(frame_number=0, detections=dets, tracked_objects=tracked)
    print(db.count_by_class())
    db.close()

    # Context manager
    with DatabaseManager() as db:
        rows = db.query_recent(limit=50)
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Make the project root importable from any working directory
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from core.detector import Detection
from core.tracker import TrackedObject

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    func,
    insert,
    select,
    text,
)


# ─── Schema ───────────────────────────────────────────────────────────────────

_metadata = MetaData()

detections_table = Table(
    "detections",
    _metadata,
    Column("id",           Integer, primary_key=True, autoincrement=True),
    Column("timestamp",    DateTime, default=datetime.utcnow),
    Column("frame_number", Integer,  nullable=False),
    Column("track_id",     Integer,  nullable=True),
    Column("class_id",     Integer,  nullable=False),
    Column("class_name",   String(64), nullable=False),
    Column("confidence",   Float,    nullable=False),
    Column("x1",           Float,    nullable=False),
    Column("y1",           Float,    nullable=False),
    Column("x2",           Float,    nullable=False),
    Column("y2",           Float,    nullable=False),
)


# ─── Manager ─────────────────────────────────────────────────────────────────

class DatabaseManager:
    """
    Manages a SQLite database that stores detection records.

    Parameters
    ----------
    db_path : str or Path
        Path to the SQLite file.  Pass ``":memory:"`` for an ephemeral
        in-process database (useful in tests).
    """

    def __init__(self, db_path: str | Path = config.DB_PATH) -> None:
        db_path = str(db_path)

        # Build the connection URL.  For the special ":memory:" string we use
        # the SQLite in-memory URL directly; otherwise we use a file path.
        if db_path == ":memory:":
            url = "sqlite:///:memory:"
        else:
            # Ensure the parent directory exists for file-based databases.
            path_obj = Path(db_path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{db_path}"

        self.engine = create_engine(url)
        # Create the table if it doesn't already exist.
        _metadata.create_all(self.engine)

    # ------------------------------------------------------------------ #
    #  Write
    # ------------------------------------------------------------------ #

    def insert(
        self,
        frame_number: int,
        detections: list[Detection],
        tracked_objects: Optional[list[TrackedObject]] = None,
    ) -> None:
        """
        Bulk-insert all detections for one frame.

        If *tracked_objects* is provided the method maps each Detection to
        its track_id by object identity (same object referenced in both
        lists).  Detections with no matching TrackedObject get ``track_id``
        set to ``None``.

        Parameters
        ----------
        frame_number    : frame index from the video capture loop
        detections      : list of Detection objects from Detector.detect()
        tracked_objects : optional list of TrackedObject from Tracker.update()
        """
        if not detections:
            return

        # Build a lookup from Detection id() → track_id
        track_map: dict[int, int] = {}
        if tracked_objects:
            for to in tracked_objects:
                track_map[id(to.detection)] = to.track_id

        now = datetime.now(timezone.utc).replace(tzinfo=None)  # store naïve UTC

        rows = []
        for det in detections:
            x1, y1, x2, y2 = det.box_xyxy
            rows.append(
                {
                    "timestamp":    now,
                    "frame_number": frame_number,
                    "track_id":     track_map.get(id(det)),
                    "class_id":     det.class_id,
                    "class_name":   det.class_name,
                    "confidence":   det.confidence,
                    "x1":           x1,
                    "y1":           y1,
                    "x2":           x2,
                    "y2":           y2,
                }
            )

        with self.engine.connect() as conn:
            conn.execute(insert(detections_table), rows)
            conn.commit()

    # ------------------------------------------------------------------ #
    #  Read
    # ------------------------------------------------------------------ #

    def query_recent(self, limit: int = 100) -> list[dict]:
        """
        Return the *limit* most-recently inserted rows, newest first.

        Returns a list of plain dicts with keys matching the column names.
        """
        stmt = (
            select(detections_table)
            .order_by(detections_table.c.id.desc())
            .limit(limit)
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [row._mapping for row in rows]

    def query_by_class(self, class_name: str, limit: int = 100) -> list[dict]:
        """
        Return up to *limit* rows whose class_name matches, newest first.
        """
        stmt = (
            select(detections_table)
            .where(detections_table.c.class_name == class_name)
            .order_by(detections_table.c.id.desc())
            .limit(limit)
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [row._mapping for row in rows]

    def count_by_class(self) -> dict[str, int]:
        """
        Return a dict mapping every class_name to its total row count.

        Example: ``{"person": 42, "car": 7}``
        """
        stmt = (
            select(
                detections_table.c.class_name,
                func.count(detections_table.c.id).label("n"),
            )
            .group_by(detections_table.c.class_name)
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return {row[0]: row[1] for row in rows}

    def total_records(self) -> int:
        """Return the total number of rows in the detections table."""
        stmt = select(func.count(detections_table.c.id))
        with self.engine.connect() as conn:
            result = conn.execute(stmt).scalar()
        return int(result) if result is not None else 0

    # ------------------------------------------------------------------ #
    #  Maintenance
    # ------------------------------------------------------------------ #

    def clear(self) -> None:
        """Delete all rows from the detections table (keeps the table)."""
        with self.engine.connect() as conn:
            conn.execute(delete(detections_table))
            conn.commit()

    def close(self) -> None:
        """Dispose the connection pool / engine."""
        self.engine.dispose()

    # ------------------------------------------------------------------ #
    #  Context manager
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "DatabaseManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
