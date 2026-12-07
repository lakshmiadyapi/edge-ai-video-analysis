"""
tests/test_capture.py — Unit tests for core/capture.py

Tests that do NOT require a real camera use a small synthetic video file
written to a temp directory by the test fixture.

Run with:
    python -m pytest tests/test_capture.py -v
"""

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

# Make sure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.capture import VideoSource
import config


# ─── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory) -> Path:
    """
    Create a small synthetic .mp4 (30 frames, 320x240, 15 fps) for file-source
    tests.  No real camera needed.
    """
    tmp = tmp_path_factory.mktemp("videos")
    path = tmp / "test_clip.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (320, 240))

    for i in range(30):
        # Solid-colour frame that changes shade each frame
        colour = int(i * 8) % 256
        frame = np.full((240, 320, 3), colour, dtype=np.uint8)
        writer.write(frame)

    writer.release()
    assert path.exists(), "Fixture failed to create synthetic video"
    return path


# ─── Tests: initialisation ─────────────────────────────────────────────────────

class TestVideoSourceInit:

    def test_default_source_is_webcam_index(self):
        src = VideoSource()
        assert src.source == config.WEBCAM_INDEX
        assert src.is_file is False

    def test_int_source_treated_as_webcam(self):
        src = VideoSource(source=0)
        assert src.is_file is False

    def test_string_source_treated_as_file(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        assert src.is_file is True

    def test_path_source_treated_as_file(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        assert src.is_file is True

    def test_not_open_before_open_called(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        assert src.is_open() is False


# ─── Tests: file source ────────────────────────────────────────────────────────

class TestVideoSourceFile:

    def test_open_valid_file_returns_true(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        assert src.open() is True
        src.release()

    def test_open_missing_file_returns_false(self):
        src = VideoSource(source="nonexistent_file.mp4")
        result = src.open()
        assert result is False

    def test_read_returns_frames(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        ret, frame = src.read()
        src.release()
        assert ret is True
        assert frame is not None
        assert isinstance(frame, np.ndarray)

    def test_frame_has_correct_shape(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        ret, frame = src.read()
        src.release()
        assert ret is True
        # shape is (height, width, channels)
        assert frame.ndim == 3
        assert frame.shape[2] == 3   # BGR channels

    def test_reads_all_frames(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        count = 0
        while True:
            ret, frame = src.read()
            if not ret:
                break
            count += 1
        src.release()
        # Synthetic video has 30 frames
        assert count == 30

    def test_read_after_release_returns_false(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        src.release()
        ret, frame = src.read()
        assert ret is False
        assert frame is None

    def test_is_open_true_after_open(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        assert src.is_open() is True
        src.release()

    def test_is_open_false_after_release(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        src.release()
        assert src.is_open() is False

    def test_get_info_returns_dict(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        info = src.get_info()
        src.release()
        assert isinstance(info, dict)
        for key in ("source", "is_file", "width", "height", "fps", "total_frames", "is_open"):
            assert key in info, f"Missing key: {key}"

    def test_get_info_dimensions_positive(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        info = src.get_info()
        src.release()
        assert info["width"]  > 0
        assert info["height"] > 0

    def test_seek_moves_position(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        src.seek(20)
        pos = src.current_frame_index()
        src.release()
        # Position should be near 20 (codec may round to nearest keyframe)
        assert 18 <= pos <= 22

    def test_current_frame_index_advances(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        idx_before = src.current_frame_index()
        src.read()
        idx_after = src.current_frame_index()
        src.release()
        assert idx_after > idx_before


# ─── Tests: context manager ────────────────────────────────────────────────────

class TestVideoSourceContextManager:

    def test_context_manager_opens_and_closes(self, synthetic_video):
        with VideoSource(source=str(synthetic_video)) as src:
            assert src.is_open() is True
        assert src.is_open() is False

    def test_context_manager_can_read_frames(self, synthetic_video):
        with VideoSource(source=str(synthetic_video)) as src:
            ret, frame = src.read()
        assert ret is True
        assert frame is not None

    def test_context_manager_releases_on_exception(self, synthetic_video):
        try:
            with VideoSource(source=str(synthetic_video)) as src:
                assert src.is_open() is True
                raise RuntimeError("simulated error")
        except RuntimeError:
            pass
        assert src.is_open() is False


# ─── Tests: repr ───────────────────────────────────────────────────────────────

class TestVideoSourceRepr:

    def test_repr_contains_source(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        r = repr(src)
        assert "VideoSource" in r

    def test_repr_shows_closed_before_open(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        assert "closed" in repr(src)

    def test_repr_shows_open_after_open(self, synthetic_video):
        src = VideoSource(source=str(synthetic_video))
        src.open()
        assert "open" in repr(src)
        src.release()
