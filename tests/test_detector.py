"""
tests/test_detector.py — Unit tests for core/detector.py

Tests use:
  - Synthetic blank/noise frames (no camera needed)
  - A real YOLOv8n inference pass on a frame that contains a known object
    (white rectangle on black = no real object, so we just check the
     pipeline runs without errors and returns the right types)

Run with:
    python -m pytest tests/test_detector.py -v
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.detector import Detection, Detector
import config


# ─── Shared detector fixture (loaded once per test session) ───────────────────

@pytest.fixture(scope="session")
def loaded_detector():
    """Load YOLOv8n once and reuse across all tests in the session."""
    det = Detector()
    det.load()
    yield det
    det.unload()


# ─── Synthetic frames ─────────────────────────────────────────────────────────

@pytest.fixture
def blank_frame():
    """640x480 all-black BGR frame — no objects expected."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def noise_frame():
    """640x480 random-noise frame."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)


# ─── Detection dataclass tests ────────────────────────────────────────────────

class TestDetectionDataclass:

    def _make(self, box=(10, 20, 110, 120), conf=0.85, cls=0, name="person"):
        return Detection(
            box_xyxy   = list(box),
            confidence = conf,
            class_id   = cls,
            class_name = name,
        )

    def test_box_xyxy_stored(self):
        d = self._make(box=(10, 20, 110, 120))
        assert d.box_xyxy == [10, 20, 110, 120]

    def test_box_xywh(self):
        d = self._make(box=(10, 20, 110, 120))
        assert d.box_xywh == [10, 20, 100, 100]

    def test_area(self):
        d = self._make(box=(0, 0, 100, 50))
        assert d.area == 5000.0

    def test_center(self):
        d = self._make(box=(0, 0, 100, 100))
        assert d.center == (50.0, 50.0)

    def test_repr_contains_class_name(self):
        d = self._make(name="car")
        assert "car" in repr(d)

    def test_confidence_stored(self):
        d = self._make(conf=0.72)
        assert abs(d.confidence - 0.72) < 1e-6

    def test_zero_area_box(self):
        d = self._make(box=(50, 50, 50, 50))
        assert d.area == 0.0


# ─── Detector initialisation tests ───────────────────────────────────────────

class TestDetectorInit:

    def test_default_device_resolved(self):
        det = Detector(device="auto")
        assert det.device in ("cuda", "cpu")

    def test_force_cpu_device(self):
        det = Detector(device="cpu")
        assert det.device == "cpu"

    def test_not_loaded_at_init(self):
        det = Detector()
        assert det.is_loaded() is False

    def test_repr_shows_not_loaded(self):
        det = Detector()
        assert "not loaded" in repr(det)

    def test_model_path_is_path_object(self):
        det = Detector()
        assert isinstance(det.model_path, Path)


# ─── Detector load / unload tests ────────────────────────────────────────────

class TestDetectorLoadUnload:

    def test_load_sets_is_loaded_true(self):
        det = Detector()
        det.load()
        assert det.is_loaded() is True
        det.unload()

    def test_unload_sets_is_loaded_false(self):
        det = Detector()
        det.load()
        det.unload()
        assert det.is_loaded() is False

    def test_context_manager_loads_and_unloads(self):
        with Detector() as det:
            assert det.is_loaded() is True
        assert det.is_loaded() is False

    def test_repr_shows_loaded_after_load(self):
        det = Detector()
        det.load()
        assert "loaded" in repr(det)
        det.unload()

    def test_detect_before_load_raises(self, blank_frame):
        det = Detector()
        with pytest.raises(RuntimeError, match="load"):
            det.detect(blank_frame)


# ─── Detector inference tests ─────────────────────────────────────────────────

class TestDetectorInference:

    def test_detect_returns_list(self, loaded_detector, blank_frame):
        result = loaded_detector.detect(blank_frame)
        assert isinstance(result, list)

    def test_detect_blank_frame_no_crash(self, loaded_detector, blank_frame):
        result = loaded_detector.detect(blank_frame)
        # Blank frame may have 0 detections — that is correct behaviour
        assert result is not None

    def test_detect_noise_frame_no_crash(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        assert isinstance(result, list)

    def test_detect_items_are_detection_instances(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        for item in result:
            assert isinstance(item, Detection)

    def test_detect_none_frame_returns_empty(self, loaded_detector):
        result = loaded_detector.detect(None)
        assert result == []

    def test_detect_empty_array_returns_empty(self, loaded_detector):
        result = loaded_detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
        assert result == []

    def test_confidence_above_threshold(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        for d in result:
            assert d.confidence >= config.CONFIDENCE_THRESHOLD

    def test_box_xyxy_has_four_values(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        for d in result:
            assert len(d.box_xyxy) == 4

    def test_box_coords_non_negative(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        for d in result:
            x1, y1, x2, y2 = d.box_xyxy
            assert x1 >= 0 and y1 >= 0

    def test_box_x2_greater_than_x1(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        for d in result:
            assert d.box_xyxy[2] > d.box_xyxy[0]

    def test_box_y2_greater_than_y1(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        for d in result:
            assert d.box_xyxy[3] > d.box_xyxy[1]

    def test_class_name_is_string(self, loaded_detector, noise_frame):
        result = loaded_detector.detect(noise_frame)
        for d in result:
            assert isinstance(d.class_name, str)
            assert len(d.class_name) > 0

    def test_stats_updates_after_inference(self, loaded_detector, blank_frame):
        before = loaded_detector.stats()["frames_processed"]
        loaded_detector.detect(blank_frame)
        after = loaded_detector.stats()["frames_processed"]
        assert after == before + 1

    def test_last_inference_ms_positive(self, loaded_detector, blank_frame):
        loaded_detector.detect(blank_frame)
        assert loaded_detector.stats()["last_inference_ms"] > 0


# ─── Annotate frame tests ─────────────────────────────────────────────────────

class TestAnnotateFrame:

    def _sample_detection(self):
        return Detection(
            box_xyxy   = [50.0, 50.0, 200.0, 200.0],
            confidence = 0.90,
            class_id   = 0,
            class_name = "person",
        )

    def test_annotate_returns_ndarray(self, loaded_detector, blank_frame):
        dets = [self._sample_detection()]
        out = loaded_detector.annotate_frame(blank_frame, dets)
        assert isinstance(out, np.ndarray)

    def test_annotate_does_not_modify_original(self, loaded_detector, blank_frame):
        original = blank_frame.copy()
        dets = [self._sample_detection()]
        loaded_detector.annotate_frame(blank_frame, dets)
        assert np.array_equal(blank_frame, original)

    def test_annotate_same_shape_as_input(self, loaded_detector, blank_frame):
        dets = [self._sample_detection()]
        out = loaded_detector.annotate_frame(blank_frame, dets)
        assert out.shape == blank_frame.shape

    def test_annotate_no_detections_returns_copy(self, loaded_detector, blank_frame):
        out = loaded_detector.annotate_frame(blank_frame, [])
        assert np.array_equal(out, blank_frame)

    def test_annotate_modifies_pixels(self, loaded_detector, blank_frame):
        """The annotated frame must differ from the blank input."""
        dets = [self._sample_detection()]
        out = loaded_detector.annotate_frame(blank_frame, dets)
        assert not np.array_equal(out, blank_frame)


# ─── Stats tests ──────────────────────────────────────────────────────────────

class TestDetectorStats:

    def test_stats_returns_dict(self, loaded_detector):
        s = loaded_detector.stats()
        assert isinstance(s, dict)

    def test_stats_has_required_keys(self, loaded_detector):
        keys = {"device", "frames_processed", "last_inference_ms",
                "avg_inference_ms", "model"}
        assert keys.issubset(loaded_detector.stats().keys())

    def test_stats_device_matches(self, loaded_detector):
        assert loaded_detector.stats()["device"] == loaded_detector.device
