"""
core/detector.py — YOLOv8n object detection wrapper.

Wraps Ultralytics YOLOv8n so the rest of the project never imports
ultralytics directly.  Returns clean Python dataclasses instead of
raw YOLO result objects.

Usage
-----
    from core.detector import Detector, Detection

    det = Detector()          # loads model, picks GPU automatically
    det.load()

    results = det.detect(frame)   # frame is a NumPy BGR image
    for d in results:
        print(d.class_name, d.confidence, d.box_xyxy)

    det.unload()

    # Context manager
    with Detector() as det:
        results = det.detect(frame)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logger = logging.getLogger(__name__)


# ─── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    """
    One detected object in a frame.

    Attributes
    ----------
    box_xyxy    : [x1, y1, x2, y2] in pixels
    confidence  : float 0–1
    class_id    : integer COCO class index
    class_name  : human-readable label (e.g. "person")
    """
    box_xyxy:   list[float]
    confidence: float
    class_id:   int
    class_name: str

    # Derived helpers ---------------------------------------------------------

    @property
    def box_xywh(self) -> list[float]:
        """Return [x, y, width, height] form of the bounding box."""
        x1, y1, x2, y2 = self.box_xyxy
        return [x1, y1, x2 - x1, y2 - y1]

    @property
    def area(self) -> float:
        """Bounding-box area in pixels²."""
        x1, y1, x2, y2 = self.box_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def center(self) -> tuple[float, float]:
        """(cx, cy) centre of the bounding box."""
        x1, y1, x2, y2 = self.box_xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def __repr__(self) -> str:
        x1, y1, x2, y2 = [round(v) for v in self.box_xyxy]
        return (
            f"Detection({self.class_name!r} "
            f"conf={self.confidence:.2f} "
            f"box=[{x1},{y1},{x2},{y2}])"
        )


# ─── Detector class ────────────────────────────────────────────────────────────

class Detector:
    """
    YOLOv8n inference engine.

    Parameters
    ----------
    model_path : Path or str
        Path to .pt weights file.  If the file does not exist, Ultralytics
        will download it automatically on first use.
    device : str
        "auto"  → use CUDA if available, else CPU
        "cuda"  → force GPU
        "cpu"   → force CPU
    confidence : float
        Minimum confidence score to keep a detection.
    iou : float
        Non-max suppression IoU threshold.
    max_det : int
        Maximum detections per frame.
    classes : list[int] or None
        Filter to these COCO class IDs.  None = all classes.
    """

    def __init__(
        self,
        model_path:  Path | str        = config.MODEL_PATH,
        device:      str               = config.DEVICE,
        confidence:  float             = config.CONFIDENCE_THRESHOLD,
        iou:         float             = config.IOU_THRESHOLD,
        max_det:     int               = config.MAX_DETECTIONS,
        classes:     Optional[list[int]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.iou        = iou
        self.max_det    = max_det
        self.classes    = classes or (config.CLASSES_OF_INTEREST or None)

        # Resolve device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model = None          # loaded in load()
        self._class_names: dict[int, str] = {}

        # Timing stats
        self._last_inference_ms: float = 0.0
        self._frame_count: int         = 0
        self._total_inference_ms: float = 0.0

    # ------------------------------------------------------------------ #
    #  Lifecycle
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        """
        Load YOLOv8n weights into memory.

        Downloads the weights file if it is not present (~6 MB).
        Moves the model to GPU if available.
        """
        from ultralytics import YOLO

        logger.info("Loading model from %s on device=%s", self.model_path, self.device)

        # Ultralytics downloads the file if the path doesn't exist
        self._model = YOLO(str(self.model_path))
        self._model.to(self.device)

        # Cache class names: {0: 'person', 1: 'bicycle', …}
        self._class_names = self._model.names

        logger.info(
            "Model loaded — %d classes, device=%s",
            len(self._class_names),
            self.device,
        )

    def unload(self) -> None:
        """Release the model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            if self.device == "cuda":
                torch.cuda.empty_cache()
            logger.info("Model unloaded.")

    def is_loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ #
    #  Inference
    # ------------------------------------------------------------------ #

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run YOLOv8n on a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image as returned by OpenCV.

        Returns
        -------
        list[Detection]
            One Detection per object found, filtered by confidence,
            IoU, max_det, and classes settings.
        """
        if self._model is None:
            raise RuntimeError("Call Detector.load() before detect().")

        if frame is None or frame.size == 0:
            return []

        t0 = time.perf_counter()

        results = self._model.predict(
            source     = frame,
            conf       = self.confidence,
            iou        = self.iou,
            max_det    = self.max_det,
            classes    = self.classes,
            device     = self.device,
            verbose    = False,         # suppress per-frame console output
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._last_inference_ms  = elapsed_ms
        self._frame_count       += 1
        self._total_inference_ms += elapsed_ms

        return self._parse_results(results)

    # ------------------------------------------------------------------ #
    #  Result parsing
    # ------------------------------------------------------------------ #

    def _parse_results(self, raw_results) -> list[Detection]:
        """Convert Ultralytics result objects to Detection dataclasses."""
        detections: list[Detection] = []

        # results is a list with one element per input image
        for result in raw_results:
            if result.boxes is None:
                continue

            boxes = result.boxes
            for i in range(len(boxes)):
                # box_xyxy: tensor [x1, y1, x2, y2]
                xyxy  = boxes.xyxy[i].cpu().numpy().tolist()
                conf  = float(boxes.conf[i].cpu().numpy())
                cls   = int(boxes.cls[i].cpu().numpy())
                name  = self._class_names.get(cls, str(cls))

                det = Detection(
                    box_xyxy   = xyxy,
                    confidence = conf,
                    class_id   = cls,
                    class_name = name,
                )

                # Skip tiny boxes (noise suppression)
                if det.area < config.MIN_BOX_AREA:
                    continue

                detections.append(det)

        return detections

    # ------------------------------------------------------------------ #
    #  Annotation helper
    # ------------------------------------------------------------------ #

    def annotate_frame(
        self,
        frame:      np.ndarray,
        detections: list[Detection],
        color:      tuple[int, int, int] = (0, 255, 0),
        thickness:  int                  = 2,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels onto a copy of the frame.

        Returns the annotated copy (original is not modified).
        """
        out = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.box_xyxy]
            label = f"{det.class_name} {det.confidence:.2f}"

            # Box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 2, y1), color, -1)

            # Label text
            cv2.putText(
                out, label, (x1 + 1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
            )
        return out

    # ------------------------------------------------------------------ #
    #  Stats
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        """Return inference timing statistics."""
        avg = (
            self._total_inference_ms / self._frame_count
            if self._frame_count > 0 else 0.0
        )
        return {
            "device":            self.device,
            "frames_processed":  self._frame_count,
            "last_inference_ms": round(self._last_inference_ms, 2),
            "avg_inference_ms":  round(avg, 2),
            "model":             self.model_path.name,
        }

    # ------------------------------------------------------------------ #
    #  Context manager
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "Detector":
        self.load()
        return self

    def __exit__(self, *_) -> None:
        self.unload()

    def __repr__(self) -> str:
        status = "loaded" if self.is_loaded() else "not loaded"
        return f"Detector(model={self.model_path.name!r}, device={self.device!r}, {status})"
