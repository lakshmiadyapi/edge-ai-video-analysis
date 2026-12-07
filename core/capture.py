"""
core/capture.py — Video source abstraction.

Provides a single VideoSource class that works for both:
  - Live webcam feed
  - Pre-recorded video file

Usage
-----
    # Webcam
    src = VideoSource(source=0)
    src.open()
    ret, frame = src.read()
    src.release()

    # Video file
    src = VideoSource(source="path/to/video.mp4")
    src.open()
    while True:
        ret, frame = src.read()
        if not ret:
            break
    src.release()

    # Context manager (recommended)
    with VideoSource(source=0) as src:
        ret, frame = src.read()
"""

import cv2
import time
import logging
from pathlib import Path
from typing import Union

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logger = logging.getLogger(__name__)


class VideoSource:
    """
    Wraps an OpenCV VideoCapture for both webcam and file sources.

    Parameters
    ----------
    source : int or str
        0 (or any int) for a webcam index.
        A file path string for a pre-recorded video.
    width : int
        Capture frame width in pixels.
    height : int
        Capture frame height in pixels.
    fps : int
        Target frames per second (hint to the driver; not guaranteed).
    """

    def __init__(
        self,
        source: Union[int, str] = config.WEBCAM_INDEX,
        width: int              = config.CAPTURE_WIDTH,
        height: int             = config.CAPTURE_HEIGHT,
        fps: int                = config.CAPTURE_FPS,
    ) -> None:
        self.source = source
        self.width  = width
        self.height = height
        self.fps    = fps

        self._cap: cv2.VideoCapture | None = None

        # Computed after open()
        self.actual_width:  int   = 0
        self.actual_height: int   = 0
        self.actual_fps:    float = 0.0
        self.total_frames:  int   = 0   # > 0 for file sources only
        self.is_file:       bool  = isinstance(source, str)

    # ------------------------------------------------------------------ #
    #  Lifecycle
    # ------------------------------------------------------------------ #

    def open(self) -> bool:
        """
        Open the video source.

        Returns True on success, False if the source could not be opened.
        """
        if self.is_file:
            path = Path(self.source)
            if not path.exists():
                logger.error("Video file not found: %s", self.source)
                return False
            self._cap = cv2.VideoCapture(str(path))
        else:
            self._cap = cv2.VideoCapture(int(self.source))

        if not self._cap.isOpened():
            logger.error("Could not open video source: %s", self.source)
            self._cap = None
            return False

        # Apply requested resolution and FPS (webcam only — files ignore these)
        if not self.is_file:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS,          self.fps)

        # Read back the actual values the driver accepted
        self.actual_width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps    = self._cap.get(cv2.CAP_PROP_FPS)
        self.total_frames  = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            "Opened %s — %dx%d @ %.1f fps (total frames: %s)",
            self.source,
            self.actual_width,
            self.actual_height,
            self.actual_fps,
            self.total_frames if self.total_frames > 0 else "live",
        )
        return True

    def read(self) -> tuple[bool, object]:
        """
        Read the next frame.

        Returns
        -------
        (True, frame)  on success
        (False, None)  on failure or end-of-file
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None

        ret, frame = self._cap.read()
        if not ret:
            logger.info("End of stream: %s", self.source)
        return ret, frame

    def release(self) -> None:
        """Release the underlying VideoCapture and free resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Released video source: %s", self.source)

    def is_open(self) -> bool:
        """Return True if the capture device is currently open."""
        return self._cap is not None and self._cap.isOpened()

    # ------------------------------------------------------------------ #
    #  Context manager support
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()

    # ------------------------------------------------------------------ #
    #  Utilities
    # ------------------------------------------------------------------ #

    def get_info(self) -> dict:
        """Return a dict of source properties (useful for the dashboard)."""
        return {
            "source":        str(self.source),
            "is_file":       self.is_file,
            "width":         self.actual_width,
            "height":        self.actual_height,
            "fps":           round(self.actual_fps, 2),
            "total_frames":  self.total_frames,
            "is_open":       self.is_open(),
        }

    def seek(self, frame_index: int) -> bool:
        """
        Jump to a specific frame (file sources only).

        Returns True if the seek succeeded.
        """
        if not self.is_file or self._cap is None:
            return False
        return self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    def current_frame_index(self) -> int:
        """Return the current frame position (file sources only; -1 otherwise)."""
        if self._cap is None:
            return -1
        return int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))

    # ------------------------------------------------------------------ #
    #  Repr
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        status = "open" if self.is_open() else "closed"
        return (
            f"VideoSource(source={self.source!r}, "
            f"{self.actual_width}x{self.actual_height}, "
            f"{self.actual_fps:.1f}fps, {status})"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Quick smoke-test — run:  python core/capture.py
# ══════════════════════════════════════════════════════════════════════════════

def _smoke_test_webcam() -> None:
    """Open the webcam, read 10 frames, print FPS, release."""
    print("\n--- Webcam smoke test ---")
    src = VideoSource(source=config.WEBCAM_INDEX)
    if not src.open():
        print("FAIL: Could not open webcam.")
        return

    print("Source info:", src.get_info())

    start = time.perf_counter()
    frames_read = 0
    for _ in range(10):
        ret, frame = src.read()
        if ret:
            frames_read += 1

    elapsed = time.perf_counter() - start
    fps = frames_read / elapsed if elapsed > 0 else 0

    src.release()
    print(f"Read {frames_read}/10 frames in {elapsed:.2f}s  ({fps:.1f} fps)")
    print("PASS" if frames_read == 10 else "PARTIAL — check webcam connection")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _smoke_test_webcam()
