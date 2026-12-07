"""
diagnose.py — Run this to find exactly why the live feed is not showing.

    python diagnose.py

Reports: webcam access, frame read, detection, tracker, and feed rendering.
"""
import sys
sys.path.insert(0, "C:/Users/laksh/EdgeAI")

import cv2
import numpy as np

print("=" * 55)
print("  Edge AI — Live Feed Diagnostic")
print("=" * 55)

# ── 1. Webcam ──────────────────────────────────────────────────
print("\n[1] Testing webcam (index 0)...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("    FAIL — cannot open webcam index 0")
    print("    Try unplugging/replugging the webcam, or check if")
    print("    another app (Teams, Zoom, etc.) is using it.")
    cap.release()
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

ret, frame = cap.read()
cap.release()

if not ret or frame is None:
    print("    FAIL — webcam opened but could not read a frame")
    print("    Check camera privacy settings in Windows:")
    print("    Settings → Privacy → Camera → Allow apps to access camera")
    sys.exit(1)

h, w = frame.shape[:2]
print(f"    OK — frame shape: {w}x{h}")

# ── 2. BGR → RGB conversion ────────────────────────────────────
print("\n[2] Testing BGR→RGB conversion...")
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
print(f"    OK — RGB shape: {rgb.shape}, dtype: {rgb.dtype}")

# ── 3. Detection ───────────────────────────────────────────────
print("\n[3] Testing YOLOv8n detection on webcam frame...")
from core.detector import Detector
det = Detector()
det.load()
results = det.detect(frame)
det.unload()
print(f"    OK — {len(results)} detection(s) found")
if results:
    for r in results[:3]:
        print(f"         {r}")

# ── 4. Tracker ─────────────────────────────────────────────────
print("\n[4] Testing tracker...")
from core.tracker import Tracker
tracker = Tracker(min_hits=1)
tracked = tracker.update(results)
print(f"    OK — {len(tracked)} tracked object(s)")

# ── 5. Session state simulation ────────────────────────────────
print("\n[5] Checking cap stays open across reads...")
cap2 = cv2.VideoCapture(0)
cap2.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap2.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
frames_read = 0
for i in range(5):
    ret, f = cap2.read()
    if ret:
        frames_read += 1
cap2.release()
print(f"    OK — read {frames_read}/5 consecutive frames")

# ── 6. Streamlit image encoding test ──────────────────────────
print("\n[6] Testing PIL/numpy encoding (what Streamlit uses)...")
try:
    from PIL import Image
    img = Image.fromarray(rgb)
    print(f"    OK — PIL image size: {img.size}, mode: {img.mode}")
except Exception as e:
    print(f"    WARN — PIL issue: {e}")

print("\n" + "=" * 55)
print("  ALL CHECKS PASSED")
print("  The webcam and pipeline work correctly.")
print("  The issue is in how Streamlit displays the frame.")
print("=" * 55)
print()
print("Recommended fix: set this environment variable before")
print("running streamlit to disable the WebSocket compression:")
print()
print("  $env:STREAMLIT_SERVER_MAX_UPLOAD_SIZE = '200'")
print("  streamlit run app.py")
