# 🎯 Edge AI — Real-Time Video Analysis

A fully offline, local video analysis system built with **YOLOv8n**, **ByteTrack**, and **Streamlit**.
Runs on Windows with NVIDIA GPU acceleration.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-orange)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-Ultralytics-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-red)
![Offline](https://img.shields.io/badge/Runs-100%25%20Offline-green)

---

## Features

- 📷 Live webcam feed with real-time object detection
- 🔢 Multi-object tracking with unique persistent IDs (ByteTrack)
- 📊 Interactive analytics dashboard (Plotly charts)
- 💾 Local detection history stored in SQLite
- ⚡ Frame-skip and resolution-scale optimisation
- 🎮 NVIDIA GPU acceleration via CUDA
- 📁 Offline video file analysis
- ⚖️ Baseline vs Optimised performance comparison

---

## Requirements

- Windows 10 / 11
- Python 3.9 or higher
- NVIDIA GPU (optional but recommended)
- 8 GB RAM minimum

---

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/edge-ai-video-analysis.git
cd edge-ai-video-analysis
```

### 2. Create a virtual environment

```powershell
python -m venv .env
.env\Scripts\activate
```

### 3. Install PyTorch with CUDA

Go to https://pytorch.org/get-started/locally and copy the command for your CUDA version.

Example for CUDA 12.1:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CPU only:
```powershell
pip install torch torchvision
```

### 4. Install remaining dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run the app

```powershell
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

> The YOLOv8n model weights (~6 MB) download automatically on first run.

---

## Project Structure

```
EdgeAI\
├── app.py                  ← Streamlit entry point
├── config.py               ← All settings in one place
├── requirements.txt
├── README.md
├── core\
│   ├── capture.py          ← Webcam + video file input
│   ├── detector.py         ← YOLOv8n inference (GPU/CPU)
│   ├── tracker.py          ← ByteTrack with Kalman filter
│   ├── optimizer.py        ← Frame-skip + resolution scaling
│   └── database.py         ← SQLite via SQLAlchemy
├── analytics\
│   ├── counter.py          ← Per-class object counting
│   ├── performance.py      ← FPS, CPU, GPU, RAM metrics
│   └── charts.py           ← Plotly chart builders
├── ui\
│   ├── theme.py            ← Dark CSS theme
│   ├── sidebar.py          ← Sidebar controls
│   └── dashboard.py        ← UI components
├── data\                   ← SQLite database (auto-created)
└── models\                 ← YOLOv8n weights (auto-downloaded)
```

---

## Running tests

```powershell
python -m pytest tests/ -v
```

160 tests, all passing.

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Object Detection | YOLOv8n (Ultralytics) |
| Multi-Object Tracking | ByteTrack (custom Kalman + Hungarian) |
| GPU Inference | PyTorch + CUDA |
| Video Capture | OpenCV |
| Dashboard | Streamlit |
| Charts | Plotly |
| Database | SQLite + SQLAlchemy |
| System Metrics | psutil + GPUtil |
