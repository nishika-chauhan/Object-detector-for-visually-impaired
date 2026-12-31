# Real-Time Object Detection for the Visually Impaired (Fine-Tuned YOLO26)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nishika-chauhan/Object-detector-for-visually-impaired/blob/main/notebooks/train_yolo26_colab.ipynb)

A transparent, local-first assistive prototype that detects navigation-critical objects from a webcam, reports whether each object is on the **left**, **ahead**, or **on the right**, estimates approximate **geometric distance**, and speaks prioritized alerts through an **offline text-to-speech** engine while suppressing repetitive announcements.

---

## Workflow Overview (GitHub + Google Drive + Colab + Local)

| Component | Responsibility |
| :--- | :--- |
| **GitHub** (this repo) | All source code, training/eval/export scripts, configs, `requirements*.txt`, tests, and documentation. |
| **Google Drive** | **Dataset only** (`MyDrive/ROD_YOLO26`) and **training outputs** (`MyDrive/ROD_YOLO26_runs/`). Never pushed to GitHub. |
| **Google Colab (T4 GPU)** | Clones/pulls the latest code from GitHub, mounts Google Drive, runs `scripts/train.py`, `scripts/evaluate.py`, and `scripts/export_model.py`, and writes checkpoints/ONNX exports back to Drive. |
| **Local Laptop (CPU-only)** | Clones this repo, drops `best.onnx` from Drive into `models/` (gitignored), and runs offline webcam inference & benchmarking. |
| **Android Mobile App (`android/`)** | Native Kotlin + Compose + CameraX + ONNX Runtime app running `best.onnx` on-device with offline TTS, haptics, and minimal hands-free TalkBack-accessible UI (APK built automatically via GitHub Actions). |

---

## Key Features

* **Fine-Tuned YOLO26n Primary Model** (+ optional **YOLO11n** comparison baseline) — exported to **ONNX Runtime** (and optional **OpenVINO**) for CPU-only laptops.
* **Option A 15-Class Navigation Schema** — `person`, `bicycle`, `car`, `motorcycle`, `bus`, `chair`, `bench`, `garbage_bin`, `pole`, `traffic_cone`, `stairs`, `manhole`, `pothole`, `curb`, `crosswalk` (ROD-Dataset backbone + Roboflow supplements).
* **Spatial Zone Mapping** — configurable **Left / Ahead / Right** corridors with corridor-overlap handling for ground hazards (`pothole`, `stairs`, `curb`, `manhole`, `crosswalk`).
* **Offline TTS & Anti-Repetition Engine** — threaded `pyttsx3` (Windows SAPI5 / Linux espeak) with persistence filtering, per-`(class, zone)` cooldowns, hazard priority interruption, approach-ratio triggers, and global pacing.
* **Geometric Pinhole Distance Baseline** — $d = \frac{f_{\text{px}} \cdot H_{\text{real}}}{h_{\text{px}}}$ with single-shot calibration and CSV error validation (`MAE`, `RMSE`, `MAPE`).
* **Evaluation & CPU Benchmark Suite** — held-out test metrics (`mAP@50`, `mAP@50-95`, precision, recall, F1, per-class `AP@50` plot) and full-pipeline CPU latency/FPS charts.

---

## Project Layout

```text
├── configs/
│   ├── default.yaml               # Runtime, zone, distance, TTS & anti-spam settings
│   ├── dataset_nav.yaml           # Unified 15-class dataset config
│   └── class_map.yaml             # Case-insensitive synonym mapping for merging Option A sources
├── models/
│   └── .gitkeep                   # Download best.onnx / best.pt from Drive here (gitignored)
├── notebooks/
│   └── train_yolo26_colab.ipynb   # Colab T4 runner (pulls from GitHub, reads/writes Drive)
├── src/assistive_detector/
│   ├── models.py                  # Shared dataclasses
│   ├── detector.py                # Unified YOLO (.pt / .onnx / OpenVINO) wrapper
│   ├── spatial.py                 # Left / Ahead / Right zone logic
│   ├── distance.py                # Pinhole baseline + calibration + validation metrics
│   ├── ann_manager.py             # Anti-repetition & hazard priority manager
│   ├── speech.py                  # Threaded offline pyttsx3 backend
│   └── pipeline.py                # Real-time webcam loop & CLI
├── scripts/
│   ├── train.py                   # Fine-tuning script (supports --resume for Colab disconnects)
│   ├── prepare_dataset.py         # Merge/remap ROD-Dataset + Roboflow supplements
│   ├── export_model.py            # Export .pt -> .onnx / OpenVINO
│   ├── calibrate_camera.py        # Focal-length calibration & CSV error validation
│   ├── evaluate.py                # Held-out test evaluation & AP@50 bar chart
│   └── benchmark_cpu.py           # Full-pipeline CPU FPS & latency comparison
├── tests/                         # Unit tests (no GPU or webcam required)
├── requirements.txt               # Local CPU runtime & evaluation dependencies
└── requirements-colab.txt         # Lightweight Colab GPU training/export dependencies
```

---

## Step-by-Step Guide

### 1. Train & Export on Google Colab (Free T4 GPU)

1. Push your code changes to GitHub (`main` branch).
2. Make sure your dataset is in Google Drive at **`MyDrive/ROD_YOLO26`**.
3. Click the **Open in Colab** badge at the top of this README (or open [`notebooks/train_yolo26_colab.ipynb`](notebooks/train_yolo26_colab.ipynb) directly in Colab from GitHub).
4. Set **Runtime → Change runtime type → T4 GPU** and run all cells.
   * **Step 1** clones/pulls the latest code from GitHub and installs `requirements-colab.txt`.
   * **Step 2–3** mount Google Drive, keep `MyDrive/ROD_YOLO26` read-only, and stage the dataset on fast local `/content/` SSD (handles a single YOLO dataset, `.zip` archives, or multiple sub-datasets merged via `scripts/prepare_dataset.py`).
   * **Step 4–5** run `scripts/train.py` for **YOLO26n** (and optional **YOLO11n** baseline), saving checkpoints & logs directly to `MyDrive/ROD_YOLO26_runs/` (supports `RESUME_LAST = True` after disconnects).
   * **Step 6–7** run `scripts/evaluate.py` and `scripts/export_model.py`, saving metrics, plots, `best.pt`, and `best.onnx` under **`MyDrive/ROD_YOLO26_runs/export/`**.

### 2. Run Locally on a CPU-Only Laptop

```bash
git clone https://github.com/nishika-chauhan/Object-detector-for-visually-impaired.git
cd Object-detector-for-visually-impaired

pip install -r requirements.txt
pip install -e .
```

Download `best.onnx` (and optionally `best.pt`) from **`MyDrive/ROD_YOLO26_runs/export/`** into **`models/`** (gitignored), then run:

```bash
# Real-time webcam detection (uses models/best.onnx; falls back to yolo26n.pt if absent)
python -m assistive_detector.pipeline

# Test on a video file or override model / image size
python -m assistive_detector.pipeline --model models/best.onnx --source sample_walk.mp4 --imgsz 640
python -m assistive_detector.pipeline --source sample_walk.mp4 --no-display
```

**Keyboard controls (preview window):** `Q` quit · `M` mute/unmute speech · `S` save snapshot to `outputs/snapshots/`.

### 3. Calibrate Geometric Distance Baseline

```bash
# Compute focal_length_px from one measured shot (e.g., 1.7m person at 2.0m = 320 px tall)
python scripts/calibrate_camera.py --known-distance 2.0 --real-height 1.70 --bbox-height 320

# Validate against measured CSV shots (columns: class_name,ground_truth_m,bbox_height_px)
python scripts/calibrate_camera.py --focal-length 650 --eval-csv shots.csv --output-json outputs/distance_eval.json
```

### 4. Benchmark CPU Speed & Run Tests

```bash
# Full-pipeline CPU speed comparison (YOLO26n vs YOLO11n)
python scripts/benchmark_cpu.py --models models/best.onnx yolo11n.pt --frames 60 --imgsz 640

# Unit tests (no camera or GPU required)
pytest
```

---

## Known Limitations

* **Dataset merge label gaps:** When merging heterogeneous datasets, an image from one source can contain an unlabeled object from another (e.g., an unannotated pothole in a ROD street image), which can reduce recall unless cleaned.
* **Geometric distance baseline:** Pinhole height projection assumes upright, unoccluded objects of typical height and is unreliable on flat ground markings (`crosswalk`, `pothole`); numeric distance speech for those classes is suppressed by default in `configs/default.yaml`.
