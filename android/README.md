# VisionGuide — Android Mobile App (Kotlin + CameraX + ONNX Runtime)

A minimal, hands-free, offline Android assistive navigation app powered by your fine-tuned **YOLO26n** (or **YOLO11n**) `best.onnx` model exported from Google Colab.

## Accessibility & UX Design

* **Minimal Hands-Free Mode:** Auto-requests rear camera permission and auto-starts guidance immediately on launch when a model is present.
* **Voice-Only High-Contrast Screen:** Pure black (`#000000`) OLED-friendly background with safety-yellow (`#FFD600`) controls and hazard-red (`#FF3D00`) alert border. Optional **SHOW CAM / HIDE CAM** toggle for sighted helpers or demos.
* **Huge Primary Tap Target:** Most of the screen acts as a single **START / PAUSE** button with explicit Android **TalkBack** semantics (`Role.Button`, `stateDescription`, `contentDescription`).
* **Offline Speech & Haptics:**
  * Uses Android's built-in offline `TextToSpeech` (urgent hazards ahead use `QUEUE_FLUSH` to interrupt stale speech).
  * Distinct vibration patterns: triple strong pulse (urgent hazard ahead), double medium pulse (hazard left/right), single soft tap (non-hazard ahead).
* **No Models Committed to GitHub:** Either place `best.onnx` in `android/app/src/main/assets/best.onnx` before building, **or** tap **MODEL** inside the app to import `best.onnx` directly from your phone storage / Google Drive download (copied once to private app storage for 100% offline use).

## Supported ONNX Models

`YoloOnnxDetector.kt` automatically detects **both** Ultralytics ONNX output formats:
* **YOLO26 end-to-end NMS-free:** `[1, N, 6]` (`x1, y1, x2, y2, conf, class_id`)
* **Classic raw YOLO (e.g., YOLO11 / `end2end=False`):** `[1, 4 + num_classes, anchors]` with built-in Kotlin NMS

Class names are read automatically from ONNX metadata (`names`) when embedded by Ultralytics, falling back to `app/src/main/assets/labels.txt`.

## Building the APK

### Option 1: Free Cloud Build via GitHub Actions (No Android Studio Required)
1. Push the repo to GitHub (`main` branch).
2. Open **Actions → Build Android APK** and download the **`VisionGuide-debug-apk`** artifact (`app-debug.apk`).
3. Install `app-debug.apk` on your Android phone (Android 8.0 / API 26+).
4. Download `best.onnx` from **`MyDrive/ROD_YOLO26_runs/export/best.onnx`** onto your phone, open VisionGuide, and tap **MODEL** to import it once.

### Option 2: Build Locally in Android Studio
1. Open the `android/` directory in Android Studio (JDK 17, Android SDK 35).
2. *(Optional)* Copy `best.onnx` into `android/app/src/main/assets/best.onnx`.
3. Run on a physical Android phone via USB debugging or build **Build → Build Bundle(s) / APK(s) → Build APK(s)**.
