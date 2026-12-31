package com.assistive.yolodetector

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import com.assistive.yolodetector.camera.FrameAnalyzer
import com.assistive.yolodetector.feedback.AnnouncementManager
import com.assistive.yolodetector.feedback.HapticFeedback
import com.assistive.yolodetector.feedback.SpeechEngine
import com.assistive.yolodetector.model.DetectorUiState
import com.assistive.yolodetector.ui.AssistiveScreen
import com.assistive.yolodetector.vision.DistanceEstimator
import com.assistive.yolodetector.vision.YoloOnnxDetector
import com.assistive.yolodetector.vision.ZoneMapper
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Single-activity hands-free Android app:
 *  - Auto-requests camera permission and auto-starts rear-camera guidance on launch.
 *  - Loads imported `best.onnx` (from Google Drive) or bundled `assets/best.onnx`.
 *  - Speaks prioritized Left / Ahead / Right alerts offline with haptic urgency cues.
 */
class MainActivity : ComponentActivity() {

    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private lateinit var speechEngine: SpeechEngine
    private lateinit var haptics: HapticFeedback

    private val zoneMapper = ZoneMapper()
    private val distanceEstimator = DistanceEstimator()
    private val announcementManager = AnnouncementManager(distanceEstimator = distanceEstimator)

    private var previewView: PreviewView? = null
    private var frameAnalyzer: FrameAnalyzer? = null
    private var detector: YoloOnnxDetector? = null
    private var cameraStarted = false

    private var uiState by mutableStateOf(DetectorUiState())

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        uiState = uiState.copy(hasCameraPermission = granted)
        if (granted) {
            bindCameraIfReady()
            if (uiState.modelLoaded) {
                setRunning(true, announce = true)
            }
        } else {
            speechEngine.speakSystemMessage("Camera permission denied. Tap Enable Camera to try again.")
        }
    }

    private val modelPickerLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            importModelFromUri(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        speechEngine = SpeechEngine(this)
        haptics = HapticFeedback(this)

        val hasCam = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        uiState = uiState.copy(hasCameraPermission = hasCam)

        // Load bundled or previously imported ONNX model on a background thread
        cameraExecutor.execute {
            val loaded = YoloOnnxDetector.loadFromAppOrAssets(this)
            runOnUiThread {
                if (loaded != null) {
                    detector = loaded.first
                    frameAnalyzer?.detector = loaded.first
                    uiState = uiState.copy(
                        modelLoaded = true,
                        modelLabel = loaded.second,
                        lastAnnouncement = "Ready"
                    )
                    if (uiState.hasCameraPermission) {
                        setRunning(true, announce = true)
                    }
                } else {
                    uiState = uiState.copy(
                        modelLoaded = false,
                        modelLabel = "No best.onnx model yet",
                        lastAnnouncement = "Tap Model to import best.onnx"
                    )
                    speechEngine.speakSystemMessage(
                        "No model loaded. Tap the screen to import best dot o n n x from your phone."
                    )
                }
            }
        }

        setContent {
            AssistiveScreen(
                state = uiState,
                previewViewProvider = { pv ->
                    previewView = pv
                    bindCameraIfReady()
                },
                onToggleRunning = {
                    if (uiState.modelLoaded && uiState.hasCameraPermission) {
                        setRunning(!uiState.isRunning, announce = true)
                    }
                },
                onRequestPermission = {
                    cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                },
                onImportModel = {
                    modelPickerLauncher.launch(arrayOf("*/*"))
                },
                onTogglePreview = {
                    haptics.confirmToggle()
                    val next = !uiState.showPreview
                    uiState = uiState.copy(showPreview = next)
                    speechEngine.speakSystemMessage(if (next) "Camera preview shown" else "Voice only mode")
                }
            )
        }

        if (!hasCam) {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun setRunning(active: Boolean, announce: Boolean) {
        uiState = uiState.copy(isRunning = active)
        frameAnalyzer?.isActive = active
        if (!active) {
            speechEngine.stopSpeaking()
            announcementManager.reset()
        }
        haptics.confirmToggle()
        if (announce) {
            speechEngine.speakSystemMessage(if (active) "Guidance started" else "Guidance paused")
        }
    }

    private fun importModelFromUri(uri: Uri) {
        uiState = uiState.copy(modelLabel = "Importing model…")
        cameraExecutor.execute {
            val tempFile = File(filesDir, "${YoloOnnxDetector.IMPORTED_MODEL_FILE}.tmp")
            val targetFile = File(filesDir, YoloOnnxDetector.IMPORTED_MODEL_FILE)
            try {
                contentResolver.openInputStream(uri)?.use { input ->
                    tempFile.outputStream().use { output -> input.copyTo(output) }
                } ?: error("Could not read selected file")

                if (tempFile.length() == 0L) {
                    error("Selected file is empty")
                }

                // Validate with ONNX Runtime before replacing any previously working model
                val validated = YoloOnnxDetector.loadFromFile(this, tempFile)
                validated.first.close()

                if (targetFile.exists() && !targetFile.delete()) {
                    error("Could not replace existing model file")
                }
                if (!tempFile.renameTo(targetFile)) {
                    tempFile.copyTo(targetFile, overwrite = true)
                    tempFile.delete()
                }

                val loaded = YoloOnnxDetector.loadFromFile(this, targetFile)
                val oldDetector = detector
                detector = loaded.first
                frameAnalyzer?.detector = loaded.first
                oldDetector?.close()
                announcementManager.reset()

                runOnUiThread {
                    uiState = uiState.copy(
                        modelLoaded = true,
                        modelLabel = loaded.second,
                        lastAnnouncement = "Model loaded"
                    )
                    if (uiState.hasCameraPermission) {
                        setRunning(true, announce = false)
                    }
                    speechEngine.speakSystemMessage("Model loaded. Guidance started.")
                }
            } catch (e: Exception) {
                if (tempFile.exists()) tempFile.delete()
                runOnUiThread {
                    uiState = uiState.copy(
                        modelLabel = if (detector != null) "Import failed (kept previous)" else "Import failed",
                        lastAnnouncement = e.message ?: "Invalid ONNX file"
                    )
                    speechEngine.speakSystemMessage("Could not load that model file.")
                }
            }
        }
    }

    private fun bindCameraIfReady() {
        val pv = previewView ?: return
        if (!uiState.hasCameraPermission || cameraStarted) return
        cameraStarted = true

        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(pv.surfaceProvider)
            }

            val analyzer = FrameAnalyzer(
                detector = detector,
                zoneMapper = zoneMapper,
                distanceEstimator = distanceEstimator,
                announcementManager = announcementManager,
                isActive = uiState.isRunning
            ) { announcements, fps ->
                announcements.forEach { ann ->
                    speechEngine.speakAnnouncement(ann)
                    haptics.trigger(ann)
                }
                val latest = announcements.lastOrNull()
                runOnUiThread {
                    uiState = if (latest != null) {
                        uiState.copy(
                            lastAnnouncement = latest.text,
                            lastZone = latest.zone,
                            lastIsHazard = latest.isHazard,
                            fps = fps
                        )
                    } else {
                        uiState.copy(fps = fps)
                    }
                }
            }
            frameAnalyzer = analyzer

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(cameraExecutor, analyzer) }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageAnalysis
                )
            } catch (_: Exception) {
                cameraStarted = false
                speechEngine.speakSystemMessage("Could not start the rear camera.")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onDestroy() {
        super.onDestroy()
        frameAnalyzer?.isActive = false
        cameraExecutor.execute {
            detector?.close()
            detector = null
        }
        cameraExecutor.shutdown()
        speechEngine.close()
    }
}
