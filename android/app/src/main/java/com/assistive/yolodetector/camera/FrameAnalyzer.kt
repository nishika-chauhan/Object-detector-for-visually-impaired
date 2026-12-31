package com.assistive.yolodetector.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.assistive.yolodetector.feedback.AnnouncementManager
import com.assistive.yolodetector.model.Announcement
import com.assistive.yolodetector.model.SpatialObject
import com.assistive.yolodetector.vision.DistanceEstimator
import com.assistive.yolodetector.vision.YoloOnnxDetector
import com.assistive.yolodetector.vision.ZoneMapper

/**
 * CameraX ImageAnalysis consumer that rotates each rear-camera frame upright,
 * runs on-device YOLO ONNX inference, maps spatial zones + geometric distance,
 * and emits deduplicated announcements off the UI thread.
 */
class FrameAnalyzer(
    @Volatile var detector: YoloOnnxDetector?,
    private val zoneMapper: ZoneMapper,
    private val distanceEstimator: DistanceEstimator,
    private val announcementManager: AnnouncementManager,
    @Volatile var isActive: Boolean,
    private val onResult: (announcements: List<Announcement>, fps: Float) -> Unit
) : ImageAnalysis.Analyzer {

    private var fpsEma = 0f

    override fun analyze(image: ImageProxy) {
        try {
            val activeDetector = detector
            if (!isActive || activeDetector == null) return

            val t0 = SystemClock.elapsedRealtime()
            val rawBitmap = image.toBitmap()
            val uprightBitmap = rotateIfNeeded(rawBitmap, image.imageInfo.rotationDegrees)
            try {
                val detections = activeDetector.detect(uprightBitmap)
                val frameWidth = uprightBitmap.width

                val spatialObjects = detections.map { det ->
                    SpatialObject(
                        detection = det,
                        zone = zoneMapper.mapDetection(det, frameWidth),
                        distanceM = distanceEstimator.estimate(det)
                    )
                }
                val announcements = announcementManager.update(spatialObjects)

                val dtMs = (SystemClock.elapsedRealtime() - t0).coerceAtLeast(1L)
                val instFps = 1000f / dtMs.toFloat()
                fpsEma = if (fpsEma == 0f) instFps else (0.85f * fpsEma + 0.15f * instFps)
                onResult(announcements, fpsEma)
            } finally {
                uprightBitmap.recycle()
            }
        } finally {
            image.close()
        }
    }

    private fun rotateIfNeeded(bitmap: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated != bitmap) bitmap.recycle()
        return rotated
    }
}
