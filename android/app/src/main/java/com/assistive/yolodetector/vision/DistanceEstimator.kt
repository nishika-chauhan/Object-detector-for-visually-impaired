package com.assistive.yolodetector.vision

import com.assistive.yolodetector.model.Detection
import kotlin.math.roundToInt

/**
 * Mirrors src/assistive_detector/distance.py:
 * Lightweight geometric pinhole baseline: d = (focalLengthPx * realHeightM) / bboxHeightPx.
 */
class DistanceEstimator(
    private val enabled: Boolean = true,
    private val focalLengthPx: Float = 650f,
    private val minDistanceM: Float = 0.3f,
    private val maxDistanceM: Float = 25f,
    private val heightPriorsM: Map<String, Float> = DEFAULT_HEIGHT_PRIORS_M,
    private val suppressDistanceInSpeech: Set<String> = DEFAULT_SUPPRESSED_CLASSES
) {
    fun estimate(detection: Detection): Float? {
        if (!enabled) return null
        val realH = heightPriorsM[detection.className.trim().lowercase()] ?: return null
        val boxH = detection.height
        if (boxH < 2f) return null
        val dist = ((focalLengthPx * realH) / boxH).coerceIn(minDistanceM, maxDistanceM)
        return (dist * 100f).roundToInt() / 100f
    }

    fun shouldSpeakDistance(className: String, distanceM: Float?): Boolean {
        if (!enabled || distanceM == null) return false
        return className.trim().lowercase() !in suppressDistanceInSpeech
    }

    companion object {
        val DEFAULT_HEIGHT_PRIORS_M = mapOf(
            "person" to 1.70f,
            "bicycle" to 1.05f,
            "car" to 1.50f,
            "motorcycle" to 1.15f,
            "bus" to 3.00f,
            "chair" to 0.85f,
            "bench" to 0.80f,
            "garbage_bin" to 0.90f,
            "pole" to 2.50f,
            "traffic_cone" to 0.70f,
            "stairs" to 1.20f,
            "manhole" to 0.60f,
            "pothole" to 0.40f,
            "curb" to 0.18f,
            "crosswalk" to 2.50f
        )

        val DEFAULT_SUPPRESSED_CLASSES = setOf("crosswalk", "pothole")
    }
}
