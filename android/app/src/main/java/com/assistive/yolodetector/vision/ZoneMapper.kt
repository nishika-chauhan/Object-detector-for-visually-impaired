package com.assistive.yolodetector.vision

import com.assistive.yolodetector.model.Detection
import com.assistive.yolodetector.model.Zone
import kotlin.math.max
import kotlin.math.min

/**
 * Mirrors src/assistive_detector/spatial.py:
 * Maps each detection to LEFT, AHEAD, or RIGHT using configurable frame thirds,
 * with corridor-overlap protection for ground hazards directly in front.
 */
class ZoneMapper(
    private val leftBoundary: Float = 0.33f,
    private val rightBoundary: Float = 0.67f,
    private val groundAnchoredClasses: Set<String> = DEFAULT_GROUND_HAZARDS
) {
    init {
        require(leftBoundary > 0f && leftBoundary < rightBoundary && rightBoundary < 1f) {
            "Boundaries must satisfy 0 < left < right < 1"
        }
    }

    fun mapPoint(xPx: Float, frameWidth: Int): Zone {
        require(frameWidth > 0) { "frameWidth must be positive" }
        val normX = (xPx / frameWidth.toFloat()).coerceIn(0f, 1f)
        return when {
            normX < leftBoundary -> Zone.LEFT
            normX > rightBoundary -> Zone.RIGHT
            else -> Zone.AHEAD
        }
    }

    fun mapDetection(detection: Detection, frameWidth: Int): Zone {
        require(frameWidth > 0) { "frameWidth must be positive" }
        val cls = detection.className.trim().lowercase()
        if (cls in groundAnchoredClasses) {
            val leftPx = leftBoundary * frameWidth
            val rightPx = rightBoundary * frameWidth
            val overlap = max(0f, min(detection.x2, rightPx) - max(detection.x1, leftPx))
            val corridorWidth = max(1f, rightPx - leftPx)
            if (overlap / corridorWidth >= 0.5f) {
                return Zone.AHEAD
            }
        }
        return mapPoint(detection.centerX, frameWidth)
    }

    companion object {
        val DEFAULT_GROUND_HAZARDS = setOf("pothole", "stairs", "curb", "manhole", "crosswalk")
    }
}
