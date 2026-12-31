package com.assistive.yolodetector.model

enum class Zone(val spokenLabel: String, val shortLabel: String) {
    LEFT("on the left", "LEFT"),
    AHEAD("ahead", "AHEAD"),
    RIGHT("on the right", "RIGHT")
}

data class Detection(
    val classId: Int,
    val className: String,
    val confidence: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float
) {
    val width: Float get() = (x2 - x1).coerceAtLeast(0f)
    val height: Float get() = (y2 - y1).coerceAtLeast(0f)
    val centerX: Float get() = 0.5f * (x1 + x2)
    val centerY: Float get() = 0.5f * (y1 + y2)
}

data class SpatialObject(
    val detection: Detection,
    val zone: Zone,
    val distanceM: Float?
) {
    val className: String get() = detection.className
    val confidence: Float get() = detection.confidence
}

data class Announcement(
    val text: String,
    val className: String,
    val zone: Zone,
    val priority: Int,
    val distanceM: Float?,
    val timestampMs: Long,
    val interrupt: Boolean,
    val isHazard: Boolean
)

data class DetectorUiState(
    val isRunning: Boolean = false,
    val hasCameraPermission: Boolean = false,
    val modelLoaded: Boolean = false,
    val modelLabel: String = "No model loaded",
    val lastAnnouncement: String = "Waiting to start",
    val lastZone: Zone? = null,
    val lastIsHazard: Boolean = false,
    val fps: Float = 0f,
    val showPreview: Boolean = false
)
