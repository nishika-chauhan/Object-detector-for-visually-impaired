package com.assistive.yolodetector.feedback

import com.assistive.yolodetector.model.Announcement
import com.assistive.yolodetector.model.SpatialObject
import com.assistive.yolodetector.model.Zone
import com.assistive.yolodetector.vision.DistanceEstimator
import kotlin.math.roundToInt

/**
 * Mirrors src/assistive_detector/ann_manager.py:
 * Reduces repetitive spoken alerts via persistence filtering, per-(class, zone) cooldowns,
 * approach-ratio early re-announcements, global pacing, and hazard priority ranking.
 */
class AnnouncementManager(
    private val cooldownMs: Long = 5_000L,
    private val hazardCooldownMs: Long = 3_000L,
    private val globalMinGapMs: Long = 1_800L,
    private val approachRatioThreshold: Float = 0.35f,
    private val maxAnnounceDistanceM: Float = 10f,
    private val maxPerFrame: Int = 2,
    private val minPersistenceFrames: Int = 2,
    private val hazardPriorityThreshold: Int = 8,
    private val classPriority: Map<String, Int> = DEFAULT_PRIORITY,
    private val defaultPriority: Int = 3,
    private val distanceEstimator: DistanceEstimator = DistanceEstimator(),
    private val clockMs: () -> Long = { android.os.SystemClock.elapsedRealtime() }
) {
    private data class HistoryEntry(val lastSpokenAtMs: Long, val lastDistanceM: Float?)

    private val history = HashMap<Pair<String, Zone>, HistoryEntry>()
    private val persistence = HashMap<Pair<String, Zone>, Int>()
    private var lastAnySpokenAtMs: Long = Long.MIN_VALUE / 2

    fun reset() {
        history.clear()
        persistence.clear()
        lastAnySpokenAtMs = Long.MIN_VALUE / 2
    }

    fun update(objects: List<SpatialObject>): List<Announcement> {
        val now = clockMs()

        // Keep closest (or highest-confidence) instance per (class, zone)
        val bestByKey = LinkedHashMap<Pair<String, Zone>, SpatialObject>()
        for (obj in objects) {
            if (obj.distanceM != null && obj.distanceM > maxAnnounceDistanceM) continue
            val key = obj.className.trim().lowercase() to obj.zone
            val prev = bestByKey[key]
            if (prev == null) {
                bestByKey[key] = obj
            } else if (obj.distanceM != null && prev.distanceM != null) {
                if (obj.distanceM < prev.distanceM) bestByKey[key] = obj
            } else if (obj.confidence > prev.confidence) {
                bestByKey[key] = obj
            }
        }

        // Update consecutive-frame persistence counts
        persistence.keys.retainAll(bestByKey.keys)
        for (key in bestByKey.keys) {
            persistence[key] = (persistence[key] ?: 0) + 1
        }

        // Rank: priority desc, ahead first, closest first, confidence desc
        val ranked = bestByKey.entries.sortedWith(
            compareBy(
                { -(classPriority[it.key.first] ?: defaultPriority) },
                { if (it.key.second == Zone.AHEAD) 0 else 1 },
                { it.value.distanceM ?: 999f },
                { -it.value.confidence }
            )
        )

        val emitted = ArrayList<Announcement>()
        for ((key, obj) in ranked) {
            val (clsName, zone) = key
            if ((persistence[key] ?: 0) < minPersistenceFrames) continue

            val priority = classPriority[clsName] ?: defaultPriority
            val isHazard = priority >= hazardPriorityThreshold
            val cooldown = if (isHazard) hazardCooldownMs else cooldownMs

            val entry = history[key]
            val approaching = isApproaching(entry?.lastDistanceM, obj.distanceM)
            if (entry != null && (now - entry.lastSpokenAtMs) < cooldown && !approaching) {
                continue
            }

            if (!isHazard && (now - lastAnySpokenAtMs) < globalMinGapMs) continue
            if (emitted.size >= maxPerFrame) continue

            val includeDist = distanceEstimator.shouldSpeakDistance(clsName, obj.distanceM)
            val text = formatPhrase(clsName, zone, obj.distanceM, includeDist)
            emitted.add(
                Announcement(
                    text = text,
                    className = clsName,
                    zone = zone,
                    priority = priority,
                    distanceM = obj.distanceM,
                    timestampMs = now,
                    interrupt = isHazard && (zone == Zone.AHEAD || approaching),
                    isHazard = isHazard
                )
            )
            history[key] = HistoryEntry(now, obj.distanceM)
            lastAnySpokenAtMs = now
        }
        return emitted
    }

    private fun isApproaching(prevDist: Float?, currDist: Float?): Boolean {
        if (prevDist == null || currDist == null || prevDist <= 0f) return false
        return (prevDist - currDist) / prevDist >= approachRatioThreshold
    }

    companion object {
        val DEFAULT_PRIORITY = mapOf(
            "pothole" to 10,
            "stairs" to 10,
            "manhole" to 10,
            "car" to 9,
            "bus" to 9,
            "motorcycle" to 8,
            "curb" to 8,
            "bicycle" to 7,
            "pole" to 6,
            "traffic_cone" to 6,
            "crosswalk" to 6,
            "person" to 5,
            "garbage_bin" to 4,
            "bench" to 4,
            "chair" to 4
        )

        fun formatPhrase(
            className: String,
            zone: Zone,
            distanceM: Float?,
            includeDistance: Boolean
        ): String {
            val label = className.replace('_', ' ').trim()
            return if (includeDistance && distanceM != null) {
                val distText = if (distanceM < 1.5f) {
                    "about 1 meter"
                } else {
                    "about ${distanceM.roundToInt()} meters"
                }
                "$label ${zone.spokenLabel}, $distText"
            } else {
                "$label ${zone.spokenLabel}"
            }
        }
    }
}
