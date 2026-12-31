package com.assistive.yolodetector

import com.assistive.yolodetector.feedback.AnnouncementManager
import com.assistive.yolodetector.model.Detection
import com.assistive.yolodetector.model.SpatialObject
import com.assistive.yolodetector.model.Zone
import com.assistive.yolodetector.vision.DistanceEstimator
import com.assistive.yolodetector.vision.ZoneMapper
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NavigationLogicTest {

    @Test
    fun zoneMapperHandlesThirdsAndWideHazard() {
        val mapper = ZoneMapper(leftBoundary = 0.33f, rightBoundary = 0.67f)
        assertEquals(Zone.LEFT, mapper.mapDetection(Detection(0, "person", 0.9f, 10f, 50f, 100f, 200f), 640))
        assertEquals(Zone.AHEAD, mapper.mapDetection(Detection(0, "person", 0.9f, 250f, 50f, 390f, 200f), 640))
        assertEquals(Zone.RIGHT, mapper.mapDetection(Detection(0, "person", 0.9f, 500f, 50f, 630f, 200f), 640))
        assertEquals(Zone.AHEAD, mapper.mapDetection(Detection(12, "pothole", 0.9f, 0f, 200f, 380f, 300f), 640))
    }

    @Test
    fun distanceEstimatorComputesAndSuppresses() {
        val est = DistanceEstimator(focalLengthPx = 650f)
        val det = Detection(0, "person", 0.9f, 100f, 50f, 200f, 375f) // height 325 px -> 3.4m
        assertEquals(3.4f, est.estimate(det) ?: -1f, 0.05f)
        assertTrue(est.shouldSpeakDistance("person", 3.4f))
        assertEquals(false, est.shouldSpeakDistance("pothole", 2.0f))
    }

    @Test
    fun announcementManagerSuppressesRepeatsAndPrioritizesHazards() {
        var now = 0L
        val mgr = AnnouncementManager(
            cooldownMs = 5000L,
            hazardCooldownMs = 3000L,
            globalMinGapMs = 1500L,
            minPersistenceFrames = 2,
            maxPerFrame = 1,
            clockMs = { now }
        )

        val chair = SpatialObject(Detection(5, "chair", 0.9f, 0f, 0f, 40f, 100f), Zone.LEFT, 2.0f)
        val pothole = SpatialObject(Detection(12, "pothole", 0.9f, 200f, 200f, 400f, 300f), Zone.AHEAD, 3.0f)

        assertTrue(mgr.update(listOf(chair, pothole)).isEmpty()) // frame 1: persistence filter
        now += 100L
        val spoken = mgr.update(listOf(chair, pothole))
        assertEquals(1, spoken.size)
        assertEquals("pothole", spoken[0].className)
        assertTrue(spoken[0].interrupt)
        assertEquals("pothole ahead", spoken[0].text)

        now += 1000L
        assertTrue(mgr.update(listOf(pothole)).isEmpty()) // inside hazard cooldown
    }
}
