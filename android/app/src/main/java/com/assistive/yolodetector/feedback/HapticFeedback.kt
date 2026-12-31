package com.assistive.yolodetector.feedback

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import com.assistive.yolodetector.model.Announcement
import com.assistive.yolodetector.model.Zone

/**
 * Distinct tactile vibration patterns so users can feel urgency even in loud traffic:
 *  - Urgent hazard ahead: triple strong pulse
 *  - Hazard left / right: double medium pulse
 *  - Regular obstacle ahead: single subtle tap
 */
class HapticFeedback(context: Context) {

    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val manager = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
        manager?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }

    fun trigger(announcement: Announcement) {
        val v = vibrator ?: return
        if (!v.hasVibrator()) return

        when {
            announcement.interrupt -> vibratePattern(
                longArrayOf(0, 110, 60, 110, 60, 160),
                intArrayOf(0, 255, 0, 255, 0, 255)
            )
            announcement.isHazard -> vibratePattern(
                longArrayOf(0, 90, 70, 90),
                intArrayOf(0, 190, 0, 190)
            )
            announcement.zone == Zone.AHEAD -> vibrateOneShot(60, 120)
        }
    }

    fun confirmToggle() {
        val v = vibrator ?: return
        if (!v.hasVibrator()) return
        vibrateOneShot(45, 160)
    }

    private fun vibrateOneShot(durationMs: Long, amplitude: Int) {
        vibrator?.vibrate(VibrationEffect.createOneShot(durationMs, amplitude))
    }

    private fun vibratePattern(timings: LongArray, amplitudes: IntArray) {
        vibrator?.vibrate(VibrationEffect.createWaveform(timings, amplitudes, -1))
    }
}
