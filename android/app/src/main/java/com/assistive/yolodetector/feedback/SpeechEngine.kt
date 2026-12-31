package com.assistive.yolodetector.feedback

import android.content.Context
import android.speech.tts.TextToSpeech
import android.util.Log
import com.assistive.yolodetector.model.Announcement
import java.io.Closeable
import java.util.Locale

/**
 * Offline Android TextToSpeech wrapper.
 * Prefers offline/local synthesis with zero network calls and immediately flushes
 * stale speech when an urgent hazard appears ahead.
 */
class SpeechEngine(context: Context) : TextToSpeech.OnInitListener, Closeable {

    private var tts: TextToSpeech? = TextToSpeech(context.applicationContext, this)

    @Volatile
    private var ready: Boolean = false

    @Volatile
    var muted: Boolean = false

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val result = tts?.setLanguage(Locale.US)
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                Log.w(TAG, "Locale.US missing; keeping device default offline voice")
            }
            tts?.setSpeechRate(1.08f)
            tts?.setPitch(1.0f)
            ready = true
        } else {
            Log.e(TAG, "Android TextToSpeech initialization failed with status=$status")
        }
    }

    fun speakAnnouncement(announcement: Announcement) {
        if (!ready || muted) return
        val mode = if (announcement.interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts?.speak(announcement.text, mode, null, "det_${announcement.timestampMs}_${announcement.className}")
    }

    fun speakSystemMessage(text: String, interrupt: Boolean = true) {
        if (!ready || muted) return
        val mode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts?.speak(text, mode, null, "sys_${System.currentTimeMillis()}")
    }

    fun stopSpeaking() {
        tts?.stop()
    }

    override fun close() {
        ready = false
        tts?.stop()
        tts?.shutdown()
        tts = null
    }

    companion object {
        private const val TAG = "SpeechEngine"
    }
}
