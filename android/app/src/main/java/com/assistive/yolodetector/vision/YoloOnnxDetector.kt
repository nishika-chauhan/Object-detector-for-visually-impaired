package com.assistive.yolodetector.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.util.Log
import com.assistive.yolodetector.model.Detection
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * On-device ONNX Runtime detector supporting BOTH:
 *  - YOLO26 end-to-end NMS-free output: [1, N, 6]  -> (x1, y1, x2, y2, conf, classId)
 *  - Classic raw YOLO output:           [1, 4+C, A] -> (xc, yc, w, h, clsScores...) + Kotlin NMS
 *
 * Class labels are loaded from ONNX metadata ("names") when embedded by Ultralytics,
 * otherwise falling back to assets/labels.txt.
 */
class YoloOnnxDetector(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val inputName: String,
    private val inputSize: Int,
    private val classNames: List<String>,
    private val confThreshold: Float = 0.35f,
    private val iouThreshold: Float = 0.45f,
    private val maxDetections: Int = 20
) : Closeable {

    private val letterboxBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxBitmap)
    private val pixels = IntArray(inputSize * inputSize)
    private val inputFloatBuffer = FloatBuffer.allocate(3 * inputSize * inputSize)
    private val drawMatrix = Matrix()

    @Synchronized
    fun detect(source: Bitmap): List<Detection> {
        val srcW = source.width
        val srcH = source.height
        if (srcW <= 0 || srcH <= 0) return emptyList()

        // 1. Letterbox resize preserving aspect ratio (114 grey padding matches Ultralytics)
        val scale = min(inputSize.toFloat() / srcW, inputSize.toFloat() / srcH)
        val newW = srcW * scale
        val newH = srcH * scale
        val padX = (inputSize - newW) * 0.5f
        val padY = (inputSize - newH) * 0.5f

        letterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        drawMatrix.reset()
        drawMatrix.postScale(scale, scale)
        drawMatrix.postTranslate(padX, padY)
        letterboxCanvas.drawBitmap(source, drawMatrix, null)

        // 2. Pack RGB [0..1] in NCHW layout into reusable FloatBuffer
        letterboxBitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        val hw = inputSize * inputSize
        val arr = inputFloatBuffer.array()
        var idx = 0
        while (idx < hw) {
            val px = pixels[idx]
            arr[idx] = ((px shr 16) and 0xFF) / 255f           // R
            arr[hw + idx] = ((px shr 8) and 0xFF) / 255f       // G
            arr[2 * hw + idx] = (px and 0xFF) / 255f           // B
            idx++
        }
        inputFloatBuffer.rewind()

        // 3. Run ONNX Runtime inference
        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        val rawDetections = OnnxTensor.createTensor(env, inputFloatBuffer, shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { outputs ->
                val outValue = outputs[0].value
                decodeOutput(outValue, scale, padX, padY, srcW, srcH)
            }
        }
        return rawDetections
    }

    private fun decodeOutput(
        outValue: Any,
        scale: Float,
        padX: Float,
        padY: Float,
        srcW: Int,
        srcH: Int
    ): List<Detection> {
        val batch = outValue as? Array<*> ?: return emptyList()
        if (batch.isEmpty()) return emptyList()
        val matrix = batch[0] as? Array<*> ?: return emptyList()
        if (matrix.isEmpty()) return emptyList()

        val rows = matrix.size
        val firstRow = matrix[0] as? FloatArray ?: return emptyList()
        val cols = firstRow.size

        // YOLO26 end-to-end NMS-free output: [N, 6] => [x1, y1, x2, y2, conf, classId]
        if (cols == 6 && rows >= 1) {
            val results = ArrayList<Detection>(min(rows, maxDetections))
            for (r in 0 until rows) {
                val row = matrix[r] as FloatArray
                val conf = row[4]
                if (conf < confThreshold) continue
                val cid = row[5].toInt()
                val x1 = ((row[0] - padX) / scale).coerceIn(0f, srcW.toFloat())
                val y1 = ((row[1] - padY) / scale).coerceIn(0f, srcH.toFloat())
                val x2 = ((row[2] - padX) / scale).coerceIn(0f, srcW.toFloat())
                val y2 = ((row[3] - padY) / scale).coerceIn(0f, srcH.toFloat())
                if (x2 <= x1 || y2 <= y1) continue
                results.add(Detection(cid, labelFor(cid), conf, x1, y1, x2, y2))
            }
            results.sortByDescending { it.confidence }
            return if (results.size > maxDetections) results.subList(0, maxDetections) else results
        }

        // Classic raw YOLO output: [4 + numClasses, numAnchors] -> decode + NMS
        val numClasses = rows - 4
        if (numClasses <= 0 || cols <= 0) return emptyList()
        val xs = matrix[0] as FloatArray
        val ys = matrix[1] as FloatArray
        val ws = matrix[2] as FloatArray
        val hs = matrix[3] as FloatArray

        val candidates = ArrayList<Detection>()
        for (a in 0 until cols) {
            var bestScore = confThreshold
            var bestClass = -1
            for (c in 0 until numClasses) {
                val score = (matrix[4 + c] as FloatArray)[a]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestClass < 0) continue

            val cx = xs[a]
            val cy = ys[a]
            val halfW = ws[a] * 0.5f
            val halfH = hs[a] * 0.5f
            val x1 = (((cx - halfW) - padX) / scale).coerceIn(0f, srcW.toFloat())
            val y1 = (((cy - halfH) - padY) / scale).coerceIn(0f, srcH.toFloat())
            val x2 = (((cx + halfW) - padX) / scale).coerceIn(0f, srcW.toFloat())
            val y2 = (((cy + halfH) - padY) / scale).coerceIn(0f, srcH.toFloat())
            if (x2 <= x1 || y2 <= y1) continue
            candidates.add(Detection(bestClass, labelFor(bestClass), bestScore, x1, y1, x2, y2))
        }
        return applyNms(candidates)
    }

    private fun applyNms(candidates: MutableList<Detection>): List<Detection> {
        candidates.sortByDescending { it.confidence }
        val kept = ArrayList<Detection>(maxDetections)
        val suppressed = BooleanArray(candidates.size)

        for (i in candidates.indices) {
            if (suppressed[i]) continue
            val a = candidates[i]
            kept.add(a)
            if (kept.size >= maxDetections) break
            for (j in i + 1 until candidates.size) {
                if (suppressed[j]) continue
                val b = candidates[j]
                if (a.classId == b.classId && iou(a, b) > iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }

    private fun iou(a: Detection, b: Detection): Float {
        val interX1 = max(a.x1, b.x1)
        val interY1 = max(a.y1, b.y1)
        val interX2 = min(a.x2, b.x2)
        val interY2 = min(a.y2, b.y2)
        val interArea = max(0f, interX2 - interX1) * max(0f, interY2 - interY1)
        if (interArea <= 0f) return 0f
        val union = a.width * a.height + b.width * b.height - interArea
        return if (union > 0f) interArea / union else 0f
    }

    private fun labelFor(classId: Int): String =
        if (classId in classNames.indices) classNames[classId] else "object $classId"

    override fun close() {
        session.close()
        letterboxBitmap.recycle()
    }

    companion object {
        private const val TAG = "YoloOnnxDetector"
        const val DEFAULT_MODEL_ASSET = "best.onnx"
        const val IMPORTED_MODEL_FILE = "best.onnx"

        /**
         * Validate and load an ONNX model directly from a file path (avoids doubling RAM).
         */
        fun loadFromFile(context: Context, modelFile: File): Pair<YoloOnnxDetector, String> {
            val env = OrtEnvironment.getEnvironment()
            val fallbackLabels = loadLabelsAsset(context)
            val detector = createFromFile(env, modelFile, fallbackLabels)
            return detector to "Imported: ${modelFile.name}"
        }

        /**
         * Try loading an imported model from app internal storage first (downloaded from Drive),
         * then fall back to assets/best.onnx if bundled into the APK.
         */
        fun loadFromAppOrAssets(context: Context): Pair<YoloOnnxDetector, String>? {
            val env = OrtEnvironment.getEnvironment()
            val internalModel = File(context.filesDir, IMPORTED_MODEL_FILE)
            val fallbackLabels = loadLabelsAsset(context)

            if (internalModel.exists() && internalModel.length() > 0L) {
                return try {
                    val detector = createFromFile(env, internalModel, fallbackLabels)
                    detector to "Imported: ${internalModel.name}"
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to load imported model", e)
                    null
                }
            }

            return try {
                val assetBytes = context.assets.open(DEFAULT_MODEL_ASSET).use { it.readBytes() }
                val detector = createFromBytes(env, assetBytes, fallbackLabels)
                detector to "Bundled: $DEFAULT_MODEL_ASSET"
            } catch (_: Exception) {
                null
            }
        }

        private fun createSessionOptions(): OrtSession.SessionOptions =
            OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
            }

        private fun createFromFile(
            env: OrtEnvironment,
            modelFile: File,
            fallbackLabels: List<String>
        ): YoloOnnxDetector {
            val session = env.createSession(modelFile.absolutePath, createSessionOptions())
            return buildDetector(env, session, fallbackLabels)
        }

        private fun createFromBytes(
            env: OrtEnvironment,
            modelBytes: ByteArray,
            fallbackLabels: List<String>
        ): YoloOnnxDetector {
            val session = env.createSession(modelBytes, createSessionOptions())
            return buildDetector(env, session, fallbackLabels)
        }

        private fun buildDetector(
            env: OrtEnvironment,
            session: OrtSession,
            fallbackLabels: List<String>
        ): YoloOnnxDetector {
            val inputName = session.inputNames.first()
            val inputInfo = session.inputInfo[inputName]?.info as? ai.onnxruntime.TensorInfo
            val shape = inputInfo?.shape
            val inputSize = if (shape != null && shape.size == 4) {
                shape[2].toInt().takeIf { it > 0 } ?: 640
            } else {
                640
            }
            val metadataNames = parseUltralyticsNames(session.metadata?.customMetadata?.get("names"))
            val labels = if (metadataNames.isNotEmpty()) metadataNames else fallbackLabels
            Log.i(TAG, "Loaded ONNX model input=${inputSize}x${inputSize}, classes=${labels.size}")
            return YoloOnnxDetector(
                env = env,
                session = session,
                inputName = inputName,
                inputSize = inputSize,
                classNames = labels
            )
        }

        private fun loadLabelsAsset(context: Context): List<String> {
            return try {
                context.assets.open("labels.txt").bufferedReader().useLines { lines ->
                    lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
                }
            } catch (_: Exception) {
                emptyList()
            }
        }

        /** Parse Ultralytics metadata string like "{0: 'person', 1: 'bicycle'}". */
        private fun parseUltralyticsNames(raw: String?): List<String> {
            if (raw.isNullOrBlank()) return emptyList()
            val pattern = Regex("""(\d+)\s*:\s*['"]([^'"]+)['"]""")
            val parsed = pattern.findAll(raw)
                .map { it.groupValues[1].toInt() to it.groupValues[2] }
                .sortedBy { it.first }
                .toList()
            return parsed.map { it.second }
        }
    }
}
