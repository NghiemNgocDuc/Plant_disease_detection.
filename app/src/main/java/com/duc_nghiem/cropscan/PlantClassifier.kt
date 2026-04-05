package com.duc_nghiem.cropscan

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

data class Prediction(
    val label: String,
    val confidence: Float,
    val plantName: String,
    val condition: String,
    val treatment: String,
)

class PlantClassifier(private val context: Context) {

    private val IMG_SIZE = 224
    private val interpreter: Interpreter
    private val labels: List<String>

    private var inputScale = 0f; private var inputZeroPoint = 0
    private var outputScale = 0f; private var outputZeroPoint = 0

    init {
        interpreter = Interpreter(loadModelFile("cropscan.tflite"))
        labels = context.assets.open("labels.txt").bufferedReader().readLines()

        val inputDetails  = interpreter.getInputTensor(0)
        val outputDetails = interpreter.getOutputTensor(0)
        inputScale      = inputDetails.quantizationParams().scale
        inputZeroPoint  = inputDetails.quantizationParams().zeroPoint
        outputScale     = outputDetails.quantizationParams().scale
        outputZeroPoint = outputDetails.quantizationParams().zeroPoint
    }

    fun classify(bitmap: Bitmap): List<Prediction> {
        val scaled = Bitmap.createScaledBitmap(bitmap, IMG_SIZE, IMG_SIZE, true)
        val input  = bitmapToByteBuffer(scaled)
        val output = Array(1) { ByteArray(labels.size) }
        interpreter.run(input, output)

        return output[0]
            .mapIndexed { idx, raw ->
                val score = (raw.toInt() and 0xFF - outputZeroPoint) * outputScale
                val (plant, condition) = parseLabel(labels[idx])
                Prediction(
                    label      = labels[idx],
                    confidence = score.coerceIn(0f, 1f),
                    plantName  = plant,
                    condition  = condition,
                    treatment  = getTreatment(labels[idx]),
                )
            }
            .sortedByDescending { it.confidence }
            .take(3)
    }

    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(1 * IMG_SIZE * IMG_SIZE * 3)
        buf.order(ByteOrder.nativeOrder())
        val pixels = IntArray(IMG_SIZE * IMG_SIZE)
        bitmap.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)
        for (px in pixels) {
            buf.put(quantize((px shr 16 and 0xFF) / 255f))
            buf.put(quantize((px shr  8 and 0xFF) / 255f))
            buf.put(quantize((px        and 0xFF) / 255f))
        }
        buf.rewind()
        return buf
    }

    private fun quantize(value: Float): Byte {
        val q = (value / inputScale + inputZeroPoint).toInt().coerceIn(0, 255)
        return q.toByte()
    }

    private fun loadModelFile(filename: String): MappedByteBuffer {
        val fd = context.assets.openFd(filename)
        return FileInputStream(fd.fileDescriptor).channel.map(
            FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
        )
    }

    private fun parseLabel(label: String): Pair<String, String> {
        val parts = label.split("___")
        return if (parts.size == 2) {
            parts[0].replace("_", " ") to parts[1].replace("_", " ")
        } else {
            label to "Unknown"
        }
    }

    private fun getTreatment(label: String): String = when {
        label.contains("healthy", ignoreCase = true) ->
            "Plant looks healthy! Keep up good watering and sunlight habits."
        label.contains("Early_blight", ignoreCase = true) ->
            "Apply copper-based fungicide. Remove infected leaves. Avoid overhead watering."
        label.contains("Late_blight", ignoreCase = true) ->
            "Use mancozeb or chlorothalonil fungicide. Destroy infected plants immediately."
        label.contains("Leaf_Mold", ignoreCase = true) ->
            "Improve air circulation. Apply fungicide with chlorothalonil."
        label.contains("Bacterial_spot", ignoreCase = true) ->
            "Apply copper hydroxide spray. Avoid working with wet plants."
        label.contains("Powdery_mildew", ignoreCase = true) ->
            "Spray with potassium bicarbonate or neem oil. Increase airflow."
        label.contains("Rust", ignoreCase = true) ->
            "Remove infected leaves. Apply sulfur-based fungicide."
        label.contains("Mosaic_virus", ignoreCase = true) ->
            "No cure. Remove and destroy infected plants. Control aphids to stop spread."
        label.contains("Scab", ignoreCase = true) ->
            "Apply captan fungicide. Rake and remove fallen leaves."
        label.contains("Black_rot", ignoreCase = true) ->
            "Prune infected areas. Apply Bordeaux mixture. Improve drainage."
        else ->
            "Consult a local agricultural extension service for treatment advice."
    }

    fun close() = interpreter.close()
}