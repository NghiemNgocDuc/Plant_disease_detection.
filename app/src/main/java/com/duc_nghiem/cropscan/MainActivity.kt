package com.duc_nghiem.cropscan

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.util.Log
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var classifier: PlantClassifier
    private lateinit var previewView: PreviewView
    private lateinit var tvResult: TextView
    private lateinit var tvConfidence: TextView
    private lateinit var tvTreatment: TextView

    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var lastInferenceTime = 0L
    private val INFERENCE_INTERVAL_MS = 500L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView  = findViewById(R.id.previewView)
        tvResult     = findViewById(R.id.tvResult)
        tvConfidence = findViewById(R.id.tvConfidence)
        tvTreatment  = findViewById(R.id.tvTreatment)

        classifier = PlantClassifier(this)

        if (allPermissionsGranted()) startCamera()
        else ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setTargetResolution(android.util.Size(224, 224))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        val now = System.currentTimeMillis()
                        if (now - lastInferenceTime >= INFERENCE_INTERVAL_MS) {
                            lastInferenceTime = now
                            val bitmap = imageProxy.toBitmap()
                            runInference(bitmap)
                        }
                        imageProxy.close()
                    }
                }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageAnalyzer,
                )
            } catch (e: Exception) {
                Log.e("CropScan", "Camera bind failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun runInference(bitmap: Bitmap) {
        val predictions = classifier.classify(bitmap)
        val top = predictions.firstOrNull() ?: return

        runOnUiThread {
            val pct = (top.confidence * 100).toInt()
            tvResult.text     = "${top.plantName} — ${top.condition}"
            tvConfidence.text = "$pct% confidence"
            tvTreatment.text  = top.treatment

            tvConfidence.setTextColor(
                when {
                    pct >= 80 -> ContextCompat.getColor(this, android.R.color.holo_green_dark)
                    pct >= 50 -> ContextCompat.getColor(this, android.R.color.holo_orange_dark)
                    else      -> ContextCompat.getColor(this, android.R.color.holo_red_dark)
                }
            )
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS && allPermissionsGranted()) startCamera()
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onDestroy() {
        super.onDestroy()
        classifier.close()
        cameraExecutor.shutdown()
    }

    companion object {
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }
}