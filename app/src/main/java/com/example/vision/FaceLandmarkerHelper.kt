package com.example.vision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max

data class LiveFaceTrackingResult(
    val smoothedXY: FloatArray,
    val landmarkCount: Int,
    val jawOpen: Float,
    val hasFace: Boolean,
    val liveSkinRgb: FloatArray? = null,
    val velX: Float = 0f,
    val velY: Float = 0f,
)

class FaceLandmarkerHelper(
    private val context: Context,
    private val onLiveResult: (LiveFaceTrackingResult) -> Unit,
) {
    private var liveLandmarker: FaceLandmarker? = null
    private var imageLandmarker: FaceLandmarker? = null
    private val smoother = LandmarkOneEuroSmoother()

    @Volatile
    var smoothingStrength: Float = 0.65f

    @Volatile
    private var lastFrameTimestampMs: Long = 0L

    @Volatile
    private var latestRawXY: FloatArray? = null

    @Volatile
    private var lastSkinSampleMs: Long = 0L

    @Volatile
    private var cachedLiveSkinRgb: FloatArray? = null

    private val frameLock = Any()
    private var latestFrameForRoi: Bitmap? = null
    private var lastBounds: FloatArray? = null // [cx, cy, w, h]
    private var lastSeenMs: Long = 0L
    private var prevCenterX: Float = 0f
    private var prevCenterY: Float = 0f
    private var prevCenterMs: Long = 0L
    private var smoothedVelX: Float = 0f
    private var smoothedVelY: Float = 0f

    // Double buffer for thread-safe handoff to GL thread without GC churn
    private var outBufA = FloatArray(FaceMeshTriangulation.LANDMARK_COUNT * 2)
    private var outBufB = FloatArray(FaceMeshTriangulation.LANDMARK_COUNT * 2)
    private var useBufA = true

    private val landmarkerLock = Any()
    private val fallbackExecutor = Executors.newSingleThreadExecutor()
    private val liveFallbackTriggered = AtomicBoolean(false)

    @Volatile
    private var gpuDisabled: Boolean = isEmulatorDevice()

    @Volatile
    private var usingGpuImage: Boolean = false

    fun initialize(): Boolean {
        val imageOk = if (!gpuDisabled) {
            if (createImageLandmarker(Delegate.GPU) && verifyImageLandmarkerWorks()) {
                true
            } else {
                gpuDisabled = true
                synchronized(landmarkerLock) {
                    runCatching { imageLandmarker?.close() }
                    imageLandmarker = null
                }
                createImageLandmarker(Delegate.CPU)
            }
        } else {
            createImageLandmarker(Delegate.CPU)
        }

        val liveOk = if (!gpuDisabled) {
            createLiveLandmarker(Delegate.GPU) || run {
                gpuDisabled = true
                createLiveLandmarker(Delegate.CPU)
            }
        } else {
            createLiveLandmarker(Delegate.CPU)
        }
        return liveOk && imageOk
    }

    private fun verifyImageLandmarkerWorks(): Boolean {
        val detector = synchronized(landmarkerLock) { imageLandmarker } ?: return false
        val probe = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        return try {
            detector.detect(BitmapImageBuilder(probe).build())
            true
        } catch (t: Throwable) {
            Log.w(TAG, "GPU delegate failed runtime probe, switching to CPU", t)
            false
        } finally {
            probe.recycle()
        }
    }

    private fun createLiveLandmarker(delegate: Delegate): Boolean {
        return try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("face_landmarker.task")
                .setDelegate(delegate)
                .build()

            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumFaces(1)
                .setMinFaceDetectionConfidence(0.30f)
                .setMinFacePresenceConfidence(0.30f)
                .setMinTrackingConfidence(0.28f)
                .setOutputFaceBlendshapes(true)
                .setResultListener { result, _ -> handleLiveStreamResult(result) }
                .setErrorListener { err ->
                    if (delegate == Delegate.GPU && liveFallbackTriggered.compareAndSet(false, true)) {
                        Log.w(TAG, "Live GPU FaceLandmarker failed at runtime, falling back to CPU", err)
                        gpuDisabled = true
                        fallbackExecutor.execute {
                            synchronized(landmarkerLock) {
                                runCatching { liveLandmarker?.close() }
                                liveLandmarker = null
                                createLiveLandmarker(Delegate.CPU)
                            }
                        }
                    } else {
                        Log.e(TAG, "Live FaceLandmarker error (${delegate.name})", err)
                    }
                }
                .build()

            val created = FaceLandmarker.createFromOptions(context, options)
            synchronized(landmarkerLock) {
                liveLandmarker = created
            }
            true
        } catch (t: Throwable) {
            Log.w(TAG, "Failed to init LIVE_STREAM with ${delegate.name}", t)
            false
        }
    }

    private fun createImageLandmarker(delegate: Delegate): Boolean {
        return try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("face_landmarker.task")
                .setDelegate(delegate)
                .build()

            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.IMAGE)
                .setNumFaces(1)
                .setMinFaceDetectionConfidence(0.30f)
                .setMinFacePresenceConfidence(0.30f)
                .setOutputFaceBlendshapes(true)
                .build()

            val created = FaceLandmarker.createFromOptions(context, options)
            synchronized(landmarkerLock) {
                imageLandmarker = created
                usingGpuImage = delegate == Delegate.GPU
            }
            true
        } catch (t: Throwable) {
            Log.w(TAG, "Failed to init IMAGE with ${delegate.name}", t)
            false
        }
    }

    fun detectStaticImage(bitmap: Bitmap): FloatArray? {
        val detector = synchronized(landmarkerLock) { imageLandmarker } ?: return null
        return try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val result = detector.detect(mpImage)
            val landmarks = result.faceLandmarks().firstOrNull() ?: return null
            val out = FloatArray(landmarks.size * 2)
            for (i in landmarks.indices) {
                out[i * 2] = landmarks[i].x()
                out[i * 2 + 1] = landmarks[i].y()
            }
            out
        } catch (t: Throwable) {
            if (usingGpuImage) {
                Log.w(TAG, "Static GPU detection failed, retrying with CPU", t)
                gpuDisabled = true
                synchronized(landmarkerLock) {
                    runCatching { imageLandmarker?.close() }
                    imageLandmarker = null
                    createImageLandmarker(Delegate.CPU)
                }
                val cpuDetector = synchronized(landmarkerLock) { imageLandmarker } ?: return null
                return runCatching {
                    val result = cpuDetector.detect(BitmapImageBuilder(bitmap).build())
                    val landmarks = result.faceLandmarks().firstOrNull() ?: return@runCatching null
                    FloatArray(landmarks.size * 2).also { out ->
                        for (i in landmarks.indices) {
                            out[i * 2] = landmarks[i].x()
                            out[i * 2 + 1] = landmarks[i].y()
                        }
                    }
                }.getOrNull()
            }
            Log.e(TAG, "Static face detection failed", t)
            null
        }
    }

    fun detectLiveFrame(imageProxy: ImageProxy) {
        if (synchronized(landmarkerLock) { liveLandmarker } == null) {
            imageProxy.close()
            return
        }

        try {
            val rawBitmap = imageProxy.toBitmap()
            val rotation = imageProxy.imageInfo.rotationDegrees
            val longest = max(rawBitmap.width, rawBitmap.height)
            val targetMaxSide = 320f
            val scale = if (longest > targetMaxSide) targetMaxSide / longest else 1f

            val uprightBitmap = if (rotation != 0 || scale < 0.99f) {
                val matrix = Matrix().apply {
                    if (rotation != 0) postRotate(rotation.toFloat())
                    if (scale < 0.99f) postScale(scale, scale)
                }
                val transformed = Bitmap.createBitmap(
                    rawBitmap,
                    0,
                    0,
                    rawBitmap.width,
                    rawBitmap.height,
                    matrix,
                    true,
                )
                if (transformed !== rawBitmap) rawBitmap.recycle()
                transformed
            } else {
                rawBitmap
            }

            synchronized(frameLock) {
                latestFrameForRoi = uprightBitmap
            }

            val ts = maxOf(SystemClock.uptimeMillis(), lastFrameTimestampMs + 1L)
            lastFrameTimestampMs = ts

            val rawLandmarks = latestRawXY
            if (rawLandmarks != null && ts - lastSkinSampleMs >= 160L) {
                lastSkinSampleMs = ts
                cachedLiveSkinRgb = sampleSkinRgb(uprightBitmap, rawLandmarks)
            }

            val mpImage = BitmapImageBuilder(uprightBitmap).build()
            synchronized(landmarkerLock) {
                liveLandmarker?.detectAsync(mpImage, ts)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Live frame analysis error", t)
        } finally {
            imageProxy.close()
        }
    }

    private fun handleLiveStreamResult(result: FaceLandmarkerResult) {
        val nowMs = SystemClock.uptimeMillis()
        val landmarks = result.faceLandmarks().firstOrNull()
        if (landmarks != null && landmarks.isNotEmpty()) {
            val count = landmarks.size
            val raw = FloatArray(count * 2)
            for (i in 0 until count) {
                raw[i * 2] = landmarks[i].x()
                raw[i * 2 + 1] = landmarks[i].y()
            }
            if (isPlausibleFaceLandmarks(raw, count)) {
                val jawOpen = result.faceBlendshapes()
                    .orElse(emptyList())
                    .firstOrNull()
                    ?.firstOrNull { it.categoryName() == "jawOpen" }
                    ?.score()
                    ?: 0f
                emitTrackedLandmarks(raw, count, jawOpen, nowMs)
                return
            }
        }

        // ROI Fallback around last known face for steep side turns & backlit frames
        val roiMatch = tryDetectRoiFallback(nowMs)
        if (roiMatch != null) {
            val (raw, jawOpen) = roiMatch
            val count = raw.size / 2
            if (isPlausibleFaceLandmarks(raw, count)) {
                emitTrackedLandmarks(raw, count, jawOpen, nowMs)
                return
            }
        }

        latestRawXY = null
        cachedLiveSkinRgb = null
        if (nowMs - lastSeenMs > 300L) {
            smoother.reset()
            smoothedVelX = 0f
            smoothedVelY = 0f
            prevCenterMs = 0L
        }
        onLiveResult(
            LiveFaceTrackingResult(
                smoothedXY = FloatArray(0),
                landmarkCount = 0,
                jawOpen = 0f,
                hasFace = false,
                liveSkinRgb = null,
                velX = 0f,
                velY = 0f,
            ),
        )
    }

    private fun emitTrackedLandmarks(raw: FloatArray, count: Int, rawJaw: Float, nowMs: Long) {
        latestRawXY = raw
        var minX = 1f
        var minY = 1f
        var maxX = 0f
        var maxY = 0f
        for (i in 0 until count) {
            val x = raw[i * 2]
            val y = raw[i * 2 + 1]
            if (x < minX) minX = x
            if (x > maxX) maxX = x
            if (y < minY) minY = y
            if (y > maxY) maxY = y
        }
        val cx = (minX + maxX) * 0.5f
        val cy = (minY + maxY) * 0.5f

        if (prevCenterMs > 0L && nowMs > prevCenterMs && nowMs - prevCenterMs < 350L) {
            val dt = (nowMs - prevCenterMs).toFloat()
            val vx = ((cx - prevCenterX) / dt).coerceIn(-0.0025f, 0.0025f)
            val vy = ((cy - prevCenterY) / dt).coerceIn(-0.0025f, 0.0025f)
            smoothedVelX = smoothedVelX * 0.45f + vx * 0.55f
            smoothedVelY = smoothedVelY * 0.45f + vy * 0.55f
        } else {
            smoothedVelX = 0f
            smoothedVelY = 0f
        }
        prevCenterX = cx
        prevCenterY = cy
        prevCenterMs = nowMs

        synchronized(frameLock) {
            lastBounds = floatArrayOf(
                cx,
                cy,
                (maxX - minX).coerceAtLeast(0.08f),
                (maxY - minY).coerceAtLeast(0.08f),
            )
            lastSeenMs = nowMs
        }

        val smoothedRef = smoother.smooth(raw, count, nowMs, smoothingStrength)
        val needed = count * 2
        val targetBuf = if (useBufA) {
            if (outBufA.size != needed) outBufA = FloatArray(needed)
            outBufA
        } else {
            if (outBufB.size != needed) outBufB = FloatArray(needed)
            outBufB
        }
        useBufA = !useBufA
        System.arraycopy(smoothedRef, 0, targetBuf, 0, needed)

        val smoothedJaw = smoother.smoothJawOpen(rawJaw, nowMs)

        onLiveResult(
            LiveFaceTrackingResult(
                smoothedXY = targetBuf,
                landmarkCount = count,
                jawOpen = smoothedJaw,
                hasFace = true,
                liveSkinRgb = cachedLiveSkinRgb,
                velX = smoothedVelX,
                velY = smoothedVelY,
            ),
        )
    }

    private fun tryDetectRoiFallback(nowMs: Long): Pair<FloatArray, Float>? {
        val detector = imageLandmarker ?: return null
        val frame: Bitmap
        val bounds: FloatArray
        val seenAt: Long
        synchronized(frameLock) {
            frame = latestFrameForRoi ?: return null
            bounds = lastBounds ?: return null
            seenAt = lastSeenMs
        }
        if (frame.isRecycled || nowMs - seenAt > 2500L) return null

        val boxSize = minOf(0.95f, maxOf(bounds[2], bounds[3]) * 2.15f)
        val sxNorm = (bounds[0] - boxSize * 0.5f).coerceIn(0f, 1f - boxSize)
        val syNorm = (bounds[1] - boxSize * 0.5f).coerceIn(0f, 1f - boxSize)

        val sx = (sxNorm * frame.width).toInt().coerceIn(0, frame.width - 1)
        val sy = (syNorm * frame.height).toInt().coerceIn(0, frame.height - 1)
        val sw = (boxSize * frame.width).toInt().coerceIn(32, frame.width - sx)
        val sh = (boxSize * frame.height).toInt().coerceIn(32, frame.height - sy)

        val roiBitmap = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        return try {
            val canvas = android.graphics.Canvas(roiBitmap)
            val paint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG).apply {
                colorFilter = android.graphics.ColorMatrixColorFilter(
                    android.graphics.ColorMatrix(
                        floatArrayOf(
                            1.18f, 0f, 0f, 0f, 8f,
                            0f, 1.18f, 0f, 0f, 8f,
                            0f, 0f, 1.18f, 0f, 8f,
                            0f, 0f, 0f, 1f, 0f,
                        ),
                    ),
                )
            }
            canvas.drawBitmap(
                frame,
                android.graphics.Rect(sx, sy, sx + sw, sy + sh),
                android.graphics.Rect(0, 0, 256, 256),
                paint,
            )

            val res = detector.detect(BitmapImageBuilder(roiBitmap).build())
            val lms = res.faceLandmarks().firstOrNull() ?: return null
            val out = FloatArray(lms.size * 2)
            for (i in lms.indices) {
                out[i * 2] = (sxNorm + lms[i].x() * boxSize).coerceIn(0f, 1f)
                out[i * 2 + 1] = (syNorm + lms[i].y() * boxSize).coerceIn(0f, 1f)
            }
            val rawJaw = res.faceBlendshapes()
                .orElse(emptyList())
                .firstOrNull()
                ?.firstOrNull { it.categoryName() == "jawOpen" }
                ?.score()
                ?: 0f
            out to rawJaw
        } catch (_: Throwable) {
            null
        } finally {
            roiBitmap.recycle()
        }
    }

    fun close() {
        synchronized(landmarkerLock) {
            runCatching { liveLandmarker?.close() }
            runCatching { imageLandmarker?.close() }
            liveLandmarker = null
            imageLandmarker = null
        }
        runCatching { fallbackExecutor.shutdownNow() }
    }

    companion object {
        private const val TAG = "FaceLandmarkerHelper"

        fun isEmulatorDevice(): Boolean {
            val fp = Build.FINGERPRINT.lowercase(Locale.US)
            val model = Build.MODEL.lowercase(Locale.US)
            val hardware = Build.HARDWARE.lowercase(Locale.US)
            val manufacturer = Build.MANUFACTURER.lowercase(Locale.US)
            val product = Build.PRODUCT.lowercase(Locale.US)
            val brand = Build.BRAND.lowercase(Locale.US)
            val device = Build.DEVICE.lowercase(Locale.US)
            return fp.startsWith("generic") ||
                fp.startsWith("unknown") ||
                fp.contains("emulator") ||
                model.contains("google_sdk") ||
                model.contains("emulator") ||
                model.contains("android sdk built for") ||
                model.contains("sdk_gphone") ||
                hardware.contains("goldfish") ||
                hardware.contains("ranchu") ||
                manufacturer.contains("genymotion") ||
                (brand.startsWith("generic") && device.startsWith("generic")) ||
                product.contains("sdk_gphone") ||
                product.contains("emulator") ||
                product.contains("vbox86p")
        }

        fun isPlausibleFaceLandmarks(xy: FloatArray, count: Int): Boolean {
            if (count < 468 || xy.size < count * 2) return false
            var minX = 1f
            var minY = 1f
            var maxX = 0f
            var maxY = 0f
            for (i in 0 until count) {
                val x = xy[i * 2]
                val y = xy[i * 2 + 1]
                if (!x.isFinite() || !y.isFinite()) return false
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
            val w = maxX - minX
            val h = maxY - minY
            if (w < 0.04f || h < 0.05f || w > 0.96f || h > 0.98f) return false
            val aspect = w / h
            if (aspect < 0.42f || aspect > 1.85f) return false
            val eyeDist = kotlin.math.hypot(xy[263 * 2] - xy[33 * 2], xy[263 * 2 + 1] - xy[33 * 2 + 1])
            if (eyeDist < w * 0.16f) return false
            val eyeMidY = (xy[33 * 2 + 1] + xy[263 * 2 + 1]) * 0.5f
            if (xy[13 * 2 + 1] < eyeMidY - h * 0.08f) return false
            return true
        }

        fun sampleSkinRgb(bitmap: Bitmap, uvXY: FloatArray): FloatArray {
            if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
                return floatArrayOf(0.5f, 0.45f, 0.42f)
            }
            var r = 0f
            var g = 0f
            var b = 0f
            var count = 0
            val maxW = bitmap.width - 1
            val maxH = bitmap.height - 1
            for (idx in FaceMeshTriangulation.skinSampleIndices) {
                if (idx * 2 + 1 >= uvXY.size) continue
                val px = (uvXY[idx * 2] * maxW).toInt().coerceIn(0, maxW)
                val py = (uvXY[idx * 2 + 1] * maxH).toInt().coerceIn(0, maxH)
                val pixel = bitmap.getPixel(px, py)
                val sr = Color.red(pixel) / 255f
                val sg = Color.green(pixel) / 255f
                val sb = Color.blue(pixel) / 255f
                val lum = 0.299f * sr + 0.587f * sg + 0.114f * sb
                if (lum < 0.08f) continue
                r += sr
                g += sg
                b += sb
                count++
            }
            if (count == 0) return floatArrayOf(0.5f, 0.45f, 0.42f)
            return floatArrayOf(
                (r / count).coerceAtLeast(0.10f),
                (g / count).coerceAtLeast(0.10f),
                (b / count).coerceAtLeast(0.10f),
            )
        }
    }
}
