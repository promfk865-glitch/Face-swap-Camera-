package com.example.vision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLUtils
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import com.example.audio.VoiceChangerProcessor
import com.example.model.CharacterFace
import com.example.model.DetectedVideoPerson
import com.example.model.MaskOverlayId
import com.example.model.VoicePresetId
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

internal data class FrameSwapRenderItem(
    val personId: String,
    val charFace: CharacterFace?,
    val finalXY: FloatArray,
    val count: Int,
    val jawOpen: Float,
    val opacity: Float,
    val liveSkinRgb: FloatArray,
)

internal object GlVideoSwapExporter {

    private const val TAG = "GlVideoSwapExporter"
    private const val EGL_RECORDABLE_ANDROID = 0x3142
    private const val CODEC_TIMEOUT_US = 10_000L

    fun exportWithHardwarePipeline(
        context: Context,
        uri: Uri,
        people: List<DetectedVideoPerson>,
        facesById: Map<String, CharacterFace>,
        opacity: Float,
        smoothingStrength: Float,
        maskId: MaskOverlayId,
        voicePreset: VoicePresetId,
        customAudioPath: String?,
        dubCustomAudio: Boolean,
        outputTempFile: File,
        computeFrameSwaps: (Bitmap, Long) -> List<FrameSwapRenderItem>,
        onProgress: (Int) -> Unit,
    ): Boolean {
        val videoExtractor = MediaExtractor()
        var audioExtractor: MediaExtractor? = null
        var processedAudioFile: File? = null
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null

        var eglDisplay = EGL14.EGL_NO_DISPLAY
        var eglContext = EGL14.EGL_NO_CONTEXT
        var encoderEglSurface = EGL14.EGL_NO_SURFACE
        var pbufferSurface = EGL14.EGL_NO_SURFACE
        var encoderInputSurface: Surface? = null
        var decoderSurface: Surface? = null
        var decoderSurfaceTexture: SurfaceTexture? = null
        var stThread: HandlerThread? = null
        var detectBitmap: Bitmap? = null

        return try {
            val retriever = MediaMetadataRetriever()
            var metaDurationUs = 1_000_000L
            var metaW = 0
            var metaH = 0
            var metaRot = 0
            try {
                retriever.setDataSource(context, uri)
                metaDurationUs = (retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: 1000L) * 1000L
                metaW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
                metaH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
                metaRot = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            } finally {
                runCatching { retriever.release() }
            }

            videoExtractor.setDataSource(context, uri, null)
            var videoTrackIdx = -1
            var inVideoFormat: MediaFormat? = null
            for (i in 0 until videoExtractor.trackCount) {
                val fmt = videoExtractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("video/")) {
                    videoTrackIdx = i
                    inVideoFormat = fmt
                    break
                }
            }
            val srcFmt = inVideoFormat ?: return false
            if (videoTrackIdx < 0) return false
            videoExtractor.selectTrack(videoTrackIdx)

            val srcMime = srcFmt.getString(MediaFormat.KEY_MIME) ?: return false
            val rawW = if (metaW > 0) metaW else srcFmt.getInteger(MediaFormat.KEY_WIDTH)
            val rawH = if (metaH > 0) metaH else srcFmt.getInteger(MediaFormat.KEY_HEIGHT)
            val displayW = if (metaRot == 90 || metaRot == 270) rawH else rawW
            val displayH = if (metaRot == 90 || metaRot == 270) rawW else rawH
            val durationUs = if (srcFmt.containsKey(MediaFormat.KEY_DURATION)) {
                max(metaDurationUs, srcFmt.getLong(MediaFormat.KEY_DURATION))
            } else {
                metaDurationUs
            }.coerceAtLeast(500_000L)

            val maxOutSide = 720
            val outScale = min(1f, maxOutSide.toFloat() / max(displayW, displayH).coerceAtLeast(1))
            val outW = ((displayW * outScale).toInt() and 1.inv()).coerceAtLeast(160)
            val outH = ((displayH * outScale).toInt() and 1.inv()).coerceAtLeast(160)

            val maxDetSide = 320
            val detScale = min(1f, maxDetSide.toFloat() / max(outW, outH))
            val detW = (outW * detScale).toInt().coerceAtLeast(96)
            val detH = (outH * detScale).toInt().coerceAtLeast(96)

            // Prepare processed or original audio track before starting muxer
            val needsDspAudio = VoiceChangerProcessor.needsAudioProcessing(
                preset = voicePreset,
                customAudioPath = customAudioPath,
                dubCustomAudio = dubCustomAudio,
            )
            if (needsDspAudio) {
                processedAudioFile = VoiceChangerProcessor.createProcessedAudioM4a(
                    context = context,
                    sourceVideoUri = uri,
                    maxDurationUs = durationUs,
                    preset = voicePreset,
                    customAudioPath = customAudioPath,
                    dubCustomAudio = dubCustomAudio,
                )
            }

            var audioTrackIn = -1
            var audioFormat: MediaFormat? = null
            audioExtractor = MediaExtractor().apply {
                val pFile = processedAudioFile
                if (pFile != null && pFile.exists()) {
                    setDataSource(pFile.absolutePath)
                } else {
                    setDataSource(context, uri, null)
                }
                for (t in 0 until trackCount) {
                    val fmt = getTrackFormat(t)
                    val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                    if (mime.startsWith("audio/")) {
                        audioTrackIn = t
                        audioFormat = fmt
                        selectTrack(t)
                        break
                    }
                }
            }

            // Setup Video Encoder + EGL Context + Window Surface
            val outFormat = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outW, outH).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, 3_200_000)
                setInteger(MediaFormat.KEY_FRAME_RATE, 30)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            encoder.configure(outFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            encoderInputSurface = encoder.createInputSurface()
            encoder.start()

            eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            val vers = IntArray(2)
            EGL14.eglInitialize(eglDisplay, vers, 0, vers, 1)
            val cfgAttribs = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL_RECORDABLE_ANDROID, 1,
                EGL14.EGL_NONE,
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numCfgs = IntArray(1)
            EGL14.eglChooseConfig(eglDisplay, cfgAttribs, 0, configs, 0, 1, numCfgs, 0)
            val eglConfig = configs[0] ?: return false

            eglContext = EGL14.eglCreateContext(
                eglDisplay,
                eglConfig,
                EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE),
                0,
            )
            encoderEglSurface = EGL14.eglCreateWindowSurface(
                eglDisplay,
                eglConfig,
                encoderInputSurface,
                intArrayOf(EGL14.EGL_NONE),
                0,
            )
            pbufferSurface = EGL14.eglCreatePbufferSurface(
                eglDisplay,
                eglConfig,
                intArrayOf(EGL14.EGL_WIDTH, detW, EGL14.EGL_HEIGHT, detH, EGL14.EGL_NONE),
                0,
            )
            EGL14.eglMakeCurrent(eglDisplay, encoderEglSurface, encoderEglSurface, eglContext)

            // Setup GL programs & textures
            val textures = IntArray(2 + facesById.size + 1)
            GLES20.glGenTextures(textures.size, textures, 0)
            val oesTexId = textures[0]
            val detectColorTexId = textures[1]

            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

            // Offscreen FBO for ultra-fast 320px GPU->Bitmap detection readback
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, detectColorTexId)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, detW, detH, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
            )
            val fbos = IntArray(1)
            GLES20.glGenFramebuffers(1, fbos, 0)
            val detectFboId = fbos[0]
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, detectFboId)
            GLES20.glFramebufferTexture2D(
                GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, detectColorTexId, 0,
            )
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)

            // Cache assigned character face textures on GPU once
            val faceCacheMap = HashMap<String, CachedGlFace>()
            var nextTexIdx = 2
            for (person in people) {
                val fid = person.assignedFaceId ?: continue
                if (faceCacheMap.containsKey(fid)) continue
                val face = facesById[fid] ?: continue
                val bmp = face.bitmap ?: continue
                val uvs = face.uvLandmarks ?: continue
                val texId = textures[nextTexIdx++]
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bmp, 0)

                val vCount = uvs.size / 2
                val preAlphas = FaceMeshTriangulation.vertexAlphas
                val alphas = FloatArray(vCount) { idx -> if (idx < preAlphas.size) preAlphas[idx] else 1f }
                faceCacheMap[fid] = CachedGlFace(
                    texId = texId,
                    uvBuf = createFloatBuffer(uvs),
                    baseAlphas = alphas,
                    avgRgb = FaceLandmarkerHelper.sampleSkinRgb(bmp, uvs),
                )
            }

            // Cache 2D mask texture if active
            val maskTexId = if (maskId != MaskOverlayId.NONE) {
                val mBmp = OverlayMaskAssets.getMaskBitmap(maskId)
                if (mBmp != null) {
                    val tid = textures[textures.size - 1]
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tid)
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
                    GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, mBmp, 0)
                    tid
                } else {
                    0
                }
            } else {
                0
            }

            val camProg = createProgram(CAM_VSH, CAM_FSH)
            val mouthProg = createProgram(MOUTH_VSH, MOUTH_FSH)
            val meshProg = createProgram(MESH_VSH, MESH_FSH)
            val overlayProg = createProgram(OVERLAY_VSH, OVERLAY_FSH)

            val triIndices = FaceMeshTriangulation.triangleIndices
            val idxBuf = ByteBuffer.allocateDirect(triIndices.size * 2)
                .order(ByteOrder.nativeOrder())
                .asShortBuffer()
                .apply { put(triIndices); position(0) }

            val quadPosBuf = createFloatBuffer(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
            val quadUvBuf = createFloatBuffer(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f))
            val maskUvBuf = createFloatBuffer(floatArrayOf(0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f))

            var posBuf: FloatBuffer? = null
            var alphaBuf: FloatBuffer? = null
            var mouthPosBuf: FloatBuffer? = null
            var mouthEdgeBuf: FloatBuffer? = null
            var maskPosBuf: FloatBuffer? = null
            var reusableNdc = FloatArray(FaceMeshTriangulation.LANDMARK_COUNT * 2)
            var reusableAlphas = FloatArray(FaceMeshTriangulation.LANDMARK_COUNT)
            var reusableMouthPos = FloatArray((FaceMeshTriangulation.innerLipRing.size + 2) * 2)
            var reusableMouthEdge = FloatArray(FaceMeshTriangulation.innerLipRing.size + 2)
            val reusableMaskPos = FloatArray(8)
            val smoothedGainByPerson = HashMap<String, FloatArray>()

            val readBuffer = ByteBuffer.allocateDirect(detW * detH * 4).order(ByteOrder.nativeOrder())
            detectBitmap = Bitmap.createBitmap(detW, detH, Bitmap.Config.ARGB_8888)

            // SurfaceTexture frame synchronization on dedicated HandlerThread
            val lock = ReentrantLock()
            val cond = lock.newCondition()
            var frameAvailable = false
            stThread = HandlerThread("GlVideoDecodeSt").apply { start() }
            val stHandler = Handler(stThread.looper)
            decoderSurfaceTexture = SurfaceTexture(oesTexId).apply {
                setOnFrameAvailableListener({
                    lock.withLock {
                        frameAvailable = true
                        cond.signalAll()
                    }
                }, stHandler)
            }
            decoderSurface = Surface(decoderSurfaceTexture)

            decoder = MediaCodec.createDecoderByType(srcMime)
            decoder.configure(srcFmt, decoderSurface, null, 0)
            decoder.start()

            val activeMuxer = MediaMuxer(outputTempFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer = activeMuxer
            var videoTrackMuxer = -1
            var audioTrackMuxer = -1
            var muxerStarted = false

            val decInfo = MediaCodec.BufferInfo()
            val encInfo = MediaCodec.BufferInfo()
            val stMatrix = FloatArray(16)
            var decInputDone = false
            var decOutputDone = false
            var lastRenderedPtsUs = -1L

            fun drainEncoder(endOfStream: Boolean) {
                if (endOfStream) encoder.signalEndOfInputStream()
                while (true) {
                    val outIdx = encoder.dequeueOutputBuffer(encInfo, if (endOfStream) CODEC_TIMEOUT_US else 0L)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream) break
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            videoTrackMuxer = activeMuxer.addTrack(encoder.outputFormat)
                            val af = audioFormat
                            if (audioTrackIn >= 0 && af != null) {
                                audioTrackMuxer = runCatching { activeMuxer.addTrack(af) }.getOrDefault(-1)
                            }
                            activeMuxer.start()
                            muxerStarted = true
                        }
                        outIdx >= 0 -> {
                            val encoded = encoder.getOutputBuffer(outIdx)
                            if (encoded != null && encInfo.size > 0 && muxerStarted &&
                                (encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0
                            ) {
                                encoded.position(encInfo.offset)
                                encoded.limit(encInfo.offset + encInfo.size)
                                activeMuxer.writeSampleData(videoTrackMuxer, encoded, encInfo)
                            }
                            encoder.releaseOutputBuffer(outIdx, false)
                            if ((encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                break
                            }
                        }
                    }
                }
            }

            while (!decOutputDone) {
                if (!decInputDone) {
                    val inIdx = decoder.dequeueInputBuffer(CODEC_TIMEOUT_US)
                    if (inIdx >= 0) {
                        val inBuf = decoder.getInputBuffer(inIdx)
                        val sampleSize = if (inBuf != null) videoExtractor.readSampleData(inBuf, 0) else -1
                        if (sampleSize < 0) {
                            decoder.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            decInputDone = true
                        } else {
                            decoder.queueInputBuffer(inIdx, 0, sampleSize, videoExtractor.sampleTime, 0)
                            videoExtractor.advance()
                        }
                    }
                }

                val decOutIdx = decoder.dequeueOutputBuffer(decInfo, CODEC_TIMEOUT_US)
                if (decOutIdx >= 0) {
                    val isEos = (decInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                    val ptsUs = decInfo.presentationTimeUs
                    // Cap high-fps sources to ~30fps for lightweight speed while keeping real timestamps
                    val shouldRender = decInfo.size > 0 && (lastRenderedPtsUs < 0L || ptsUs - lastRenderedPtsUs >= 30_000L)

                    decoder.releaseOutputBuffer(decOutIdx, shouldRender)

                    if (shouldRender) {
                        val gotFrame = lock.withLock {
                            val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(500)
                            while (!frameAvailable) {
                                val remaining = deadline - System.nanoTime()
                                if (remaining <= 0L) break
                                cond.awaitNanos(remaining)
                            }
                            val ready = frameAvailable
                            frameAvailable = false
                            ready
                        }

                        if (gotFrame) {
                            lastRenderedPtsUs = ptsUs
                            decoderSurfaceTexture.updateTexImage()
                            decoderSurfaceTexture.getTransformMatrix(stMatrix)

                            // 1) Draw decoded video frame into 320px upright FBO & read back for MediaPipe
                            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, detectFboId)
                            GLES20.glViewport(0, 0, detW, detH)
                            drawCamQuad(camProg, oesTexId, stMatrix, flipY = true, quadPosBuf, quadUvBuf)
                            readBuffer.clear()
                            GLES20.glReadPixels(0, 0, detW, detH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, readBuffer)
                            readBuffer.rewind()
                            detectBitmap.copyPixelsFromBuffer(readBuffer)
                            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)

                            // 2) Run fast MediaPipe + 3D Trajectory + ProfileHeadTracker + OneEuro
                            val renderItems = computeFrameSwaps(detectBitmap, ptsUs / 1000L)

                            // 3) Render output frame directly to encoder Surface on GPU
                            GLES20.glViewport(0, 0, outW, outH)
                            GLES20.glClearColor(0f, 0f, 0f, 1f)
                            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
                            drawCamQuad(camProg, oesTexId, stMatrix, flipY = false, quadPosBuf, quadUvBuf)

                            if (renderItems.isNotEmpty()) {
                                GLES20.glEnable(GLES20.GL_BLEND)
                                GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)

                                for (item in renderItems) {
                                    val cachedFace = item.charFace?.id?.let { faceCacheMap[it] }
                                    if (cachedFace != null && item.opacity > 0.01f) {
                                        val eyeSpan = if (item.count > 263) {
                                            hypot(
                                                item.finalXY[263 * 2] - item.finalXY[33 * 2],
                                                item.finalXY[263 * 2 + 1] - item.finalXY[33 * 2 + 1],
                                            )
                                        } else {
                                            0.1f
                                        }
                                        val lipGap = if (item.count > 14) {
                                            hypot(
                                                item.finalXY[14 * 2] - item.finalXY[13 * 2],
                                                item.finalXY[14 * 2 + 1] - item.finalXY[13 * 2 + 1],
                                            )
                                        } else {
                                            0f
                                        }
                                        if (item.jawOpen > 0.10f && lipGap > eyeSpan * 0.035f) {
                                            val ring = FaceMeshTriangulation.innerLipRing
                                            val fanCount = ring.size + 2
                                            if (reusableMouthPos.size < fanCount * 2) reusableMouthPos = FloatArray(fanCount * 2)
                                            if (reusableMouthEdge.size < fanCount) reusableMouthEdge = FloatArray(fanCount)
                                            var mcx = 0f
                                            var mcy = 0f
                                            for (idx in ring) {
                                                val nx = item.finalXY[idx * 2]
                                                val ny = item.finalXY[idx * 2 + 1]
                                                mcx += nx * 2f - 1f
                                                mcy += 1f - ny * 2f
                                            }
                                            reusableMouthPos[0] = mcx / ring.size
                                            reusableMouthPos[1] = mcy / ring.size
                                            reusableMouthEdge[0] = 0f
                                            for (i in 0..ring.size) {
                                                val idx = ring[i % ring.size]
                                                reusableMouthPos[(i + 1) * 2] = item.finalXY[idx * 2] * 2f - 1f
                                                reusableMouthPos[(i + 1) * 2 + 1] = 1f - item.finalXY[idx * 2 + 1] * 2f
                                                reusableMouthEdge[i + 1] = 1f
                                            }
                                            mouthPosBuf = updateFloatBuf(mouthPosBuf, reusableMouthPos, fanCount * 2)
                                            mouthEdgeBuf = updateFloatBuf(mouthEdgeBuf, reusableMouthEdge, fanCount)

                                            GLES20.glUseProgram(mouthProg)
                                            val mpLoc = GLES20.glGetAttribLocation(mouthProg, "aPos")
                                            val meLoc = GLES20.glGetAttribLocation(mouthProg, "aEdge")
                                            GLES20.glEnableVertexAttribArray(mpLoc)
                                            GLES20.glVertexAttribPointer(mpLoc, 2, GLES20.GL_FLOAT, false, 0, mouthPosBuf)
                                            GLES20.glEnableVertexAttribArray(meLoc)
                                            GLES20.glVertexAttribPointer(meLoc, 1, GLES20.GL_FLOAT, false, 0, mouthEdgeBuf)
                                            GLES20.glUniform1f(
                                                GLES20.glGetUniformLocation(mouthProg, "uAlpha"),
                                                (item.opacity * item.jawOpen * 4f).coerceIn(0f, 0.96f),
                                            )
                                            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_FAN, 0, fanCount)
                                            GLES20.glDisableVertexAttribArray(mpLoc)
                                            GLES20.glDisableVertexAttribArray(meLoc)
                                        }

                                        val needed = item.count * 2
                                        if (reusableNdc.size < needed) reusableNdc = FloatArray(needed)
                                        if (reusableAlphas.size < item.count) reusableAlphas = FloatArray(item.count)
                                        for (i in 0 until item.count) {
                                            reusableNdc[i * 2] = item.finalXY[i * 2] * 2f - 1f
                                            reusableNdc[i * 2 + 1] = 1f - item.finalXY[i * 2 + 1] * 2f
                                        }
                                        posBuf = updateFloatBuf(posBuf, reusableNdc, needed)

                                        val noseX = if (item.count > 4) item.finalXY[4 * 2] else 0.5f
                                        val leftEdgeX = if (item.count > 234) item.finalXY[234 * 2] else 0.3f
                                        val rightEdgeX = if (item.count > 454) item.finalXY[454 * 2] else 0.7f
                                        val span = max(0.04f, abs(rightEdgeX - leftEdgeX))
                                        val midX = (leftEdgeX + rightEdgeX) * 0.5f
                                        val yaw = (((noseX - midX) / (span * 0.5f)) * 1.4f).coerceIn(-1f, 1f)
                                        val absYaw = abs(yaw)
                                        val sideFade = if (absYaw >= 0.35f) ((absYaw - 0.35f) / 0.55f).coerceIn(0f, 1f) else 0f
                                        val baseA = cachedFace.baseAlphas
                                        for (i in 0 until item.count) {
                                            var a = if (i < baseA.size) baseA[i] else 1f
                                            if (sideFade > 0f) {
                                                val dxNorm = (item.finalXY[i * 2] - noseX) / (span * 0.5f)
                                                val hidden = if (yaw < 0f) dxNorm > 0.12f else dxNorm < -0.12f
                                                if (hidden) {
                                                    val edgeFrac = ((abs(dxNorm) - 0.12f) / 0.55f).coerceIn(0f, 1f)
                                                    a *= 1f - sideFade * edgeFrac * 0.85f
                                                }
                                            }
                                            reusableAlphas[i] = a
                                        }
                                        alphaBuf = updateFloatBuf(alphaBuf, reusableAlphas, item.count)

                                        val gain = smoothedGainByPerson.getOrPut(item.personId) { floatArrayOf(1f, 1f, 1f) }
                                        val liveLum = 0.299f * item.liveSkinRgb[0] + 0.587f * item.liveSkinRgb[1] + 0.114f * item.liveSkinRgb[2]
                                        val srcLum = 0.299f * cachedFace.avgRgb[0] + 0.587f * cachedFace.avgRgb[1] + 0.114f * cachedFace.avgRgb[2]
                                        val lumRatio = (liveLum / srcLum.coerceAtLeast(0.10f)).coerceIn(0.72f, 1.32f)
                                        for (c in 0..2) {
                                            val rawRatio = item.liveSkinRgb[c] / cachedFace.avgRgb[c].coerceAtLeast(0.10f)
                                            val ratio = rawRatio.coerceIn(lumRatio * 0.86f, lumRatio * 1.14f)
                                            val blended = 1f + (ratio - 1f) * 0.65f
                                            gain[c] = gain[c] * 0.68f + blended * 0.32f
                                        }

                                        GLES20.glUseProgram(meshProg)
                                        val pLoc = GLES20.glGetAttribLocation(meshProg, "aPos")
                                        val uLoc = GLES20.glGetAttribLocation(meshProg, "aUv")
                                        val aLoc = GLES20.glGetAttribLocation(meshProg, "aAlpha")
                                        GLES20.glEnableVertexAttribArray(pLoc)
                                        GLES20.glVertexAttribPointer(pLoc, 2, GLES20.GL_FLOAT, false, 0, posBuf)
                                        GLES20.glEnableVertexAttribArray(uLoc)
                                        GLES20.glVertexAttribPointer(uLoc, 2, GLES20.GL_FLOAT, false, 0, cachedFace.uvBuf)
                                        GLES20.glEnableVertexAttribArray(aLoc)
                                        GLES20.glVertexAttribPointer(aLoc, 1, GLES20.GL_FLOAT, false, 0, alphaBuf)

                                        GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
                                        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, cachedFace.texId)
                                        GLES20.glUniform1i(GLES20.glGetUniformLocation(meshProg, "uFaceTex"), 1)
                                        GLES20.glUniform1f(GLES20.glGetUniformLocation(meshProg, "uOpacity"), item.opacity)
                                        GLES20.glUniform3f(GLES20.glGetUniformLocation(meshProg, "uColorGain"), gain[0], gain[1], gain[2])

                                        idxBuf.position(0)
                                        GLES20.glDrawElements(GLES20.GL_TRIANGLES, triIndices.size, GLES20.GL_UNSIGNED_SHORT, idxBuf)
                                        GLES20.glDisableVertexAttribArray(pLoc)
                                        GLES20.glDisableVertexAttribArray(uLoc)
                                        GLES20.glDisableVertexAttribArray(aLoc)
                                    }

                                    // Static 2D Mask Quad Pass (works with OR without swapped face)
                                    if (maskTexId != 0 && item.count >= 363) {
                                        val p1x = (item.finalXY[33 * 2] + item.finalXY[133 * 2]) * 0.5f * outW
                                        val p1y = (item.finalXY[33 * 2 + 1] + item.finalXY[133 * 2 + 1]) * 0.5f * outH
                                        val p2x = (item.finalXY[362 * 2] + item.finalXY[263 * 2]) * 0.5f * outW
                                        val p2y = (item.finalXY[362 * 2 + 1] + item.finalXY[263 * 2 + 1]) * 0.5f * outH

                                        val eLx = if (p1x <= p2x) p1x else p2x
                                        val eLy = if (p1x <= p2x) p1y else p2y
                                        val eRx = if (p1x <= p2x) p2x else p1x
                                        val eRy = if (p1x <= p2x) p2y else p1y

                                        val vx = eRx - eLx
                                        val vy = eRy - eLy
                                        val eyeDistPx = max(12f, hypot(vx, vy))
                                        val ux = vx / eyeDistPx
                                        val uy = vy / eyeDistPx
                                        val dx = -uy
                                        val dy = ux
                                        val midX = (eLx + eRx) * 0.5f
                                        val midY = (eLy + eRy) * 0.5f
                                        val quadSize = eyeDistPx / 0.32f

                                        val suCorners = floatArrayOf(-0.5f, 0.5f, -0.5f, 0.5f)
                                        val svCorners = floatArrayOf(0.5f, 0.5f, -0.5f, -0.5f)
                                        for (i in 0 until 4) {
                                            val su = suCorners[i]
                                            val dv = svCorners[i] - 0.06f
                                            val px = midX + (su * ux + dv * dx) * quadSize
                                            val py = midY + (su * uy + dv * dy) * quadSize
                                            reusableMaskPos[i * 2] = (px / outW) * 2f - 1f
                                            reusableMaskPos[i * 2 + 1] = 1f - (py / outH) * 2f
                                        }
                                        maskPosBuf = updateFloatBuf(maskPosBuf, reusableMaskPos, 8)

                                        GLES20.glUseProgram(overlayProg)
                                        val mp = GLES20.glGetAttribLocation(overlayProg, "aPos")
                                        val mu = GLES20.glGetAttribLocation(overlayProg, "aUv")
                                        GLES20.glEnableVertexAttribArray(mp)
                                        GLES20.glVertexAttribPointer(mp, 2, GLES20.GL_FLOAT, false, 0, maskPosBuf)
                                        GLES20.glEnableVertexAttribArray(mu)
                                        GLES20.glVertexAttribPointer(mu, 2, GLES20.GL_FLOAT, false, 0, maskUvBuf)
                                        GLES20.glActiveTexture(GLES20.GL_TEXTURE2)
                                        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTexId)
                                        GLES20.glUniform1i(GLES20.glGetUniformLocation(overlayProg, "uOverlayTex"), 2)
                                        GLES20.glUniform1f(GLES20.glGetUniformLocation(overlayProg, "uAlpha"), if (cachedFace != null) item.opacity else 1f)
                                        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
                                        GLES20.glDisableVertexAttribArray(mp)
                                        GLES20.glDisableVertexAttribArray(mu)
                                    }
                                }

                                GLES20.glDisable(GLES20.GL_BLEND)
                            }

                            EGLExt.eglPresentationTimeANDROID(eglDisplay, encoderEglSurface, ptsUs * 1000L)
                            EGL14.eglSwapBuffers(eglDisplay, encoderEglSurface)
                            drainEncoder(false)

                            val pct = ((ptsUs.toDouble() / durationUs.toDouble()) * 90.0).toInt().coerceIn(0, 90)
                            onProgress(pct)
                        }
                    }

                    if (isEos) decOutputDone = true
                }
            }

            drainEncoder(true)

            // Copy audio track (either DSP processed or original)
            val aExt = audioExtractor
            if (muxerStarted && audioTrackIn >= 0 && audioTrackMuxer >= 0) {
                val audioBuf = ByteBuffer.allocate(256 * 1024)
                val audioInfo = MediaCodec.BufferInfo()
                while (true) {
                    val sampleSize = aExt.readSampleData(audioBuf, 0)
                    if (sampleSize < 0) break
                    audioInfo.offset = 0
                    audioInfo.size = sampleSize
                    audioInfo.presentationTimeUs = aExt.sampleTime
                    audioInfo.flags = aExt.sampleFlags
                    if (audioInfo.presentationTimeUs <= durationUs + 40_000L) {
                        activeMuxer.writeSampleData(audioTrackMuxer, audioBuf, audioInfo)
                    }
                    aExt.advance()
                }
            }
            onProgress(100)
            activeMuxer.stop()
            activeMuxer.release()
            muxer = null
            outputTempFile.exists() && outputTempFile.length() > 0L
        } catch (t: Throwable) {
            Log.e(TAG, "Hardware GL export failed, falling back to Canvas pipeline", t)
            false
        } finally {
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { muxer?.release() }
            runCatching { videoExtractor.release() }
            runCatching { audioExtractor?.release() }
            runCatching { decoderSurface?.release() }
            runCatching { decoderSurfaceTexture?.release() }
            runCatching { stThread?.quitSafely() }
            runCatching { encoderInputSurface?.release() }
            runCatching { detectBitmap?.recycle() }
            runCatching { processedAudioFile?.delete() }
            if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (encoderEglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, encoderEglSurface)
                if (pbufferSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, pbufferSurface)
                if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(eglDisplay, eglContext)
                EGL14.eglTerminate(eglDisplay)
            }
        }
    }

    private data class CachedGlFace(
        val texId: Int,
        val uvBuf: FloatBuffer,
        val baseAlphas: FloatArray,
        val avgRgb: FloatArray,
    )

    private fun drawCamQuad(
        prog: Int,
        oesTexId: Int,
        stMatrix: FloatArray,
        flipY: Boolean,
        posBuf: FloatBuffer,
        uvBuf: FloatBuffer,
    ) {
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glUseProgram(prog)
        val pLoc = GLES20.glGetAttribLocation(prog, "aPos")
        val uLoc = GLES20.glGetAttribLocation(prog, "aUv")
        GLES20.glEnableVertexAttribArray(pLoc)
        GLES20.glVertexAttribPointer(pLoc, 2, GLES20.GL_FLOAT, false, 0, posBuf)
        GLES20.glEnableVertexAttribArray(uLoc)
        GLES20.glVertexAttribPointer(uLoc, 2, GLES20.GL_FLOAT, false, 0, uvBuf)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(prog, "uTexMatrix"), 1, false, stMatrix, 0)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uFlipY"), if (flipY) 1f else 0f)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
        GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uCamTex"), 0)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(pLoc)
        GLES20.glDisableVertexAttribArray(uLoc)
    }

    private fun createFloatBuffer(data: FloatArray): FloatBuffer {
        return ByteBuffer.allocateDirect(data.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply { put(data); position(0) }
    }

    private fun updateFloatBuf(existing: FloatBuffer?, data: FloatArray, length: Int): FloatBuffer {
        val buf = if (existing != null && existing.capacity() >= length) {
            existing
        } else {
            ByteBuffer.allocateDirect(length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        }
        buf.clear()
        buf.put(data, 0, length)
        buf.position(0)
        return buf
    }

    private fun compileShader(type: Int, src: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, src)
        GLES20.glCompileShader(shader)
        return shader
    }

    private fun createProgram(vSrc: String, fSrc: String): Int {
        val prog = GLES20.glCreateProgram()
        GLES20.glAttachShader(prog, compileShader(GLES20.GL_VERTEX_SHADER, vSrc))
        GLES20.glAttachShader(prog, compileShader(GLES20.GL_FRAGMENT_SHADER, fSrc))
        GLES20.glLinkProgram(prog)
        return prog
    }

    private const val CAM_VSH = """
        attribute vec2 aPos;
        attribute vec2 aUv;
        uniform mat4 uTexMatrix;
        uniform float uFlipY;
        varying vec2 vUv;
        void main() {
            vUv = (uTexMatrix * vec4(aUv.x, aUv.y, 0.0, 1.0)).xy;
            float py = mix(aPos.y, -aPos.y, uFlipY);
            gl_Position = vec4(aPos.x, py, 0.0, 1.0);
        }
    """

    private const val CAM_FSH = """
        #extension GL_OES_EGL_image_external : require
        precision mediump float;
        uniform samplerExternalOES uCamTex;
        varying vec2 vUv;
        void main() {
            gl_FragColor = texture2D(uCamTex, vUv);
        }
    """

    private const val MOUTH_VSH = """
        attribute vec2 aPos;
        attribute float aEdge;
        varying float vEdge;
        void main() {
            vEdge = aEdge;
            gl_Position = vec4(aPos, 0.0, 1.0);
        }
    """

    private const val MOUTH_FSH = """
        precision mediump float;
        uniform float uAlpha;
        varying float vEdge;
        void main() {
            vec3 deepCavity = vec3(0.055, 0.015, 0.025);
            vec3 lipShadow = vec3(0.14, 0.04, 0.055);
            gl_FragColor = vec4(mix(deepCavity, lipShadow, vEdge), uAlpha);
        }
    """

    private const val MESH_VSH = """
        attribute vec2 aPos;
        attribute vec2 aUv;
        attribute float aAlpha;
        varying vec2 vUv;
        varying float vAlpha;
        void main() {
            vUv = aUv;
            vAlpha = aAlpha;
            gl_Position = vec4(aPos, 0.0, 1.0);
        }
    """

    private const val MESH_FSH = """
        precision mediump float;
        uniform sampler2D uFaceTex;
        uniform float uOpacity;
        uniform vec3 uColorGain;
        varying vec2 vUv;
        varying float vAlpha;
        void main() {
            vec4 tex = texture2D(uFaceTex, vUv);
            vec3 matched = clamp(tex.rgb * uColorGain, 0.0, 1.0);
            gl_FragColor = vec4(matched, tex.a * vAlpha * uOpacity);
        }
    """

    private const val OVERLAY_VSH = """
        attribute vec2 aPos;
        attribute vec2 aUv;
        varying vec2 vUv;
        void main() {
            vUv = aUv;
            gl_Position = vec4(aPos, 0.0, 1.0);
        }
    """

    private const val OVERLAY_FSH = """
        precision mediump float;
        uniform sampler2D uOverlayTex;
        uniform float uAlpha;
        varying vec2 vUv;
        void main() {
            vec4 c = texture2D(uOverlayTex, vUv);
            gl_FragColor = vec4(c.rgb, c.a * uAlpha);
        }
    """
}
