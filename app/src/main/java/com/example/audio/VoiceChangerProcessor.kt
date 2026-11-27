package com.example.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.util.Log
import com.example.model.VoicePresetId
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.tanh

object VoiceChangerProcessor {

    private const val TAG = "VoiceChangerProc"
    private const val TARGET_RATE = 44100
    private const val CODEC_TIMEOUT_US = 10_000L

    fun needsAudioProcessing(
        preset: VoicePresetId,
        customAudioPath: String?,
        dubCustomAudio: Boolean,
    ): Boolean {
        if (preset == VoicePresetId.CUSTOM) return customAudioPath != null
        if (preset != VoicePresetId.ORIGINAL) return true
        return dubCustomAudio && !customAudioPath.isNullOrBlank()
    }

    /**
     * Generates a temporary processed M4A audio file from the source video's audio (and/or custom audio track).
     * Returns null if there is no audio to output (or if processing is unneeded / fails safely).
     */
    fun createProcessedAudioM4a(
        context: Context,
        sourceVideoUri: Uri?,
        maxDurationUs: Long,
        preset: VoicePresetId,
        customAudioPath: String?,
        dubCustomAudio: Boolean,
    ): File? {
        val customPcm = if (!customAudioPath.isNullOrBlank() && (preset == VoicePresetId.CUSTOM || dubCustomAudio)) {
            decodeAudioToMonoPcm(context, uri = null, filePath = customAudioPath, targetRate = TARGET_RATE, maxSec = 120)
        } else {
            null
        }

        val srcPcm = if (sourceVideoUri != null && !(preset == VoicePresetId.CUSTOM && dubCustomAudio && customPcm != null)) {
            decodeAudioToMonoPcm(context, uri = sourceVideoUri, filePath = null, targetRate = TARGET_RATE, maxSec = 180)
        } else {
            null
        }

        val targetSamples = ((maxDurationUs.coerceAtLeast(500_000L) / 1_000_000.0) * TARGET_RATE).toInt()
            .coerceIn(TARGET_RATE / 4, TARGET_RATE * 180)

        val baseInput: ShortArray = when {
            srcPcm != null && srcPcm.isNotEmpty() -> srcPcm
            customPcm != null && customPcm.isNotEmpty() -> ShortArray(targetSamples)
            else -> return null
        }

        val processed = processPcmSamples(
            inputMono = baseInput,
            sampleRate = TARGET_RATE,
            preset = preset,
            customAudioPcm = customPcm,
            dubCustomAudio = dubCustomAudio,
            desiredLength = targetSamples,
        )

        val outFile = File(context.cacheDir, "voice_proc_${System.currentTimeMillis()}.m4a")
        return if (encodeMonoPcmToM4a(processed, TARGET_RATE, outFile)) {
            outFile
        } else {
            runCatching { outFile.delete() }
            null
        }
    }

    /**
     * Post-processes an existing MP4 video (e.g. from CameraX Recording) by keeping its video track bit-exact
     * and replacing/remixing its audio track with the selected voice effect or custom audio dub.
     */
    fun remuxMp4WithVoiceEffect(
        context: Context,
        sourceMp4Uri: Uri,
        preset: VoicePresetId,
        customAudioPath: String?,
        dubCustomAudio: Boolean,
        outputTempMp4: File,
    ): Boolean {
        if (!needsAudioProcessing(preset, customAudioPath, dubCustomAudio)) return false

        val videoExtractor = MediaExtractor()
        var procAudioFile: File? = null
        var procAudioExtractor: MediaExtractor? = null
        var muxer: MediaMuxer? = null

        return try {
            videoExtractor.setDataSource(context, sourceMp4Uri, null)
            var videoTrackIn = -1
            var videoFormat: MediaFormat? = null
            var durationUs = 0L
            for (i in 0 until videoExtractor.trackCount) {
                val fmt = videoExtractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("video/")) {
                    videoTrackIn = i
                    videoFormat = fmt
                    durationUs = if (fmt.containsKey(MediaFormat.KEY_DURATION)) fmt.getLong(MediaFormat.KEY_DURATION) else 0L
                    break
                }
            }
            if (videoTrackIn < 0 || videoFormat == null) return false

            if (durationUs <= 0L) {
                for (i in 0 until videoExtractor.trackCount) {
                    val fmt = videoExtractor.getTrackFormat(i)
                    if (fmt.containsKey(MediaFormat.KEY_DURATION)) {
                        durationUs = max(durationUs, fmt.getLong(MediaFormat.KEY_DURATION))
                    }
                }
            }

            procAudioFile = createProcessedAudioM4a(
                context = context,
                sourceVideoUri = sourceMp4Uri,
                maxDurationUs = durationUs.coerceAtLeast(1_000_000L),
                preset = preset,
                customAudioPath = customAudioPath,
                dubCustomAudio = dubCustomAudio,
            )

            muxer = MediaMuxer(outputTempMp4.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            val videoTrackOut = muxer.addTrack(videoFormat)
            var audioTrackOut = -1
            if (procAudioFile != null) {
                procAudioExtractor = MediaExtractor().apply {
                    setDataSource(procAudioFile.absolutePath)
                    if (trackCount > 0) {
                        selectTrack(0)
                        audioTrackOut = muxer.addTrack(getTrackFormat(0))
                    }
                }
            }

            muxer.start()

            val buf = ByteBuffer.allocate(512 * 1024)
            val info = MediaCodec.BufferInfo()

            videoExtractor.selectTrack(videoTrackIn)
            while (true) {
                val sampleSize = videoExtractor.readSampleData(buf, 0)
                if (sampleSize < 0) break
                info.offset = 0
                info.size = sampleSize
                info.presentationTimeUs = videoExtractor.sampleTime
                info.flags = videoExtractor.sampleFlags
                muxer.writeSampleData(videoTrackOut, buf, info)
                videoExtractor.advance()
            }

            if (audioTrackOut >= 0 && procAudioExtractor != null) {
                while (true) {
                    val sampleSize = procAudioExtractor.readSampleData(buf, 0)
                    if (sampleSize < 0) break
                    info.offset = 0
                    info.size = sampleSize
                    info.presentationTimeUs = procAudioExtractor.sampleTime
                    info.flags = procAudioExtractor.sampleFlags
                    if (durationUs <= 0L || info.presentationTimeUs <= durationUs + 40_000L) {
                        muxer.writeSampleData(audioTrackOut, buf, info)
                    }
                    procAudioExtractor.advance()
                }
            }

            muxer.stop()
            true
        } catch (t: Throwable) {
            Log.e(TAG, "remuxMp4WithVoiceEffect failed", t)
            false
        } finally {
            runCatching { videoExtractor.release() }
            runCatching { procAudioExtractor?.release() }
            runCatching { muxer?.release() }
            runCatching { procAudioFile?.delete() }
        }
    }

    /**
     * Synthesizes a 3-second test tone/vocal-like chime (or custom audio clip) through the selected preset
     * and plays it via AudioTrack so the user can audition effects immediately.
     */
    fun playVoicePreview(
        context: Context,
        preset: VoicePresetId,
        customAudioPath: String?,
        dubCustomAudio: Boolean,
    ) {
        val sampleRate = 22050
        val numSamples = sampleRate * 3
        val dry = ShortArray(numSamples)
        for (i in 0 until numSamples) {
            val t = i.toDouble() / sampleRate
            // Expressive speech-like formant sweep + syllable envelope
            val wordEnv = (sin(2.0 * PI * 2.2 * t).let { max(0.0, it) }) * 0.85 + 0.15
            val f0 = 155.0 + 35.0 * sin(2.0 * PI * 1.1 * t)
            val wave = 0.55 * sin(2.0 * PI * f0 * t) +
                0.30 * sin(2.0 * PI * f0 * 2.0 * t) +
                0.15 * sin(2.0 * PI * f0 * 3.0 * t)
            val fadeOut = if (t > 2.7) ((3.0 - t) / 0.3).coerceIn(0.0, 1.0) else 1.0
            dry[i] = (wave * wordEnv * fadeOut * 18000.0).toInt().coerceIn(-32767, 32767).toShort()
        }

        val customPcm = if (!customAudioPath.isNullOrBlank() && (preset == VoicePresetId.CUSTOM || dubCustomAudio)) {
            decodeAudioToMonoPcm(context, uri = null, filePath = customAudioPath, targetRate = sampleRate, maxSec = 4)
        } else {
            null
        }

        val processed = processPcmSamples(
            inputMono = dry,
            sampleRate = sampleRate,
            preset = preset,
            customAudioPcm = customPcm,
            dubCustomAudio = dubCustomAudio,
            desiredLength = numSamples,
        )

        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(processed.size * 2)

        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setBufferSizeInBytes(max(minBuf, processed.size * 2))
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()

        runCatching {
            track.write(processed, 0, processed.size)
            track.play()
            Thread.sleep(3100L)
            track.stop()
        }.also {
            runCatching { track.release() }
        }
    }

    fun processPcmSamples(
        inputMono: ShortArray,
        sampleRate: Int,
        preset: VoicePresetId,
        customAudioPcm: ShortArray?,
        dubCustomAudio: Boolean,
        desiredLength: Int = inputMono.size,
    ): ShortArray {
        val len = desiredLength.coerceAtLeast(1)
        val src = if (inputMono.size >= len) {
            inputMono
        } else {
            ShortArray(len) { idx -> if (idx < inputMono.size) inputMono[idx] else 0 }
        }

        val voiceOut = FloatArray(len)
        val hasCustomTrack = customAudioPcm != null && customAudioPcm.isNotEmpty()
        val skipDryVoice = preset == VoicePresetId.CUSTOM && dubCustomAudio && hasCustomTrack

        if (!skipDryVoice) {
            when (preset) {
                VoicePresetId.ORIGINAL -> {
                    for (i in 0 until len) voiceOut[i] = src[i] / 32768f
                }
                VoicePresetId.MONSTER -> {
                    pitchShiftTimeDomain(src, sampleRate, 0.74f, voiceOut)
                    applyLowShelfBoost(voiceOut, sampleRate, 240f, 1.85f)
                }
                VoicePresetId.CHIPMUNK -> {
                    pitchShiftTimeDomain(src, sampleRate, 1.42f, voiceOut)
                    applyHighEmphasis(voiceOut, 0.35f)
                }
                VoicePresetId.ROBOT -> {
                    applyRobotModulation(src, sampleRate, voiceOut)
                }
                VoicePresetId.GHOST -> {
                    pitchShiftTimeDomain(src, sampleRate, 0.86f, voiceOut)
                    applyGhostEcho(voiceOut, sampleRate)
                }
                VoicePresetId.RADIO -> {
                    applyStudioRadio(src, sampleRate, voiceOut)
                }
                VoicePresetId.CUSTOM -> {
                    pitchShiftTimeDomain(src, sampleRate, 0.92f, voiceOut)
                }
            }
        }

        if ((preset == VoicePresetId.CUSTOM || dubCustomAudio) && hasCustomTrack) {
            val custom = customAudioPcm
            val customGain = if (preset == VoicePresetId.CUSTOM && dubCustomAudio) 0.94f else 0.72f
            val voiceGain = if (skipDryVoice) 0f else 0.78f
            for (i in 0 until len) {
                val cSample = (custom[i % custom.size] / 32768f) * customGain
                voiceOut[i] = voiceOut[i] * voiceGain + cSample
            }
        }

        val out = ShortArray(len)
        for (i in 0 until len) {
            val limited = tanh(voiceOut[i].toDouble() * 1.15).toFloat()
            out[i] = (limited * 31500f).toInt().coerceIn(-32767, 32767).toShort()
        }
        return out
    }

    private fun pitchShiftTimeDomain(
        src: ShortArray,
        sampleRate: Int,
        pitchFactor: Float,
        out: FloatArray,
    ) {
        val windowSamples = (0.065f * sampleRate).toInt().coerceAtLeast(256)
        val ratePerSample = (1.0f - pitchFactor) / windowSamples
        var phaseA = 0.0
        for (i in out.indices) {
            phaseA = (phaseA + ratePerSample)
            while (phaseA < 0.0) phaseA += 1.0
            while (phaseA >= 1.0) phaseA -= 1.0
            val phaseB = (phaseA + 0.5) % 1.0

            val delayA = phaseA * windowSamples
            val delayB = phaseB * windowSamples
            val wA = sin(phaseA * PI).toFloat()
            val wB = sin(phaseB * PI).toFloat()

            val sA = sampleFrac(src, i - delayA)
            val sB = sampleFrac(src, i - delayB)
            out[i] = (sA * wA + sB * wB) * 0.92f
        }
    }

    private fun sampleFrac(src: ShortArray, pos: Double): Float {
        if (pos <= 0.0) return src[0] / 32768f
        val idx0 = pos.toInt().coerceIn(0, src.size - 1)
        val idx1 = (idx0 + 1).coerceAtMost(src.size - 1)
        val frac = (pos - idx0).toFloat()
        val a = src[idx0] / 32768f
        val b = src[idx1] / 32768f
        return a + (b - a) * frac
    }

    private fun applyLowShelfBoost(buf: FloatArray, sampleRate: Int, cutoffHz: Float, boost: Float) {
        val alpha = 1f - exp((-2.0 * PI * cutoffHz / sampleRate)).toFloat()
        var lp = 0f
        for (i in buf.indices) {
            lp += alpha * (buf[i] - lp)
            buf[i] = buf[i] + lp * (boost - 1f)
        }
    }

    private fun applyHighEmphasis(buf: FloatArray, amount: Float) {
        var prev = 0f
        for (i in buf.indices) {
            val x = buf[i]
            buf[i] = x + (x - prev) * amount
            prev = x
        }
    }

    private fun applyRobotModulation(src: ShortArray, sampleRate: Int, out: FloatArray) {
        val hpAlpha = exp((-2.0 * PI * 300.0 / sampleRate)).toFloat()
        val lpAlpha = 1f - exp((-2.0 * PI * 2400.0 / sampleRate)).toFloat()
        var hpState = 0f
        var prevIn = 0f
        var lpState = 0f
        for (i in out.indices) {
            val x = src[i] / 32768f
            hpState = hpAlpha * (hpState + x - prevIn)
            prevIn = x
            lpState += lpAlpha * (hpState - lpState)

            val lfoPhase = ((i.toDouble() * 56.0) / sampleRate) % 1.0
            val saw = (lfoPhase * 2.0 - 1.0).toFloat()
            val mod = 0.25f + 0.75f * saw
            out[i] = lpState * mod * 1.45f
        }
    }

    private fun applyGhostEcho(buf: FloatArray, sampleRate: Int) {
        val delaySamples = (0.19f * sampleRate).toInt().coerceAtLeast(1)
        val delayLine = FloatArray(delaySamples)
        val lpAlpha = 1f - exp((-2.0 * PI * 1800.0 / sampleRate)).toFloat()
        var dIdx = 0
        var lpState = 0f
        for (i in buf.indices) {
            val delayed = delayLine[dIdx]
            lpState += lpAlpha * (delayed - lpState)
            val dry = buf[i]
            delayLine[dIdx] = dry + lpState * 0.44f
            buf[i] = dry * 0.88f + lpState * 0.65f
            dIdx = (dIdx + 1) % delaySamples
        }
    }

    private fun applyStudioRadio(src: ShortArray, sampleRate: Int, out: FloatArray) {
        val hpAlpha = exp((-2.0 * PI * 260.0 / sampleRate)).toFloat()
        val lpAlpha = 1f - exp((-2.0 * PI * 3400.0 / sampleRate)).toFloat()
        var hpState = 0f
        var prevIn = 0f
        var lpState = 0f
        for (i in out.indices) {
            val x = src[i] / 32768f
            hpState = hpAlpha * (hpState + x - prevIn)
            prevIn = x
            lpState += lpAlpha * (hpState - lpState)
            val driven = tanh((lpState * 2.6f).toDouble()).toFloat()
            out[i] = driven * 0.95f
        }
    }

    fun decodeAudioToMonoPcm(
        context: Context,
        uri: Uri?,
        filePath: String?,
        targetRate: Int,
        maxSec: Int,
    ): ShortArray? {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        return try {
            if (uri != null) {
                extractor.setDataSource(context, uri, null)
            } else if (!filePath.isNullOrBlank()) {
                extractor.setDataSource(filePath)
            } else {
                return null
            }

            var audioTrackIdx = -1
            var audioFmt: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("audio/")) {
                    audioTrackIdx = i
                    audioFmt = fmt
                    break
                }
            }
            val fmt = audioFmt ?: return null
            if (audioTrackIdx < 0) return null
            extractor.selectTrack(audioTrackIdx)

            val mime = fmt.getString(MediaFormat.KEY_MIME) ?: return null
            var srcRate = if (fmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE) else targetRate
            var srcChannels = if (fmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT) else 1

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(fmt, null, null, 0)
            codec.start()

            val pcmBytes = ByteArrayOutputStream(256 * 1024)
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            val maxSrcSamples = maxSec * srcRate * srcChannels * 2

            while (!outputDone && pcmBytes.size() < maxSrcSamples * 2) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(CODEC_TIMEOUT_US)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)
                        val size = if (inBuf != null) extractor.readSampleData(inBuf, 0) else -1
                        if (size < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, CODEC_TIMEOUT_US)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val outFmt = codec.outputFormat
                        if (outFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            srcRate = outFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        }
                        if (outFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            srcChannels = outFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        }
                    }
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null && info.size > 0) {
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            val chunk = ByteArray(info.size)
                            outBuf.get(chunk)
                            pcmBytes.write(chunk)
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                }
            }

            val raw = pcmBytes.toByteArray()
            val totalShorts = raw.size / 2
            val frames = totalShorts / srcChannels.coerceAtLeast(1)
            if (frames <= 0) return null

            val shortBuf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            val monoNative = ShortArray(frames)
            for (f in 0 until frames) {
                var sum = 0
                for (c in 0 until srcChannels.coerceAtLeast(1)) {
                    sum += shortBuf.get(f * srcChannels + c).toInt()
                }
                monoNative[f] = (sum / srcChannels.coerceAtLeast(1)).toShort()
            }

            if (srcRate == targetRate) return monoNative

            val outLen = ((frames.toDouble() * targetRate) / srcRate).toInt().coerceAtLeast(1)
            val resampled = ShortArray(outLen)
            val ratio = srcRate.toDouble() / targetRate.toDouble()
            for (i in 0 until outLen) {
                val pos = i * ratio
                val idx0 = pos.toInt().coerceIn(0, monoNative.size - 1)
                val idx1 = (idx0 + 1).coerceAtMost(monoNative.size - 1)
                val frac = (pos - idx0).toFloat()
                resampled[i] = (monoNative[idx0] + (monoNative[idx1] - monoNative[idx0]) * frac).toInt().toShort()
            }
            resampled
        } catch (t: Throwable) {
            Log.e(TAG, "decodeAudioToMonoPcm failed", t)
            null
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { extractor.release() }
        }
    }

    private fun encodeMonoPcmToM4a(pcm: ShortArray, sampleRate: Int, outFile: File): Boolean {
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        return try {
            val fmt = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, sampleRate, 1).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, 96_000)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16384)
            }
            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
            encoder.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            encoder.start()

            muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var trackIndex = -1
            var muxerStarted = false

            val byteData = ByteArray(pcm.size * 2)
            ByteBuffer.wrap(byteData).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().put(pcm)

            val info = MediaCodec.BufferInfo()
            var offsetBytes = 0
            var inputDone = false
            var outputDone = false
            var encodedSamples = 0L

            while (!outputDone) {
                if (!inputDone) {
                    val inIdx = encoder.dequeueInputBuffer(CODEC_TIMEOUT_US)
                    if (inIdx >= 0) {
                        val inBuf = encoder.getInputBuffer(inIdx)
                        if (inBuf == null || offsetBytes >= byteData.size) {
                            encoder.queueInputBuffer(
                                inIdx,
                                0,
                                0,
                                (encodedSamples * 1_000_000L) / sampleRate,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            inputDone = true
                        } else {
                            inBuf.clear()
                            val chunkSize = min(inBuf.remaining(), byteData.size - offsetBytes)
                            inBuf.put(byteData, offsetBytes, chunkSize)
                            val ptsUs = (encodedSamples * 1_000_000L) / sampleRate
                            encodedSamples += chunkSize / 2
                            offsetBytes += chunkSize
                            encoder.queueInputBuffer(inIdx, 0, chunkSize, ptsUs, 0)
                        }
                    }
                }

                val outIdx = encoder.dequeueOutputBuffer(info, CODEC_TIMEOUT_US)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        trackIndex = muxer.addTrack(encoder.outputFormat)
                        muxer.start()
                        muxerStarted = true
                    }
                    outIdx >= 0 -> {
                        val outBuf = encoder.getOutputBuffer(outIdx)
                        if (outBuf != null && info.size > 0 && muxerStarted && (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            muxer.writeSampleData(trackIndex, outBuf, info)
                        }
                        encoder.releaseOutputBuffer(outIdx, false)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                }
            }

            if (muxerStarted) muxer.stop()
            muxerStarted && outFile.exists() && outFile.length() > 0L
        } catch (t: Throwable) {
            Log.e(TAG, "encodeMonoPcmToM4a failed", t)
            false
        } finally {
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { muxer?.release() }
        }
    }
}
