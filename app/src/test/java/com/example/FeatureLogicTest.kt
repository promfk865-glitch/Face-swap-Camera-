package com.example

import com.example.audio.VoiceChangerProcessor
import com.example.model.ManualFacePins
import com.example.model.MaskOverlayId
import com.example.model.VoicePresetId
import com.example.vision.CanonicalFaceTemplate
import com.example.vision.FaceMeshTriangulation
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class FeatureLogicTest {

    @Test
    fun canonicalFaceTemplate_synthesizesValidFullMeshFromManualPins() {
        val pins = ManualFacePins(
            leftEyeX = 0.38f,
            leftEyeY = 0.40f,
            rightEyeX = 0.62f,
            rightEyeY = 0.40f,
            noseX = 0.50f,
            noseY = 0.54f,
            mouthX = 0.50f,
            mouthY = 0.70f,
        )
        val landmarks = CanonicalFaceTemplate.synthesizeLandmarksFromManualPins(pins)
        assertEquals(FaceMeshTriangulation.LANDMARK_COUNT * 2, landmarks.size)
        for (v in landmarks) {
            assertTrue("Landmark coordinate out of bounds: $v", v in 0.005f..0.995f)
        }
        // Left eye outer/inner center stays near left eye pin, right eye stays near right eye pin
        val leftCenterX = (landmarks[33 * 2] + landmarks[133 * 2]) * 0.5f
        val rightCenterX = (landmarks[362 * 2] + landmarks[263 * 2]) * 0.5f
        assertTrue(leftCenterX < rightCenterX)
        assertTrue(abs(leftCenterX - 0.38f) < 0.05f)
        assertTrue(abs(rightCenterX - 0.62f) < 0.05f)
    }

    @Test
    fun voiceChangerProcessor_processesAllPresetsSafelyWithinRange() {
        val sampleRate = 22050
        val len = 4410
        val input = ShortArray(len) { i ->
            (kotlin.math.sin(2.0 * Math.PI * 220.0 * i / sampleRate) * 14000.0).toInt().toShort()
        }
        val customDub = ShortArray(len) { i ->
            (kotlin.math.sin(2.0 * Math.PI * 440.0 * i / sampleRate) * 10000.0).toInt().toShort()
        }

        for (preset in VoicePresetId.entries) {
            val out = VoiceChangerProcessor.processPcmSamples(
                inputMono = input,
                sampleRate = sampleRate,
                preset = preset,
                customAudioPcm = customDub,
                dubCustomAudio = preset == VoicePresetId.CUSTOM,
                desiredLength = len,
            )
            assertEquals(len, out.size)
            val hasNonZero = out.any { it.toInt() != 0 }
            assertTrue("Preset $preset produced silence", hasNonZero)
        }
    }

    @Test
    fun voiceChangerProcessor_needsAudioProcessingLogic() {
        assertFalse(VoiceChangerProcessor.needsAudioProcessing(VoicePresetId.ORIGINAL, null, false))
        assertTrue(VoiceChangerProcessor.needsAudioProcessing(VoicePresetId.MONSTER, null, false))
        assertTrue(VoiceChangerProcessor.needsAudioProcessing(VoicePresetId.ORIGINAL, "/tmp/a.mp3", true))
        assertFalse(VoiceChangerProcessor.needsAudioProcessing(VoicePresetId.CUSTOM, null, true))
        assertTrue(MaskOverlayId.entries.size >= 6)
    }
}
