package com.example.vision

import com.example.model.ManualFacePins
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

object CanonicalFaceTemplate {

    private const val COUNT = FaceMeshTriangulation.LANDMARK_COUNT
    @Volatile
    private var canonicalTemplateXY: FloatArray? = null

    fun registerTemplate(uvXY: FloatArray?) {
        if (uvXY != null && uvXY.size >= COUNT * 2 && canonicalTemplateXY == null) {
            canonicalTemplateXY = uvXY.copyOf(COUNT * 2)
        }
    }

    private fun buildFallbackTemplate(): FloatArray {
        val pts = FloatArray(COUNT * 2) { idx -> if (idx % 2 == 0) 0.5f else 0.5f }
        fun setPt(idx: Int, x: Float, y: Float) {
            pts[idx * 2] = x
            pts[idx * 2 + 1] = y
        }
        setPt(33, 0.34f, 0.42f)
        setPt(133, 0.43f, 0.42f)
        setPt(362, 0.57f, 0.42f)
        setPt(263, 0.66f, 0.42f)
        setPt(4, 0.50f, 0.55f)
        setPt(168, 0.50f, 0.42f)
        setPt(13, 0.50f, 0.66f)
        setPt(14, 0.50f, 0.68f)
        setPt(10, 0.50f, 0.20f)
        setPt(152, 0.50f, 0.85f)
        setPt(234, 0.24f, 0.50f)
        setPt(454, 0.76f, 0.50f)
        return pts
    }

    fun synthesizeLandmarksFromManualPins(pins: ManualFacePins): FloatArray {
        val tpl = canonicalTemplateXY ?: buildFallbackTemplate()

        fun tplX(idx: Int, fallback: Float): Float =
            if (idx * 2 < tpl.size) tpl[idx * 2] else fallback

        fun tplY(idx: Int, fallback: Float): Float =
            if (idx * 2 + 1 < tpl.size) tpl[idx * 2 + 1] else fallback

        val refLx = (tplX(33, 0.36f) + tplX(133, 0.43f)) * 0.5f
        val refLy = (tplY(33, 0.42f) + tplY(133, 0.42f)) * 0.5f
        val refRx = (tplX(362, 0.57f) + tplX(263, 0.64f)) * 0.5f
        val refRy = (tplY(362, 0.42f) + tplY(263, 0.42f)) * 0.5f
        val refMx = (tplX(13, 0.50f) + tplX(14, 0.50f)) * 0.5f
        val refMy = (tplY(13, 0.66f) + tplY(14, 0.68f)) * 0.5f
        val refNx = tplX(4, 0.50f)
        val refNy = tplY(4, 0.55f)

        // Ensure left eye is visually left of right eye
        val leftX: Float
        val leftY: Float
        val rightX: Float
        val rightY: Float
        if (pins.leftEyeX <= pins.rightEyeX) {
            leftX = pins.leftEyeX; leftY = pins.leftEyeY
            rightX = pins.rightEyeX; rightY = pins.rightEyeY
        } else {
            leftX = pins.rightEyeX; leftY = pins.rightEyeY
            rightX = pins.leftEyeX; rightY = pins.leftEyeY
        }

        val refEyeMidX = (refLx + refRx) * 0.5f
        val refEyeMidY = (refLy + refRy) * 0.5f
        val refEx = refRx - refLx
        val refEy = refRy - refLy
        val refEyeDist = max(0.04f, hypot(refEx, refEy))
        val refAngle = atan2(refEy.toDouble(), refEx.toDouble())
        val refDownX = (-sin(refAngle)).toFloat()
        val refDownY = cos(refAngle).toFloat()
        val refMouthDist = max(0.06f, (refMx - refEyeMidX) * refDownX + (refMy - refEyeMidY) * refDownY)
        val refNoseDist = max(0.03f, (refNx - refEyeMidX) * refDownX + (refNy - refEyeMidY) * refDownY)

        val userEyeMidX = (leftX + rightX) * 0.5f
        val userEyeMidY = (leftY + rightY) * 0.5f
        val userEx = rightX - leftX
        val userEy = rightY - leftY
        val userEyeDist = max(0.04f, hypot(userEx, userEy))
        val userAngle = atan2(userEy.toDouble(), userEx.toDouble())
        val cosA = cos(userAngle).toFloat()
        val sinA = sin(userAngle).toFloat()
        val userRightX = cosA
        val userRightY = sinA
        val userDownX = -sinA
        val userDownY = cosA

        val hScale = userEyeDist / refEyeDist
        val userMouthDist = max(
            userEyeDist * 0.45f,
            (pins.mouthX - userEyeMidX) * userDownX + (pins.mouthY - userEyeMidY) * userDownY,
        )
        val vScaleRaw = userMouthDist / refMouthDist
        val vScale = min(hScale * 1.55f, max(hScale * 0.65f, vScaleRaw))

        val refCos = cos(-refAngle).toFloat()
        val refSin = sin(-refAngle).toFloat()
        val userNoseU = (pins.noseX - userEyeMidX) * userRightX + (pins.noseY - userEyeMidY) * userRightY
        val userNoseV = (pins.noseX - userEyeMidX) * userDownX + (pins.noseY - userEyeMidY) * userDownY
        val expectedNoseV = refNoseDist * vScale
        val noseOffsetV = userNoseV - expectedNoseV

        val out = FloatArray(COUNT * 2)
        for (i in 0 until COUNT) {
            val dx = tpl[i * 2] - refEyeMidX
            val dy = tpl[i * 2 + 1] - refEyeMidY
            val u = dx * refCos - dy * refSin
            val v = dx * refSin + dy * refCos

            val noseInfluence = max(0f, 1f - abs(v - refNoseDist) / (refMouthDist * 1.1f))
            val su = u * hScale + userNoseU * noseInfluence * 0.55f
            val sv = v * vScale + noseOffsetV * noseInfluence * 0.55f

            val fx = userEyeMidX + su * userRightX + sv * userDownX
            val fy = userEyeMidY + su * userRightY + sv * userDownY

            out[i * 2] = fx.coerceIn(0.005f, 0.995f)
            out[i * 2 + 1] = fy.coerceIn(0.005f, 0.995f)
        }
        return out
    }
}
