package com.example.vision

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import com.example.model.MaskOverlayId
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max

object OverlayMaskAssets {

    private const val SIZE = 512f
    private const val ANCHOR_LX = 0.34f
    private const val ANCHOR_RX = 0.66f
    private const val ANCHOR_EY = 0.56f

    private val bitmapCache = HashMap<MaskOverlayId, Bitmap>()

    @Synchronized
    fun getMaskBitmap(maskId: MaskOverlayId): Bitmap? {
        if (maskId == MaskOverlayId.NONE) return null
        val existing = bitmapCache[maskId]
        if (existing != null && !existing.isRecycled) return existing

        val bmp = Bitmap.createBitmap(SIZE.toInt(), SIZE.toInt(), Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val lx = SIZE * ANCHOR_LX
        val rx = SIZE * ANCHOR_RX
        val ey = SIZE * ANCHOR_EY
        val eyeDist = rx - lx
        val cx = SIZE * 0.5f

        when (maskId) {
            MaskOverlayId.SUNGLASSES -> {
                val lensW = eyeDist * 0.78f
                val lensH = eyeDist * 0.52f
                val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    style = Paint.Style.STROKE
                    strokeWidth = 10f
                    strokeCap = Paint.Cap.ROUND
                    color = Color.parseColor("#0F172A")
                }
                canvas.drawLine(lx - lensW * 0.62f, ey - lensH * 0.15f, lx - lensW * 0.92f, ey - lensH * 0.25f, strokePaint)
                canvas.drawLine(rx + lensW * 0.62f, ey - lensH * 0.15f, rx + lensW * 0.92f, ey - lensH * 0.25f, strokePaint)

                val bridge = Path().apply {
                    moveTo(lx + lensW * 0.42f, ey - lensH * 0.12f)
                    quadTo(cx, ey - lensH * 0.32f, rx - lensW * 0.42f, ey - lensH * 0.12f)
                }
                canvas.drawPath(bridge, strokePaint)

                val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    style = Paint.Style.STROKE
                    strokeWidth = 5f
                    color = Color.parseColor("#00E5C3")
                }
                for (ex in floatArrayOf(lx, rx)) {
                    val rect = RectF(ex - lensW * 0.52f, ey - lensH * 0.44f, ex + lensW * 0.52f, ey + lensH * 0.44f)
                    val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        shader = LinearGradient(
                            rect.left, rect.top, rect.right, rect.bottom,
                            intArrayOf(Color.parseColor("#0E172A"), Color.parseColor("#072A32"), Color.parseColor("#050A14")),
                            floatArrayOf(0f, 0.55f, 1f),
                            Shader.TileMode.CLAMP,
                        )
                    }
                    canvas.drawRoundRect(rect, 22f, 22f, fillPaint)
                    canvas.drawRoundRect(rect, 22f, 22f, borderPaint)

                    val glint = Path().apply {
                        moveTo(ex - lensW * 0.35f, ey - lensH * 0.40f)
                        lineTo(ex - lensW * 0.08f, ey - lensH * 0.40f)
                        lineTo(ex - lensW * 0.30f, ey + lensH * 0.40f)
                        lineTo(ex - lensW * 0.48f, ey + lensH * 0.40f)
                        close()
                    }
                    canvas.drawPath(glint, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(46, 255, 255, 255) })
                }
            }

            MaskOverlayId.CROWN -> {
                val baseY = ey - eyeDist * 0.85f
                val cw = eyeDist * 1.65f
                val ch = eyeDist * 0.92f
                val crownPath = Path().apply {
                    moveTo(cx - cw * 0.48f, baseY)
                    lineTo(cx - cw * 0.56f, baseY - ch * 0.72f)
                    lineTo(cx - cw * 0.28f, baseY - ch * 0.36f)
                    lineTo(cx, baseY - ch)
                    lineTo(cx + cw * 0.28f, baseY - ch * 0.36f)
                    lineTo(cx + cw * 0.56f, baseY - ch * 0.72f)
                    lineTo(cx + cw * 0.48f, baseY)
                    close()
                }
                val goldPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    shader = LinearGradient(
                        cx, baseY - ch, cx, baseY,
                        intArrayOf(Color.parseColor("#FFF3A1"), Color.parseColor("#F5B700"), Color.parseColor("#B46900")),
                        floatArrayOf(0f, 0.45f, 1f),
                        Shader.TileMode.CLAMP,
                    )
                }
                canvas.drawPath(crownPath, goldPaint)
                canvas.drawPath(
                    crownPath,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        style = Paint.Style.STROKE
                        strokeWidth = 5f
                        color = Color.parseColor("#FFF7CC")
                    },
                )
                val band = RectF(cx - cw * 0.5f, baseY - 14f, cx + cw * 0.5f, baseY + 10f)
                canvas.drawRoundRect(band, 10f, 10f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#D97706") })
                canvas.drawRoundRect(
                    band,
                    10f,
                    10f,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        style = Paint.Style.STROKE
                        strokeWidth = 3f
                        color = Color.parseColor("#FDE68A")
                    },
                )
                val gemRing = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    style = Paint.Style.STROKE
                    strokeWidth = 2.5f
                    color = Color.WHITE
                }
                val gems = listOf(
                    Triple(cx, baseY - ch * 0.45f, Color.parseColor("#00E5C3") to 12f),
                    Triple(cx - cw * 0.28f, baseY - 2f, Color.parseColor("#FF3B5C") to 9f),
                    Triple(cx + cw * 0.28f, baseY - 2f, Color.parseColor("#FF3B5C") to 9f),
                    Triple(cx, baseY - 2f, Color.parseColor("#38BDF8") to 10f),
                )
                for ((gx, gy, colRad) in gems) {
                    canvas.drawCircle(gx, gy, colRad.second, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = colRad.first })
                    canvas.drawCircle(gx, gy, colRad.second, gemRing)
                }
            }

            MaskOverlayId.VISOR -> {
                val vw = eyeDist * 2.02f
                val vh = eyeDist * 0.62f
                val visorPath = Path().apply {
                    moveTo(cx - vw * 0.5f, ey - vh * 0.35f)
                    quadTo(cx, ey - vh * 0.55f, cx + vw * 0.5f, ey - vh * 0.35f)
                    lineTo(cx + vw * 0.46f, ey + vh * 0.32f)
                    lineTo(cx + vw * 0.14f, ey + vh * 0.44f)
                    lineTo(cx, ey + vh * 0.22f)
                    lineTo(cx - vw * 0.14f, ey + vh * 0.44f)
                    lineTo(cx - vw * 0.46f, ey + vh * 0.32f)
                    close()
                }
                canvas.drawPath(
                    visorPath,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        shader = LinearGradient(
                            cx - vw * 0.5f, ey, cx + vw * 0.5f, ey,
                            intArrayOf(
                                Color.argb(224, 0, 229, 195),
                                Color.argb(184, 56, 189, 248),
                                Color.argb(219, 255, 59, 92),
                            ),
                            null,
                            Shader.TileMode.CLAMP,
                        )
                    },
                )
                canvas.drawPath(
                    visorPath,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        style = Paint.Style.STROKE
                        strokeWidth = 5f
                        color = Color.parseColor("#E0F2FE")
                    },
                )
                val scanPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(72, 255, 255, 255)
                    strokeWidth = 2f
                }
                var sy = ey - vh * 0.22f
                while (sy <= ey + vh * 0.22f) {
                    canvas.drawLine(cx - vw * 0.38f, sy, cx + vw * 0.38f, sy, scanPaint)
                    sy += 10f
                }
            }

            MaskOverlayId.CAT_EARS -> {
                val earBaseY = ey - eyeDist * 0.85f
                val earH = eyeDist * 0.78f
                val earW = eyeDist * 0.58f
                for (side in intArrayOf(-1, 1)) {
                    val ex = cx + side * eyeDist * 0.62f
                    val outer = Path().apply {
                        moveTo(ex - side * earW * 0.46f, earBaseY + 18f)
                        lineTo(ex + side * earW * 0.18f, earBaseY - earH)
                        lineTo(ex + side * earW * 0.56f, earBaseY + 6f)
                        close()
                    }
                    canvas.drawPath(outer, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#141824") })
                    canvas.drawPath(
                        outer,
                        Paint(Paint.ANTI_ALIAS_FLAG).apply {
                            style = Paint.Style.STROKE
                            strokeWidth = 5f
                            color = Color.parseColor("#FF5C8A")
                        },
                    )
                    val inner = Path().apply {
                        moveTo(ex - side * earW * 0.24f, earBaseY + 6f)
                        lineTo(ex + side * earW * 0.15f, earBaseY - earH * 0.62f)
                        lineTo(ex + side * earW * 0.36f, earBaseY)
                        close()
                    }
                    canvas.drawPath(inner, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#FF709D") })
                }
                val noseY = ey + eyeDist * 0.42f
                val nose = Path().apply {
                    moveTo(cx - 14f, noseY - 6f)
                    lineTo(cx + 14f, noseY - 6f)
                    lineTo(cx, noseY + 12f)
                    close()
                }
                canvas.drawPath(nose, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#FF5C8A") })
                val whiskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(216, 255, 255, 255)
                    strokeWidth = 4f
                    strokeCap = Paint.Cap.ROUND
                }
                for (side in intArrayOf(-1, 1)) {
                    for (dy in floatArrayOf(-10f, 4f, 18f)) {
                        canvas.drawLine(cx + side * 44f, noseY + dy * 0.4f, cx + side * 124f, noseY + dy, whiskPaint)
                    }
                }
            }

            MaskOverlayId.PHANTOM_MASK -> {
                val mw = eyeDist * 2.15f
                val mh = eyeDist * 1.15f
                val maskPath = Path().apply {
                    fillType = Path.FillType.EVEN_ODD
                    moveTo(cx - mw * 0.48f, ey - mh * 0.12f)
                    cubicTo(cx - mw * 0.45f, ey - mh * 0.62f, cx - mw * 0.12f, ey - mh * 0.52f, cx, ey - mh * 0.34f)
                    cubicTo(cx + mw * 0.12f, ey - mh * 0.52f, cx + mw * 0.45f, ey - mh * 0.62f, cx + mw * 0.48f, ey - mh * 0.12f)
                    cubicTo(cx + mw * 0.46f, ey + mh * 0.34f, cx + mw * 0.18f, ey + mh * 0.36f, cx, ey + mh * 0.24f)
                    cubicTo(cx - mw * 0.18f, ey + mh * 0.36f, cx - mw * 0.46f, ey + mh * 0.34f, cx - mw * 0.48f, ey - mh * 0.12f)
                    close()
                    addOval(RectF(lx - 38f, ey - 22f, lx + 38f, ey + 22f), Path.Direction.CW)
                    addOval(RectF(rx - 38f, ey - 22f, rx + 38f, ey + 22f), Path.Direction.CW)
                }
                canvas.drawPath(
                    maskPath,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        shader = LinearGradient(
                            cx - mw * 0.5f, ey - mh * 0.4f, cx + mw * 0.5f, ey + mh * 0.3f,
                            intArrayOf(Color.parseColor("#E2E8F0"), Color.parseColor("#F8FAFC"), Color.parseColor("#94A3B8")),
                            floatArrayOf(0f, 0.5f, 1f),
                            Shader.TileMode.CLAMP,
                        )
                    },
                )
                canvas.drawPath(
                    maskPath,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        style = Paint.Style.STROKE
                        strokeWidth = 4f
                        color = Color.parseColor("#00E5C3")
                    },
                )
            }

            MaskOverlayId.NONE -> Unit
        }

        bitmapCache[maskId] = bmp
        return bmp
    }

    fun drawMaskOnCanvas(
        canvas: Canvas,
        width: Int,
        height: Int,
        maskId: MaskOverlayId,
        landmarksXY: FloatArray,
        mirrored: Boolean,
    ) {
        if (maskId == MaskOverlayId.NONE || landmarksXY.size < 363 * 2) return
        val maskBmp = getMaskBitmap(maskId) ?: return

        fun mapX(nx: Float) = (if (mirrored) 1f - nx else nx) * width
        fun mapY(ny: Float) = ny * height

        val p1x = (mapX(landmarksXY[33 * 2]) + mapX(landmarksXY[133 * 2])) * 0.5f
        val p1y = (mapY(landmarksXY[33 * 2 + 1]) + mapY(landmarksXY[133 * 2 + 1])) * 0.5f
        val p2x = (mapX(landmarksXY[362 * 2]) + mapX(landmarksXY[263 * 2])) * 0.5f
        val p2y = (mapY(landmarksXY[362 * 2 + 1]) + mapY(landmarksXY[263 * 2 + 1])) * 0.5f

        val eLx = if (p1x <= p2x) p1x else p2x
        val eLy = if (p1x <= p2x) p1y else p2y
        val eRx = if (p1x <= p2x) p2x else p1x
        val eRy = if (p1x <= p2x) p2y else p1y

        val eyeDist = max(12f, hypot(eRx - eLx, eRy - eLy))
        val angleDeg = (atan2((eRy - eLy).toDouble(), (eRx - eLx).toDouble()) * 180.0 / PI).toFloat()
        val midX = (eLx + eRx) * 0.5f
        val midY = (eLy + eRy) * 0.5f
        val quadSize = eyeDist / 0.32f
        val scale = quadSize / maskBmp.width.toFloat()

        val matrix = Matrix().apply {
            postTranslate(-maskBmp.width * 0.5f, -maskBmp.height * ANCHOR_EY)
            postScale(scale, scale)
            postRotate(angleDeg)
            postTranslate(midX, midY)
        }
        canvas.drawBitmap(maskBmp, matrix, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
    }
}
