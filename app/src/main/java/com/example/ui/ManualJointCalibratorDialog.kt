package com.example.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.model.ManualFacePins
import com.example.model.PendingPinCalibratorState
import com.example.ui.theme.MintCyan
import com.example.ui.theme.ObsidianBg
import com.example.ui.theme.SurfaceCard
import com.example.ui.theme.SurfaceGlass
import com.example.ui.theme.SurfaceStroke
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import kotlin.math.hypot
import kotlin.math.roundToInt

private enum class PinStep(
    val titleEn: String,
    val titleBn: String,
    val badge: String,
    val color: Color,
) {
    LEFT_EYE("Left Eye", "বাম চোখ", "L", Color(0xFF00E5C3)),
    RIGHT_EYE("Right Eye", "ডান চোখ", "R", Color(0xFF38BDF8)),
    NOSE("Nose Tip", "নাক", "N", Color(0xFFF59E0B)),
    MOUTH("Mouth", "মুখ", "M", Color(0xFFFF3B5C)),
}

@Composable
fun ManualJointCalibratorDialog(
    state: PendingPinCalibratorState,
    onConfirm: (ManualFacePins) -> Unit,
    onCancel: () -> Unit,
) {
    BackHandler { onCancel() }

    var pins by remember(state) { mutableStateOf(state.initialPins) }
    var activeStep by remember(state) { mutableStateOf(PinStep.LEFT_EYE) }
    var draggingStep by remember { mutableStateOf<PinStep?>(null) }

    fun getPinOffset(step: PinStep): Pair<Float, Float> = when (step) {
        PinStep.LEFT_EYE -> pins.leftEyeX to pins.leftEyeY
        PinStep.RIGHT_EYE -> pins.rightEyeX to pins.rightEyeY
        PinStep.NOSE -> pins.noseX to pins.noseY
        PinStep.MOUTH -> pins.mouthX to pins.mouthY
    }

    fun setPinOffset(step: PinStep, nx: Float, ny: Float) {
        val cx = nx.coerceIn(0.03f, 0.97f)
        val cy = ny.coerceIn(0.03f, 0.97f)
        pins = when (step) {
            PinStep.LEFT_EYE -> pins.copy(leftEyeX = cx, leftEyeY = cy)
            PinStep.RIGHT_EYE -> pins.copy(rightEyeX = cx, rightEyeY = cy)
            PinStep.NOSE -> pins.copy(noseX = cx, noseY = cy)
            PinStep.MOUTH -> pins.copy(mouthX = cx, mouthY = cy)
        }
    }

    val aspect = (state.bitmap.width.toFloat() / state.bitmap.height.coerceAtLeast(1)).coerceIn(0.55f, 1.5f)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(ObsidianBg.copy(alpha = 0.96f))
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .navigationBarsPadding()
            .padding(16.dp)
            .testTag("manual_joint_calibrator"),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // Header
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .widthIn(max = 560.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "Pin Face Joints • চোখ, নাক ও মুখ সিলেক্ট",
                    style = MaterialTheme.typography.titleMedium,
                    color = MintCyan,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = if (state.isAutoFallback) {
                        "Auto detection missed this style — tap or drag the 4 pins below • এই ছবির চোখ/নাক/মুখ চিহ্নিত করুন"
                    } else {
                        "Drag or tap to refine alignment • সঠিক স্থানে পিন সরিয়ে নিন"
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = TextMuted,
                )
            }
            IconButton(
                onClick = onCancel,
                modifier = Modifier
                    .minimumInteractiveComponentSize()
                    .testTag("pin_cancel_button"),
            ) {
                Icon(Icons.Filled.Close, contentDescription = "Close • বন্ধ", tint = TextPrimary)
            }
        }

        // Step Chips
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .widthIn(max = 560.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            PinStep.entries.forEach { step ->
                val selected = activeStep == step
                Surface(
                    onClick = { activeStep = step },
                    color = if (selected) step.color.copy(alpha = 0.2f) else SurfaceCard,
                    shape = RoundedCornerShape(12.dp),
                    border = BorderStroke(if (selected) 2.dp else 1.dp, if (selected) step.color else SurfaceStroke),
                    modifier = Modifier
                        .weight(1f)
                        .testTag("pin_step_${step.name}"),
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 4.dp, vertical = 8.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        Text(step.titleEn, fontSize = 10.sp, fontWeight = FontWeight.Bold, color = step.color, maxLines = 1)
                        Text(step.titleBn, fontSize = 9.sp, color = TextMuted, maxLines = 1)
                    }
                }
            }
        }

        // Interactive Image + Draggable Pins Canvas
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .widthIn(max = 560.dp),
            contentAlignment = Alignment.Center,
        ) {
            BoxWithConstraints(
                modifier = Modifier
                    .aspectRatio(aspect)
                    .clip(RoundedCornerShape(18.dp))
                    .background(SurfaceCard),
            ) {
                val widthPx = with(LocalDensity.current) { maxWidth.toPx() }.coerceAtLeast(1f)
                val heightPx = with(LocalDensity.current) { maxHeight.toPx() }.coerceAtLeast(1f)

                Image(
                    bitmap = state.bitmap.asImageBitmap(),
                    contentDescription = "Uploaded face calibration preview",
                    contentScale = ContentScale.FillBounds,
                    modifier = Modifier.fillMaxSize(),
                )

                // Guide triangle & interaction layer
                Canvas(
                    modifier = Modifier
                        .fillMaxSize()
                        .pointerInput(Unit) {
                            detectTapGestures { offset ->
                                val nx = offset.x / widthPx
                                val ny = offset.y / heightPx
                                setPinOffset(activeStep, nx, ny)
                                val idx = PinStep.entries.indexOf(activeStep)
                                if (idx < PinStep.entries.lastIndex) {
                                    activeStep = PinStep.entries[idx + 1]
                                }
                            }
                        }
                        .pointerInput(Unit) {
                            detectDragGestures(
                                onDragStart = { offset ->
                                    val nx = offset.x / widthPx
                                    val ny = offset.y / heightPx
                                    var closest = activeStep
                                    var minD = Float.MAX_VALUE
                                    for (s in PinStep.entries) {
                                        val (px, py) = getPinOffset(s)
                                        val d = hypot(nx - px, ny - py)
                                        if (d < minD) {
                                            minD = d
                                            closest = s
                                        }
                                    }
                                    draggingStep = closest
                                    activeStep = closest
                                },
                                onDrag = { change, _ ->
                                    change.consume()
                                    val step = draggingStep ?: activeStep
                                    setPinOffset(step, change.position.x / widthPx, change.position.y / heightPx)
                                },
                                onDragEnd = { draggingStep = null },
                                onDragCancel = { draggingStep = null },
                            )
                        },
                ) {
                    val lPt = Offset(pins.leftEyeX * size.width, pins.leftEyeY * size.height)
                    val rPt = Offset(pins.rightEyeX * size.width, pins.rightEyeY * size.height)
                    val nPt = Offset(pins.noseX * size.width, pins.noseY * size.height)
                    val mPt = Offset(pins.mouthX * size.width, pins.mouthY * size.height)

                    drawLine(MintCyan.copy(alpha = 0.65f), lPt, rPt, strokeWidth = 3f)
                    drawLine(Color(0xFFF59E0B).copy(alpha = 0.55f), lPt, nPt, strokeWidth = 2.5f)
                    drawLine(Color(0xFFF59E0B).copy(alpha = 0.55f), rPt, nPt, strokeWidth = 2.5f)
                    drawLine(Color(0xFFFF3B5C).copy(alpha = 0.6f), nPt, mPt, strokeWidth = 3f)
                }

                // Visible Pin Handles
                PinStep.entries.forEach { step ->
                    val (px, py) = getPinOffset(step)
                    val isSelected = activeStep == step
                    val offsetX = (px * widthPx).roundToInt() - with(LocalDensity.current) { 16.dp.roundToPx() }
                    val offsetY = (py * heightPx).roundToInt() - with(LocalDensity.current) { 16.dp.roundToPx() }

                    Box(
                        modifier = Modifier
                            .offset { IntOffset(offsetX, offsetY) }
                            .size(32.dp)
                            .clip(CircleShape)
                            .background(step.color.copy(alpha = if (isSelected) 0.95f else 0.78f)),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = step.badge,
                            color = ObsidianBg,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.ExtraBold,
                        )
                    }
                }
            }
        }

        // Bottom Actions
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .widthIn(max = 560.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Surface(
                onClick = {
                    pins = ManualFacePins()
                    activeStep = PinStep.LEFT_EYE
                },
                color = SurfaceGlass,
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(1.dp, SurfaceStroke),
                modifier = Modifier
                    .height(50.dp)
                    .testTag("pin_reset_button"),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 16.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Icon(Icons.Filled.Refresh, contentDescription = null, tint = TextPrimary, modifier = Modifier.size(18.dp))
                    Text("Reset • রিসেট", style = MaterialTheme.typography.labelMedium, color = TextPrimary)
                }
            }

            Button(
                onClick = { onConfirm(pins) },
                colors = ButtonDefaults.buttonColors(containerColor = MintCyan, contentColor = ObsidianBg),
                shape = RoundedCornerShape(14.dp),
                contentPadding = PaddingValues(horizontal = 16.dp),
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp)
                    .testTag("pin_apply_button"),
            ) {
                Icon(Icons.Filled.Check, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(
                    text = "Apply Face • সেট করুন",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.Bold,
                )
            }
        }
    }
}
