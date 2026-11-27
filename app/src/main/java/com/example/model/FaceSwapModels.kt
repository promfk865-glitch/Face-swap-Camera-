package com.example.model

import android.graphics.Bitmap
import android.net.Uri
import androidx.annotation.DrawableRes
import androidx.camera.video.Quality

enum class VideoResolution(
    val labelEn: String,
    val labelBn: String,
) {
    SD_480P("480p", "৪৮০পি"),
    HD_720P("720p", "৭২০পি"),
    FHD_1080P("1080p", "১০৮০পি");

    val cameraQuality: Quality
        get() = when (this) {
            SD_480P -> Quality.SD
            HD_720P -> Quality.HD
            FHD_1080P -> Quality.FHD
        }
}

enum class MaskOverlayId(
    val id: String,
    val nameEn: String,
    val nameBn: String,
    val badge: String,
) {
    NONE("none", "No Mask", "মাস্ক নেই", "🚫"),
    SUNGLASSES("sunglasses", "Shades", "সানগ্লাস", "🕶️"),
    CROWN("crown", "Crown", "মুকুট", "👑"),
    VISOR("visor", "Visor", "ভাইজর", "🥽"),
    CAT_EARS("cat_ears", "Cat Ears", "বিড়াল কান", "🐱"),
    PHANTOM_MASK("phantom_mask", "Masquerade", "ফ্যান্টম মাস্ক", "🎭");

    companion object {
        fun fromId(id: String?): MaskOverlayId =
            entries.firstOrNull { it.id == id } ?: NONE
    }
}

enum class VoicePresetId(
    val id: String,
    val nameEn: String,
    val nameBn: String,
    val badge: String,
) {
    ORIGINAL("original", "Original", "আসল কণ্ঠ", "🎙️"),
    MONSTER("monster", "Deep Bass", "গম্ভীর", "👹"),
    CHIPMUNK("chipmunk", "Chipmunk", "চিকন কণ্ঠ", "🐿️"),
    ROBOT("robot", "Robot", "রোবট", "🤖"),
    GHOST("ghost", "Ghost Echo", "ভূতের ইকো", "👻"),
    RADIO("radio", "Studio Radio", "স্টুডিও", "📻"),
    CUSTOM("custom", "Custom Audio", "কাস্টম অডিও", "🎵");

    companion object {
        fun fromId(id: String?): VoicePresetId =
            entries.firstOrNull { it.id == id } ?: ORIGINAL
    }
}

data class ManualFacePins(
    val leftEyeX: Float = 0.36f,
    val leftEyeY: Float = 0.42f,
    val rightEyeX: Float = 0.64f,
    val rightEyeY: Float = 0.42f,
    val noseX: Float = 0.50f,
    val noseY: Float = 0.56f,
    val mouthX: Float = 0.50f,
    val mouthY: Float = 0.72f,
)

data class CameraSettings(
    val isFrontCamera: Boolean = true,
    val smoothingStrength: Float = 0.65f,
    val blendOpacity: Float = 0.92f,
    val resolution: VideoResolution = VideoResolution.HD_720P,
    val isMirrored: Boolean = true,
    val maskOverlayId: MaskOverlayId = MaskOverlayId.NONE,
    val voicePreset: VoicePresetId = VoicePresetId.ORIGINAL,
    val dubCustomAudio: Boolean = true,
)

sealed interface FaceSource {
    data class BundledDrawable(@DrawableRes val resId: Int) : FaceSource
    data class UploadedUri(val uri: Uri) : FaceSource
    data class SavedFile(val filePath: String) : FaceSource
}

data class CharacterFace(
    val id: String,
    val nameEn: String,
    val nameBn: String,
    val styleEn: String,
    val styleBn: String,
    val source: FaceSource,
    val bitmap: Bitmap? = null,
    val uvLandmarks: FloatArray? = null,
    val isCustom: Boolean = false,
    val isManualPinned: Boolean = false,
    val manualPins: ManualFacePins? = null,
) {
    val isReady: Boolean get() = bitmap != null && uvLandmarks != null
}

data class PendingPinCalibratorState(
    val existingFaceId: String?,
    val bitmap: Bitmap,
    val initialPins: ManualFacePins,
    val isAutoFallback: Boolean,
)

data class BilingualMessage(
    val en: String,
    val bn: String,
)

data class VideoTrajectoryKeyframe(
    val timeMs: Long,
    val cx: Float,
    val cy: Float,
    val faceWidth: Float,
    val yaw: Float,
    val jawOpen: Float,
    val xy: FloatArray,
)

data class DetectedVideoPerson(
    val id: String,
    val index: Int,
    val labelEn: String,
    val labelBn: String,
    val thumbnail: Bitmap,
    val anchorX: Float,
    val anchorY: Float,
    val faceWidth: Float,
    val assignedFaceId: String? = null,
    val trajectory: List<VideoTrajectoryKeyframe> = emptyList(),
)

data class VideoStudioState(
    val videoUri: Uri? = null,
    val durationMs: Long = 0L,
    val previewPositionMs: Long = 0L,
    val previewBitmap: Bitmap? = null,
    val detectedPeople: List<DetectedVideoPerson> = emptyList(),
    val selectedPersonId: String? = null,
    val maskOverlayId: MaskOverlayId = MaskOverlayId.NONE,
    val isScanning: Boolean = false,
    val scanProgress: Int = 0,
    val isPlayingPreview: Boolean = false,
    val isExporting: Boolean = false,
    val exportProgress: Int = 0,
)

data class FaceSwapUiState(
    val settings: CameraSettings = CameraSettings(),
    val faces: List<CharacterFace> = emptyList(),
    val selectedFaceId: String? = "cyber_aria",
    val isFaceTracking: Boolean = false,
    val isModelReady: Boolean = false,
    val isRecording: Boolean = false,
    val isApplyingVoice: Boolean = false,
    val recordingDurationMs: Long = 0L,
    val isValidatingUpload: Boolean = false,
    val errorMessage: BilingualMessage? = null,
    val lastSavedVideoUri: Uri? = null,
    val showSettings: Boolean = false,
    val showGuide: Boolean = false,
    val showVoiceSheet: Boolean = false,
    val showMaskStrip: Boolean = false,
    val customAudioName: String? = null,
    val customAudioPath: String? = null,
    val pendingPinTarget: PendingPinCalibratorState? = null,
    val videoStudio: VideoStudioState = VideoStudioState(),
)
