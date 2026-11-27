package com.example.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import com.example.model.CharacterFace
import com.example.model.FaceSource
import com.example.model.ManualFacePins
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

data class SavedCustomAudio(
    val name: String,
    val filePath: String,
)

class CustomAssetRepository(private val context: Context) {

    private val facesDir: File
        get() = File(context.filesDir, "custom_faces").apply { mkdirs() }

    private val facesIndexFile: File
        get() = File(facesDir, "faces.json")

    private val audioDir: File
        get() = File(context.filesDir, "custom_audio").apply { mkdirs() }

    private val audioMetaFile: File
        get() = File(audioDir, "audio_meta.json")

    fun loadSavedFaces(): List<CharacterFace> {
        if (!facesIndexFile.exists()) return emptyList()
        return runCatching {
            val raw = facesIndexFile.readText()
            val arr = JSONArray(raw)
            val result = ArrayList<CharacterFace>(arr.length())
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val id = obj.optString("id").takeIf { it.isNotBlank() } ?: continue
                val imgFile = File(facesDir, "$id.png")
                if (!imgFile.exists()) continue

                val bmp = BitmapFactory.decodeFile(imgFile.absolutePath) ?: continue
                val lmArr = obj.optJSONArray("uvLandmarks") ?: continue
                val uvs = FloatArray(lmArr.length()) { idx ->
                    lmArr.optDouble(idx, 0.5).toFloat()
                }
                if (uvs.size < 936) {
                    bmp.recycle()
                    continue
                }

                val pinsObj = obj.optJSONObject("manualPins")
                val pins = if (pinsObj != null) {
                    ManualFacePins(
                        leftEyeX = pinsObj.optDouble("leftEyeX", 0.36).toFloat(),
                        leftEyeY = pinsObj.optDouble("leftEyeY", 0.42).toFloat(),
                        rightEyeX = pinsObj.optDouble("rightEyeX", 0.64).toFloat(),
                        rightEyeY = pinsObj.optDouble("rightEyeY", 0.42).toFloat(),
                        noseX = pinsObj.optDouble("noseX", 0.50).toFloat(),
                        noseY = pinsObj.optDouble("noseY", 0.56).toFloat(),
                        mouthX = pinsObj.optDouble("mouthX", 0.50).toFloat(),
                        mouthY = pinsObj.optDouble("mouthY", 0.72).toFloat(),
                    )
                } else {
                    null
                }

                val isManual = obj.optBoolean("isManualPinned", false)
                result.add(
                    CharacterFace(
                        id = id,
                        nameEn = obj.optString("nameEn", "Custom Face"),
                        nameBn = obj.optString("nameBn", "কাস্টম মুখ"),
                        styleEn = if (isManual) "Pinned" else "Saved",
                        styleBn = if (isManual) "পিন করা" else "সংরক্ষিত",
                        source = FaceSource.SavedFile(imgFile.absolutePath),
                        bitmap = bmp,
                        uvLandmarks = uvs,
                        isCustom = true,
                        isManualPinned = isManual,
                        manualPins = pins,
                    ),
                )
            }
            result
        }.getOrDefault(emptyList())
    }

    fun saveCustomFace(
        id: String,
        nameEn: String,
        nameBn: String,
        bitmap: Bitmap,
        uvLandmarks: FloatArray,
        isManualPinned: Boolean,
        manualPins: ManualFacePins?,
    ): CharacterFace {
        val imgFile = File(facesDir, "$id.png")
        FileOutputStream(imgFile).use { out ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 95, out)
        }

        val currentArr = readFacesJsonArray()
        val updatedArr = JSONArray()
        for (i in 0 until currentArr.length()) {
            val item = currentArr.optJSONObject(i) ?: continue
            if (item.optString("id") != id) {
                updatedArr.put(item)
            }
        }

        val entry = JSONObject().apply {
            put("id", id)
            put("nameEn", nameEn)
            put("nameBn", nameBn)
            put("isManualPinned", isManualPinned)
            put("createdAt", System.currentTimeMillis())
            val lmJson = JSONArray()
            for (v in uvLandmarks) {
                lmJson.put(v.toDouble())
            }
            put("uvLandmarks", lmJson)
            if (manualPins != null) {
                put(
                    "manualPins",
                    JSONObject().apply {
                        put("leftEyeX", manualPins.leftEyeX.toDouble())
                        put("leftEyeY", manualPins.leftEyeY.toDouble())
                        put("rightEyeX", manualPins.rightEyeX.toDouble())
                        put("rightEyeY", manualPins.rightEyeY.toDouble())
                        put("noseX", manualPins.noseX.toDouble())
                        put("noseY", manualPins.noseY.toDouble())
                        put("mouthX", manualPins.mouthX.toDouble())
                        put("mouthY", manualPins.mouthY.toDouble())
                    },
                )
            }
        }
        updatedArr.put(entry)
        facesIndexFile.writeText(updatedArr.toString())

        return CharacterFace(
            id = id,
            nameEn = nameEn,
            nameBn = nameBn,
            styleEn = if (isManualPinned) "Pinned" else "Saved",
            styleBn = if (isManualPinned) "পিন করা" else "সংরক্ষিত",
            source = FaceSource.SavedFile(imgFile.absolutePath),
            bitmap = bitmap,
            uvLandmarks = uvLandmarks,
            isCustom = true,
            isManualPinned = isManualPinned,
            manualPins = manualPins,
        )
    }

    fun deleteCustomFace(id: String) {
        runCatching {
            File(facesDir, "$id.png").delete()
            val arr = readFacesJsonArray()
            val next = JSONArray()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                if (obj.optString("id") != id) {
                    next.put(obj)
                }
            }
            facesIndexFile.writeText(next.toString())
        }
    }

    fun loadSavedCustomAudio(): SavedCustomAudio? {
        if (!audioMetaFile.exists()) return null
        return runCatching {
            val obj = JSONObject(audioMetaFile.readText())
            val path = obj.optString("filePath")
            val name = obj.optString("name", "Custom Audio")
            if (path.isNotBlank() && File(path).exists()) {
                SavedCustomAudio(name = name, filePath = path)
            } else {
                null
            }
        }.getOrNull()
    }

    fun saveCustomAudioFromUri(uri: Uri): SavedCustomAudio? {
        return runCatching {
            val displayName = resolveDisplayName(uri) ?: "custom_voice.mp3"
            val ext = displayName.substringAfterLast('.', "m4a").take(8)
            audioDir.listFiles()?.forEach { f ->
                if (f.name.startsWith("custom_track")) f.delete()
            }
            val destFile = File(audioDir, "custom_track.$ext")
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(destFile).use { out ->
                    input.copyTo(out)
                }
            } ?: return null

            if (!destFile.exists() || destFile.length() == 0L) return null

            audioMetaFile.writeText(
                JSONObject().apply {
                    put("name", displayName)
                    put("filePath", destFile.absolutePath)
                }.toString(),
            )
            SavedCustomAudio(name = displayName, filePath = destFile.absolutePath)
        }.getOrNull()
    }

    fun clearCustomAudio() {
        runCatching {
            audioDir.listFiles()?.forEach { it.delete() }
        }
    }

    private fun readFacesJsonArray(): JSONArray {
        if (!facesIndexFile.exists()) return JSONArray()
        return runCatching { JSONArray(facesIndexFile.readText()) }.getOrDefault(JSONArray())
    }

    private fun resolveDisplayName(uri: Uri): String? {
        return runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) cursor.getString(idx) else null
                } else {
                    null
                }
            }
        }.getOrNull()
    }
}
