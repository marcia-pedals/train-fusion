package io.github.marcia_pedals.trainfusion.core.recording

import io.github.marcia_pedals.trainfusion.core.inference.InferenceEngine
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.JsonUnquotedLiteral
import kotlinx.serialization.json.JsonArray
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.math.BigDecimal
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.GZIPOutputStream

/**
 * Writes exact float32 Layer 1 sufficient statistics (single-line JSON header + '\n' + packed
 * little-endian float32 records) as a gzip file: a `.psf1.gz`, as the iOS app's
 * SufficientStatsWriter (ios/TrainRecorder/GzipWriter.swift) writes it, and
 * phone-sensor-fusion/app/stats.py reads it.
 *
 * Each record: one flags byte, the emission likelihoods, the factor if there is one, and the
 * AR term (y, sd) if there is one.
 */
object SufficientStatsWriter {
    fun write(stats: InferenceEngine.SufficientStats, modelHash: String?, startedUnix: Double, file: File) {
        file.parentFile?.mkdirs()
        // keys sorted, as the iOS app's JSONSerialization(.sortedKeys) writes them
        val header = sortedMapOf<String, JsonElement>(
            "format" to JsonPrimitive("psf_l1_stats"),
            "version" to JsonPrimitive(1),
            "started_unix_s" to plainNumber(startedUnix),
            "n_seconds" to JsonPrimitive(stats.steps.size),
            "n_stopped" to JsonPrimitive(stats.nStopped),
            "n_v" to JsonPrimitive(stats.nV),
            "n_r" to JsonPrimitive(stats.nR),
            "dvs" to JsonArray(stats.dvs.map(::plainNumber)),
            "real_dv_idx" to JsonArray(stats.realDvIdx.map { JsonPrimitive(it) }),
            "dtype" to JsonPrimitive("float32"),
            "endian" to JsonPrimitive("little"),
        )
        if (modelHash != null) header["model_hash"] = JsonPrimitive(modelHash)

        val tmp = File(file.path + ".tmp")
        tmp.delete()
        try {
            GZIPOutputStream(FileOutputStream(tmp), 1 shl 16).use { out ->
                out.write(JsonObject(header).toString().toByteArray())
                out.write('\n'.code)
                val most = stats.nStopped + stats.nV + stats.dvs.size + 2
                val buf = ByteBuffer.allocate(1 + 4 * most).order(ByteOrder.LITTLE_ENDIAN)
                for (step in stats.steps) {
                    buf.clear()
                    buf.put(step.flags.toByte())
                    for (x in step.emit) buf.putFloat(x)
                    step.factor?.let { for (x in it) buf.putFloat(x) }
                    val y = step.arY
                    val sd = step.arSd
                    if (y != null && sd != null) {
                        buf.putFloat(y)
                        buf.putFloat(sd)
                    }
                    out.write(buf.array(), 0, buf.position())
                }
            }
        } catch (e: IOException) {
            tmp.delete()
            throw e
        }
        file.delete()
        if (!tmp.renameTo(file)) {
            tmp.delete()
            throw IOException("couldn't move ${tmp.name} into place")
        }
    }
}

/**
 * A number as JSON in plain decimal notation (1763230502.12, not 1.76323050212E9, as Kotlin
 * writes a Double), with as many digits as the Double needs; null if it isn't finite.
 */
@OptIn(ExperimentalSerializationApi::class)
fun plainNumber(x: Double): JsonElement =
    if (x.isFinite()) JsonUnquotedLiteral(BigDecimal(x.toString()).toPlainString()) else kotlinx.serialization.json.JsonNull
