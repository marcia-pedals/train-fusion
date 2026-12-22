package io.github.marcia_pedals.trainfusion.core.backend

import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.io.File
import java.io.IOException

/**
 * Uploads a shared ride's Layer 1 sufficient statistics (its `.psf1.gz`; docs/api.md,
 * `POST /v1/measurements/{id}/posterior`): asks for a signed URL, PUTs the file to it, and
 * says it's done. As the iOS app's RideStore.uploadPosterior. Blocking.
 */
object Posteriors {
    sealed interface Result {
        /** Arrived: where the server keeps it (gs://…). */
        data class Uploaded(val blob: String) : Result
        /** Not to be tried again: too large, or the measurements are waiting to be deleted. */
        data object GaveUp : Result
        /** Didn't work this time (offline, over the day's limit, …): try again later. */
        data class Failed(val message: String) : Result
    }

    /** `file`: the ride's statistics, not empty. The ride's measurements must be shared first. */
    fun upload(api: Api, id: String, file: File, timeoutMs: Int = 120_000): Result {
        try {
            val start = api.call(
                "POST", "v1/measurements/$id/posterior",
                JsonObject(mapOf("size" to JsonPrimitive(file.length()), "content_type" to JsonPrimitive("application/gzip"))),
                Api.Auth.IF_SIGNED_IN, device = true,
            )
            val blob = start.string("blob")
            val url = start.string("url")
            val headers = (start["headers"] as? JsonObject)?.mapValues { (it.value as? JsonPrimitive)?.content ?: "" }
            if (blob == null || url == null || headers == null) return Result.Failed("The server's answer was incomplete.")
            val status = try {
                Http.putFile(url, headers, file, timeoutMs = timeoutMs)
            } catch (e: IOException) {
                return Result.Failed("Couldn't upload: ${e.message ?: e.javaClass.simpleName}")
            }
            // 412: an earlier try's PUT arrived (the URL is create-only)
            if (status !in 200..299 && status != 412) return Result.Failed("The upload was refused ($status).")
            val done = api.call(
                "POST", "v1/measurements/$id/posterior/complete",
                JsonObject(mapOf("blob" to JsonPrimitive(blob))), Api.Auth.IF_SIGNED_IN, device = true,
            )
            return Result.Uploaded(done.string("posterior_blob") ?: blob)
        } catch (e: ApiError) {
            return if (e.code == "too_large" || e.code == "deletion_pending") Result.GaveUp else Result.Failed(e.message)
        }
    }
}
