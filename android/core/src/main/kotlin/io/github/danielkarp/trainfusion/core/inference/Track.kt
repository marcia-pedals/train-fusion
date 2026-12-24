package io.github.danielkarp.trainfusion.core.inference

import io.github.danielkarp.trainfusion.core.recording.stationShortName
import kotlin.math.abs

/**
 * Where on the line the train has been since the recording started:
 * live from the belief so far, in a playback from the ride's saved trajectory
 * (ios/TrainRecorder/Inference/Track.swift).
 */
class Track(
    val stepS: Double,
    val positionM: List<Double?>?,  // m along the line at k * stepS, from the start of the recording; null until a stop has been at a station
    val stationM: List<Double>,  // where each of `stations` is, on the same scale
    val stations: List<String>,
    val confidence: Double,  // in the station
) {
    /**
     * The station nearest to where the train was at `t` (s into the recording), once the
     * station is fairly sure, marked "?" until it is confident (as the stops table does);
     * before that null.
     */
    fun nearestStation(t: Double): String? {
        if (confidence <= 0.6) return null
        val here = at(t / stepS, positionM ?: return null) ?: return null
        val k = stationM.indices.minByOrNull { abs(stationM[it] - here) } ?: return null
        return stationShortName(stations[k]) + if (confidence > 0.9) "" else "?"
    }

    /** `x` at the (fractional) index `i`, held beyond its ends. */
    private fun at(i: Double, x: List<Double?>): Double? {
        if (x.isEmpty()) return null
        val f = i.coerceIn(0.0, (x.size - 1).toDouble())
        val k = f.toInt()
        val a = x[k] ?: return null
        val b = x.getOrNull(k + 1) ?: return a
        return a + (b - a) * (f - k)
    }
}
