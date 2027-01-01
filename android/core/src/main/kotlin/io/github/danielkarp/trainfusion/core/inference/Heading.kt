package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.PI
import kotlin.math.atan2

/**
 * The train's compass heading of travel through the ride so far, for the station layer's
 * compass update: model/stations.py's `_heading_meas(causal=True)`, worked out afresh at each
 * stop from the seconds since the first one. A port of ios/TrainRecorder/Inference/Heading.swift.
 *
 * The direction of travel is the one the acceleration's tracker ([AlongLive]) believes, where
 * it counts as known; the OS's attitude turns it into a compass bearing. Seconds are left out
 * where the magnetometer's calibration is poor.
 */
object TravelHeading {
    /** What is needed of one second. */
    class Second(
        val liveQ: Quat,  // the phone's attitude in the gyro frame
        val attitude: Quat?,  // the OS's: phone axes -> world (x magnetic north, y west, z up)
        val magAccuracy: Int?,
        /**
         * The direction of travel the tracker believed after the step out of this second, in
         * the gyro frame; null where not known (known once the next second is settled).
         */
        var uFrame: Vec3? = null,
    )

    /** Compass heading (degrees true in [0, 360)) for one second, or null when unavailable. */
    fun compass(u: Vec3, liveQ: Quat, attitude: Quat?, magAccuracy: Int?, model: Model): Double? {
        if (attitude == null || (magAccuracy ?: 0) < model.pf.MIN_MAG_ACCURACY.toInt() || !u.x.isFinite()) return null
        val world = attitude.rotate(liveQ.conjugate.rotate(u))
        val deg = (atan2(-world.y, world.x) * 180 / PI + model.track.declination) % 360.0
        return if (deg < 0) deg + 360 else deg
    }

    /** Degrees true per second of `s` (NaN: not known), or null if there is nothing usable. */
    fun measure(s: List<Second>, model: Model): DoubleArray? {
        val L = s.size
        val st = model.stations
        if (L == 0 || s.any { it.attitude == null }) return null

        // onto the compass (features/motion.py, compass_frame), where the magnetometer is calibrated
        val out = DoubleArray(L) { Double.NaN }
        val minAccuracy = st.getValue("MIN_MAG_ACCURACY").toInt()
        for (t in 0 until L) {
            val u = s[t].uFrame ?: continue
            if ((s[t].magAccuracy ?: 0) < minAccuracy) continue
            val world = s[t].attitude!!.rotate(s[t].liveQ.conjugate.rotate(u))
            val deg = (atan2(-world.y, world.x) * 180 / PI + model.track.declination) % 360.0
            out[t] = if (deg < 0) deg + 360 else deg
        }
        return if (out.any { it.isFinite() }) out else null
    }
}
