package io.github.marcia_pedals.trainfusion.core.inference

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min

/**
 * The train's compass heading of travel through the ride so far, for the station layer's
 * compass update: model/stations.py's `_heading_meas(causal=True)`, worked out afresh at each
 * stop from the seconds since the first one. A port of ios/TrainRecorder/Inference/Heading.swift.
 *
 * The direction of travel is the one the acceleration's tracker ([AlongLive]) believes, where
 * it counts as known; the OS's attitude turns it into a compass bearing. Seconds are left out
 * where the magnetometer's calibration is poor, and for good once magnetic north has moved too
 * far in the gyro frame within five minutes (north should stay put there however the phone and
 * the train turn).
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

        // ... and until magnetic north has drifted in the gyro frame (features/motion.py, compass_drift)
        val th = DoubleArray(L)
        fun inGyroFrame(t: Int, x: Vec3) = s[t].liveQ.rotate(s[t].attitude!!.conjugate.rotate(x))
        var north = inGyroFrame(0, Vec3(1.0, 0.0, 0.0))
        for (t in 1 until L) {
            val now = inGyroFrame(t, Vec3(1.0, 0.0, 0.0))
            val up = inGyroFrame(t, Vec3(0.0, 0.0, 1.0))
            th[t] = th[t - 1] + atan2((north cross now) dot up, north dot now) * 180 / PI
            north = now
        }
        val window = st.getValue("HEADING_DRIFT_WINDOW_S").toInt()
        val maxDrift = st.getValue("HEADING_MAX_DRIFT")
        for (t in 0 until L) {
            var hi = Double.NEGATIVE_INFINITY
            var lo = Double.POSITIVE_INFINITY
            for (k in max(0, t - window + 1)..t) { hi = max(hi, th[k]); lo = min(lo, th[k]) }
            if (hi - lo > maxDrift) {
                for (k in t until L) out[k] = Double.NaN
                break
            }
        }
        return if (out.any { it.isFinite() }) out else null
    }
}
