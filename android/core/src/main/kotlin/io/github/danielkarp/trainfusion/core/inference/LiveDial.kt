package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.sin

/**
 * The acceleration dial between beliefs. A belief comes once a second; this follows the
 * phone's turning and the accelerometer sample by sample, and reads each sample on the
 * latest belief's frame ([AccelDial]), so that the dial can be drawn many times a second:
 *  - the phone's attitude: the rotation rate integrated from wherever, tied to the gyro
 *    frame at each belief (whose attitude is in that frame);
 *  - the reading: each accelerometer sample turned into the gyro frame and taken on the
 *    belief's basis, smoothed a little (the train shakes).
 * What it shows is therefore not what the model used, which is the belief's own reading.
 *
 * Samples come from the sensors' threads as they are measured (a recording in progress),
 * or a second at a time from a replay, which then says when each is to be shown ([play]).
 * Everything is under a lock; each sample is a few multiplications.
 * A port of ios/TrainRecorder/Inference/LiveDial.swift.
 */
class LiveDial {
    class Shown(
        val dial: AccelDial,
        val attitude: Quat,  // the phone's in the gyro frame
        val reading: Vec2,  // m/s^2 on the dial's basis
    )

    private class Sample(val t: Double, val v: Vec3)
    private class Attitude(val t: Double, val q: Quat)
    private class Playing(val from: Double, val at: Double, val speed: Double?, val until: Double)

    private companion object {
        const val SMOOTH = 0.3  // s: the reading's time constant
        const val ACCEL_STEP = 0.008  // s
        const val KEPT = 6.0  // s of attitudes kept, to tie to a belief that comes late
    }

    private val lock = Any()
    private val rates = ArrayDeque<Sample>()  // not yet taken in, in order
    private val accels = ArrayDeque<Sample>()
    private var q = Quat.IDENTITY  // the phone's attitude, in a frame of this object's own
    private var lastRate: Double? = null
    private val history = ArrayList<Attitude>()
    private var tie: Quat? = null  // from that frame to the gyro frame
    private var waiting: AccelDial? = null  // a belief later than the samples taken in
    private var dial: AccelDial? = null
    private var reading: Vec2? = null
    private var lastAccel: Double? = null
    // accelerometer samples since the last one queued, to be queued as their mean
    private var pending = Vec3()
    private var pendingN = 0
    private var queuedAt = Double.NEGATIVE_INFINITY
    // a replay: recording time `from` is shown at `at` (any clock, s), going at `speed`
    // (null: at once) up to `until`
    private var playing: Playing? = null

    fun reset() = synchronized(lock) {
        rates.clear(); accels.clear(); history.clear()
        q = Quat.IDENTITY
        lastRate = null; tie = null; waiting = null; dial = null; reading = null; lastAccel = null; playing = null
        pending = Vec3(); pendingN = 0; queuedAt = Double.NEGATIVE_INFINITY
    }

    /** The rotation rate (rad/s, the gyro's bias out) at t, seconds into the recording. */
    fun addRate(t: Double, w: Vec3) = synchronized(lock) { rates.addLast(Sample(t, w)) }

    /**
     * The accelerometer's reading (g, iOS's sign) at t. A phone may give 500 a second: they are
     * queued as means over [ACCEL_STEP] or so (at 100 Hz, each as it is).
     */
    fun addAccel(t: Double, a: Vec3) = synchronized(lock) {
        pending += a
        pendingN += 1
        if (t - queuedAt >= ACCEL_STEP) {
            accels.addLast(Sample(t, pending / pendingN.toDouble()))
            pending = Vec3(); pendingN = 0; queuedAt = t
        }
    }

    /** The latest belief's dial (null: the tracker isn't running). */
    fun believe(d: AccelDial?) = synchronized(lock) {
        if (d == null) {
            dial = null; waiting = null; tie = null
            return@synchronized
        }
        val last = lastRate
        if (last != null && d.time <= last) adopt(d) else waiting = d
    }

    /**
     * A replay: the samples added from recording time `from` up to `until` are to be shown
     * from clock time `at` on, at `speed` recording seconds a second (null: at once).
     */
    fun play(from: Double, until: Double, at: Double, speed: Double?) = synchronized(lock) {
        playing = Playing(from, at, speed, until)
    }

    /**
     * What to draw at clock time `now` (the clock [play] was given), or null while there is
     * no belief tied to the samples (then the belief's own reading is all there is).
     */
    fun shown(now: Double): Shown? = synchronized(lock) {
        var upTo = Double.POSITIVE_INFINITY  // a recording in progress: everything measured
        playing?.let { p -> upTo = p.speed?.let { min(p.from + (now - p.at) * it, p.until) } ?: p.until }
        take(upTo)
        val dial = dial ?: return@synchronized null
        val tie = tie ?: return@synchronized null
        val reading = reading ?: return@synchronized null
        Shown(dial, tie * q, reading)
    }

    // under the lock

    private fun adopt(d: AccelDial) {
        // the attitude this object had when the belief's was measured
        if (history.isEmpty()) return
        val then = history[argminFirst(history.size) { abs(history[it].t - d.time) }]
        tie = d.attitude * then.q.conjugate
        dial = d
        waiting = null
    }

    /** Take in the samples up to recording time `upTo`, in the order they were measured. */
    private fun take(upTo: Double) {
        while (true) {
            val r = rates.firstOrNull()?.takeIf { it.t <= upTo }
            val a = accels.firstOrNull()?.takeIf { it.t <= upTo }
            if (r != null && (a == null || r.t <= a.t)) {
                val last = lastRate
                if (last != null && r.t > last && r.t - last < 0.5) {
                    val ang = r.v * (r.t - last)
                    val th = ang.length
                    val half = if (th > 1e-12) sin(th / 2) / th else 0.5
                    val turnedQ = q * Quat(half * ang.x, half * ang.y, half * ang.z, cos(th / 2))
                    q = turnedQ / turnedQ.length
                }
                lastRate = r.t
                history.add(Attitude(r.t, q))
                if (history.size > 2 && history[0].t < r.t - KEPT) history.subList(0, history.size / 2).clear()
                waiting?.let { w -> if (w.time <= r.t) adopt(w) }
                rates.removeFirst()
            } else if (a != null) {
                val dial = dial
                val tie = tie
                if (dial != null && tie != null) {
                    val f = (tie * q).rotate(a.v)
                    val y = dial.g * Vec2(f dot dial.e1, f dot dial.e2)
                    val before = reading
                    val lastA = lastAccel
                    reading = if (before != null && lastA != null && a.t > lastA && a.t - lastA < 1) {
                        before + (y - before) * (1 - exp(-(a.t - lastA) / SMOOTH))
                    } else {
                        y
                    }
                    lastAccel = a.t
                }
                accels.removeFirst()
            } else {
                break
            }
        }
    }
}
