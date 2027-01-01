package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * The rumble's gain offset, followed causally (model/emissions.py, RumbleLive; a port of
 * ios/TrainRecorder/Inference/Rumble.swift). Phones and microphone modes differ by about 10 dB
 * in level, and seats and pockets by several more, so the rumble is fitted relative to
 * standing and each recording's offset is learnt as it goes: from seconds the filter is sure
 * of, in a door cycle or cruising fast, with the phone not being handled. Before it has
 * locked on, the rumble says nothing.
 *
 * The offset is the median of what the latest such seconds showed, so a loud start or a
 * change of level midway can't trap it.
 *
 * With an AR(1) residual (`ar_phi` > 0) the rumble weighs the transitions instead of each
 * second: [factor] gives that weight per edge of the transition matrix.
 *
 * [copy] copies it, as Swift's value semantics do.
 */
class RumbleLive private constructor(
    private val q: Model.Level,
    private val mu2: DoubleArray,
    private val outlier: Double, private val floor: Double,
    private val initN: Int, private val maxW: Int, private val maxSd: Double, private val cruiseV: Double,
    private val door: IntArray,  // the door cycle's states: door-open chime, doors open, door-close chime
) {
    /** dB, null until locked on. */
    var delta: Double? = null
        private set
    private val recent = ArrayDeque<Double>()  // dB, the offset each of the latest seconds learnt from showed, oldest first

    constructor(q: Model.Level, model: Model) : this(
        q, DoubleArray(q.mu.size) { q.mu[it] * q.mu[it] }, model.level_outlier, model.level_floor,
        model.rumble_live.getValue("INIT_N").toInt(), model.rumble_live.getValue("MAX_W").toInt(), model.rumble_live.getValue("MAX_SD"),
        model.rumble_live.getValue("CRUISE_V"),
        intArrayOf(model.open_chime_state, model.open_state, model.close_chime_state),
    )

    fun copy() = RumbleLive(q, mu2, outlier, floor, initN, maxW, maxSd, cruiseV, door).also {
        it.delta = delta
        it.recent.addAll(recent)
    }

    val phi: Double get() = q.ar_phi ?: 0.0
    val usesAR: Boolean get() = phi > 0

    val offsetVar: Double get() = q.sd * q.sd / max(recent.size, 1)

    /** Per state, the log-likelihood of reading `x` at a given `offset` and `offsetVar`. */
    fun emit(x: Double, offset: Double, offsetVar: Double): DoubleArray? {
        if (!x.isFinite()) return null
        val sd = sqrt(q.sd * q.sd + offsetVar)
        return DoubleArray(q.mu.size) {
            val z = (x - offset - q.mu[it]) / sd
            q.weight * ln((1 - outlier) * exp(-0.5 * z * z) + outlier * floor)
        }
    }

    /** Per state, the log-likelihood of reading `x` (null before locking on). */
    fun emit(x: Double): DoubleArray? {
        val delta = delta ?: return null
        return emit(x, delta, offsetVar)
    }

    /** The AR(1) innovation of the step from reading `prev` to `cur`, and its sd (null before locking on). */
    class Obs(val y: Double, val sd: Double)

    fun arObs(prev: Double, cur: Double, offset: Double, offsetVar: Double): Obs? {
        if (phi <= 0 || !prev.isFinite() || !cur.isFinite()) return null
        val sd = sqrt(q.ar_sd!! * q.ar_sd + (1 - phi) * (1 - phi) * offsetVar)
        return Obs((cur - offset) - phi * (prev - offset), sd)
    }

    fun arObs(prev: Double, cur: Double): Obs? {
        val delta = delta ?: return null
        return arObs(prev, cur, delta, offsetVar)
    }

    /** The weight of an AR(1) observation on a transition whose expected innovation is `dmu` (mu[to] - phi mu[from]). */
    fun factor(obs: Obs, dmu: Double): Double {
        val z = (obs.y - dmu) / obs.sd
        return ((1 - outlier) * exp(-0.5 * z * z) + outlier * floor).pow(q.ar_weight!!)
    }

    /**
     * Learn from second's reading `x`, given the filter's belief `post` about that second
     * (nothing from a handled phone: fingers on it are heard in the rumble's band).
     */
    fun update(x: Double, post: DoubleArray, v: DoubleArray, handled: Boolean) {
        if (handled || !x.isFinite()) return
        var inDoor = 0.0
        var speed = 0.0
        var m = 0.0
        var m2 = 0.0
        for (s in door) inDoor += post[s]
        for (k in post.indices) {
            speed += post[k] * v[k]
            m += post[k] * q.mu[k]
            m2 += post[k] * mu2[k]
        }
        if (inDoor <= 0.8 && speed < cruiseV) return
        val variance = max(m2 - m * m, 0.0)
        if (variance > maxSd * maxSd) return
        recent.addLast(x - m)
        if (recent.size > maxW) recent.removeFirst()
        if (recent.size >= initN) {
            val sorted = recent.sorted()
            val k = sorted.size / 2
            delta = if (sorted.size % 2 == 1) sorted[k] else (sorted[k - 1] + sorted[k]) / 2
        }
    }

    /** The belief jumped to a door-open chime: forget the platform's audio from before boarding. */
    fun forget() {
        delta = null
        recent.clear()
    }
}
