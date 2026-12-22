package io.github.marcia_pedals.trainfusion.core.inference

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * The rumble's gain offset, followed causally (model/emissions.py, RumbleLive; a port of
 * ios/TrainRecorder/Inference/Rumble.swift). Phones and microphone modes differ by about 10 dB
 * in level, and seats and pockets by several more, so the rumble is fitted relative to
 * standing and each recording's offset is learnt as it goes: from seconds the filter is sure
 * of, in a door cycle or cruising fast. Before it has locked on, the rumble says nothing.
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
    private val initN: Int, private val maxW: Double, private val maxSd: Double, private val initSd: Double, private val cruiseV: Double,
    private val door: IntArray,  // the door cycle's states: door-open chime, doors open, door-close chime
) {
    /** dB, null until locked on. */
    var delta: Double? = null
        private set
    private var wSum = 0.0
    private val first = ArrayList<Double>()

    constructor(q: Model.Level, model: Model) : this(
        q, DoubleArray(q.mu.size) { q.mu[it] * q.mu[it] }, model.level_outlier, model.level_floor,
        model.rumble_live.getValue("INIT_N").toInt(), model.rumble_live.getValue("MAX_W"), model.rumble_live.getValue("MAX_SD"),
        model.rumble_live.getValue("INIT_SD"), model.rumble_live.getValue("CRUISE_V"),
        intArrayOf(model.open_chime_state, model.open_state, model.close_chime_state),
    )

    fun copy() = RumbleLive(q, mu2, outlier, floor, initN, maxW, maxSd, initSd, cruiseV, door).also {
        it.delta = delta
        it.wSum = wSum
        it.first.addAll(first)
    }

    val phi: Double get() = q.ar_phi ?: 0.0
    val usesAR: Boolean get() = phi > 0

    private val offsetVar: Double get() = initSd * initSd / (1 + wSum / 20)

    /** Per state, the log-likelihood of reading `x` (null before locking on). */
    fun emit(x: Double): DoubleArray? {
        val delta = delta ?: return null
        if (!x.isFinite()) return null
        val sd = sqrt(q.sd * q.sd + offsetVar)
        return DoubleArray(q.mu.size) {
            val z = (x - delta - q.mu[it]) / sd
            q.weight * ln((1 - outlier) * exp(-0.5 * z * z) + outlier * floor)
        }
    }

    /** The AR(1) innovation of the step from reading `prev` to `cur`, and its sd (null before locking on). */
    class Obs(val y: Double, val sd: Double)

    fun arObs(prev: Double, cur: Double): Obs? {
        val delta = delta ?: return null
        if (phi <= 0 || !prev.isFinite() || !cur.isFinite()) return null
        val sd = sqrt(q.ar_sd!! * q.ar_sd + (1 - phi) * (1 - phi) * offsetVar)
        return Obs((cur - delta) - phi * (prev - delta), sd)
    }

    /** The weight of an AR(1) observation on a transition whose expected innovation is `dmu` (mu[to] - phi mu[from]). */
    fun factor(obs: Obs, dmu: Double): Double {
        val z = (obs.y - dmu) / obs.sd
        return ((1 - outlier) * exp(-0.5 * z * z) + outlier * floor).pow(q.ar_weight!!)
    }

    /** Learn from second's reading `x`, given the filter's belief `post` about that second. */
    fun update(x: Double, post: DoubleArray, v: DoubleArray) {
        if (!x.isFinite()) return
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
        val y = x - m
        val delta = delta
        if (delta == null) {
            first.add(y)
            if (first.size >= initN) {
                val s = first.sorted()
                val c = s.size
                this.delta = if (c % 2 == 1) s[c / 2] else (s[c / 2 - 1] + s[c / 2]) / 2
                wSum = initN.toDouble()
                first.clear()
            }
            return
        }
        val s2 = q.sd * q.sd + variance + offsetVar
        val core = (1 - outlier) * exp(-0.5 * (y - delta) * (y - delta) / s2)
        val pIn = core / (core + outlier * floor)
        val w = min(wSum, maxW)
        this.delta = (w * delta + pIn * y) / (w + pIn)
        wSum = min(w + pIn, maxW)
    }

    /** The belief jumped to a door-open chime with probability `pJump`: forget the platform's audio from before boarding. */
    fun forget(pJump: Double) {
        val keep = max(1 - pJump, 0.0)
        if (keep < 0.5) {
            delta = null
            wSum = 0.0
            first.clear()
        } else {
            wSum *= keep
        }
    }
}
