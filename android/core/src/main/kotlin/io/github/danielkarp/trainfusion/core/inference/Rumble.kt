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
 * The offset's belief is a grid about the first reading, under the same Gaussian and
 * outliers as the rumble itself, slowly forgetting: a loud start or a change of level
 * midway can't trap it.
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
    private val offsets: DoubleArray,  // dB, the grid about the first reading
    private val door: IntArray,  // the door cycle's states: door-open chime, doors open, door-close chime
) {
    /** dB, null until locked on. */
    var delta: Double? = null
        private set
    private var wSum = 0.0  // seconds learnt from, the forgotten ones discounted
    private var count = 0  // seconds learnt from
    private var gridVar = 0.0  // the grid belief's variance
    private var y0 = 0.0  // what the grid is about
    private var logP: DoubleArray? = null  // over the grid, its maximum 0; null before the first reading

    constructor(q: Model.Level, model: Model) : this(
        q, DoubleArray(q.mu.size) { q.mu[it] * q.mu[it] }, model.level_outlier, model.level_floor,
        model.rumble_live.getValue("INIT_N").toInt(), model.rumble_live.getValue("MAX_W"), model.rumble_live.getValue("MAX_SD"),
        model.rumble_live.getValue("INIT_SD"), model.rumble_live.getValue("CRUISE_V"),
        grid(model.rumble_live.getValue("GRID_HALF"), model.rumble_live.getValue("GRID_STEP")),
        intArrayOf(model.open_chime_state, model.open_state, model.close_chime_state),
    )

    fun copy() = RumbleLive(q, mu2, outlier, floor, initN, maxW, maxSd, initSd, cruiseV, offsets, door).also {
        it.delta = delta
        it.wSum = wSum
        it.count = count
        it.gridVar = gridVar
        it.y0 = y0
        it.logP = logP?.copyOf()
    }

    val phi: Double get() = q.ar_phi ?: 0.0
    val usesAR: Boolean get() = phi > 0

    private val offsetVar: Double get() = max(gridVar, initSd * initSd / (1 + wSum / 20))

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
        val y = x - m
        val logP = logP ?: DoubleArray(offsets.size).also {
            y0 = y
            logP = it
        }
        val s2 = q.sd * q.sd + variance
        val decay = 1 - 1 / maxW
        for (k in logP.indices) {
            val d = y - (y0 + offsets[k])
            logP[k] = decay * logP[k] + ln((1 - outlier) * exp(-0.5 * d * d / s2) + outlier * floor)
        }
        val top = logP.max()
        for (k in logP.indices) logP[k] -= top
        wSum = decay * wSum + 1
        count += 1
        if (count >= initN) summarise(logP)
    }

    /** The offset and its variance from the grid. */
    private fun summarise(logP: DoubleArray) {
        val p = DoubleArray(logP.size) { exp(logP[it]) }
        val total = p.sum()
        var mean = 0.0
        var variance = 0.0
        for (k in p.indices) mean += p[k] / total * (y0 + offsets[k])
        for (k in p.indices) variance += p[k] / total * (y0 + offsets[k] - mean) * (y0 + offsets[k] - mean)
        delta = mean
        gridVar = variance
    }

    /** The belief jumped to a door-open chime: forget the platform's audio from before boarding. */
    fun forget() {
        delta = null
        wSum = 0.0
        count = 0
        gridVar = 0.0
        logP = null
    }

    private companion object {
        fun grid(half: Double, step: Double) = DoubleArray(roundHalfAway(2 * half / step).toInt() + 1) { -half + it * step }
    }
}
