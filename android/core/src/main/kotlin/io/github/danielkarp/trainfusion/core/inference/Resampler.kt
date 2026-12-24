package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * A motion sensor's samples, at whatever rate and however unevenly they come, on the model's
 * 100 Hz grid (sample k at time k / 100).
 *
 * At about 100 Hz, which the model was fitted on, a grid point is interpolated linearly between
 * the samples either side, as the pipeline does (np.interp). A phone that samples faster
 * ([FAST_HZ] and up) would have everything above 50 Hz folded onto the frequencies the model
 * reads that way, so there a grid point is a low-pass filter's output instead: a windowed sinc
 * over the samples within [HALF] of it. That makes a grid point wait [HALF] for the samples after
 * it, which holds nothing up: a second's audio features wait longer.
 */
internal class Resampler {
    companion object {
        const val HALF = 0.08  // s, the filter's reach to either side
        const val CUTOFF = 45.0  // Hz, where it is down to half: nearly nothing left above 60
        const val FAST_HZ = 150.0
        private const val RECENT = 16  // samples the rate is judged from
        private const val GAP = 0.02  // s: with samples further apart than this in reach, not filtered
    }

    private class Sample(val t: Double, val v: Vec3)

    private val samples = ArrayDeque<Sample>()  // what grid points to come may need
    val out = ArrayList<Vec3>()
    var base = 0  // the grid index of out[0]
        private set
    val count: Int get() = base + out.size

    fun add(t: Double, v: Vec3) {
        samples.addLast(Sample(t, v))
        val fast = fast()
        while (true) {
            val g = count.toDouble() * 0.01
            if (g > t || (fast && g + HALF > t)) break
            out.add((if (fast) filtered(g) else null) ?: interpolated(g))
        }
        // kept: the samples in reach of the next grid point, the one before it, and those the rate is judged from
        val from = count.toDouble() * 0.01 - HALF
        while (samples.size > RECENT && samples[1].t < from) samples.removeFirst()
    }

    operator fun get(i: Int): Vec3 = out[maxOf(i, base) - base]

    fun trim(before: Int) {
        if (before <= base) return
        val k = minOf(before - base, out.size)
        out.subList(0, k).clear()
        base = before
    }

    private fun fast(): Boolean {
        if (samples.size < RECENT) return false
        val span = samples.last().t - samples[samples.size - RECENT].t
        return span > 0 && (RECENT - 1) / span >= FAST_HZ
    }

    /** np.interp: linear between samples, the first value held before it. */
    private fun interpolated(g: Double): Vec3 {
        var i = samples.size - 1  // the first sample at or after g (the last one is)
        while (i > 0 && samples[i - 1].t >= g) i -= 1
        val b = samples[i]
        val a = samples.getOrNull(i - 1) ?: return b.v
        return if (b.t == a.t) b.v else a.v + (b.v - a.v) * ((g - a.t) / (b.t - a.t))
    }

    /** The low-pass at g; null where the samples don't cover its reach (the start, a gap). */
    private fun filtered(g: Double): Vec3? {
        val lo = g - HALF
        val hi = g + HALF
        var sum = Vec3()
        var weights = 0.0
        var reached = lo  // up to where there are samples
        for (i in samples.indices) {
            val s = samples[i]
            if (s.t < lo) continue
            if (s.t - reached > GAP) return null
            reached = s.t
            if (s.t > hi) break
            // each sample stands for the time around it (they needn't be evenly spaced)
            val before = samples.getOrNull(i - 1)?.t ?: s.t
            val after = samples.getOrNull(i + 1)?.t ?: s.t
            val w = kernel(s.t - g) * (after - before)
            sum += s.v * w
            weights += w
        }
        return if (hi - reached > GAP || weights <= 0) null else sum / weights
    }

    /** A sinc with its cutoff at [CUTOFF], under a Hann window. */
    private fun kernel(x: Double): Double {
        val a = 2 * PI * CUTOFF * x
        return (if (abs(a) < 1e-9) 1.0 else sin(a) / a) * (0.5 + 0.5 * cos(PI * x / HALF))
    }
}
