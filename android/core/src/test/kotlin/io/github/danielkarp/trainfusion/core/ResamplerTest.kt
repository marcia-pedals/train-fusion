package io.github.danielkarp.trainfusion.core

import io.github.danielkarp.trainfusion.core.inference.Resampler
import io.github.danielkarp.trainfusion.core.inference.Vec3
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

class ResamplerTest {
    /** 10 s of `signal` sampled at `hz`, each sample up to `jitter` of the spacing off. */
    private fun run(hz: Double, jitter: Double = 0.0, skip: ClosedFloatingPointRange<Double>? = null, signal: (Double) -> Double): Resampler {
        val rng = Random(3)
        val r = Resampler()
        for (i in 0 until (10 * hz).toInt()) {
            val t = (i + jitter * (rng.nextDouble() - 0.5)) / hz
            if (skip == null || t !in skip) r.add(t, Vec3(signal(t), 0.0, 1.0))
        }
        return r
    }

    /** How much of a sine at `f` comes through, sampled at `hz`. */
    private fun gain(hz: Double, f: Double, jitter: Double = 0.0): Double {
        val r = run(hz, jitter) { sin(2 * PI * f * it) }
        return sqrt((100 until 900).sumOf { r[it].x * r[it].x } / 800 * 2)
    }

    @Test
    fun atTheModelsRateItIsLinearInterpolation() {
        // samples half way between grid points
        val r = Resampler()
        for (i in 0 until 1000) r.add(0.005 + i * 0.01, Vec3(i.toDouble(), 0.0, 0.0))
        assertEquals("the first value held before it", 0.0, r[0].x, 0.0)
        for (k in 1 until r.count) assertEquals(k - 0.5, r[k].x, 1e-6)
        assertEquals("nothing held back", 1000, r.count)
    }

    @Test
    fun fasterKeepsWhatTheModelReadsAndFoldsNothingOntoIt() {
        for (hz in listOf(200.0, 416.0, 500.0, 1000.0)) {
            for (f in listOf(2.0, 10.0, 25.0, 35.0)) assertEquals("$f Hz at $hz Hz", 1.0, gain(hz, f, jitter = 0.1), 0.05)
            // these would fold to 35, 10, 5 and 20 Hz
            for (f in listOf(65.0, 90.0, 95.0, 80.0)) assertTrue("$f Hz at $hz Hz: ${gain(hz, f)}", gain(hz, f) < 0.03)
        }
    }

    @Test
    fun fasterIsOnTimeAndLevel() {
        val r = run(500.0) { it }  // a ramp: a delay would show as an offset
        for (k in 20 until r.count) assertEquals(k * 0.01, r[k].x, 1e-3)
        for (k in 0 until r.count) assertEquals(1.0, r[k].z, 1e-9)
        assertTrue("all but the filter's reach is out: ${r.count}", r.count >= 990)
    }

    @Test
    fun aGapIsBridged() {
        val r = run(500.0, skip = 4.0..5.0) { it }
        for (k in 20 until r.count) assertTrue("$k: ${r[k].x}", abs(r[k].x - k * 0.01) < 0.01)
        assertTrue(r.count >= 990)
    }
}
