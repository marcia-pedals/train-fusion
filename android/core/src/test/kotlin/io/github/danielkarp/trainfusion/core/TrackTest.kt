package io.github.danielkarp.trainfusion.core

import io.github.danielkarp.trainfusion.core.inference.Track
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Which station a marked time is nearest to (made-up stations and speeds). */
class TrackTest {
    /** Stands 10 s at A, runs 100 s at 20 m/s past B to C, and stands there. */
    private val run = List(151) { t -> (t - 10).coerceIn(0, 100) * 20.0 }

    private fun track(confidence: Double, position: List<Double?>? = run) =
        Track(1.0, position, listOf(0.0, 900.0, 2000.0), listOf("A", "B", "C"), confidence)

    @Test
    fun nearestInDistance() {
        val t = track(0.95)
        assertEquals("A", t.nearestStation(5.0))
        assertEquals("A", t.nearestStation(32.4))  // 448 m on
        assertEquals("B", t.nearestStation(32.6))  // 452 m on
        assertEquals("a station it runs through counts", "B", t.nearestStation(55.0))
        assertEquals("C", t.nearestStation(109.0))
        assertEquals("not measured yet: where it was last", "C", t.nearestStation(500.0))
        assertEquals("A?", track(0.8).nearestStation(5.0))
    }

    @Test
    fun beforeTheStationIsKnown() {
        assertNull(track(0.5).nearestStation(5.0))
        assertNull(track(0.95, position = null).nearestStation(5.0))
    }

    /** A saved trajectory has a sample every 2 s, and may not know where it was. */
    @Test
    fun savedTrajectory() {
        val every2 = run.filterIndexed { i, _ -> i % 2 == 0 }
        val t = Track(2.0, every2, listOf(0.0, 900.0, 2000.0), listOf("A", "B", "C"), 0.95)
        assertEquals("A", t.nearestStation(32.4))
        assertEquals("B", t.nearestStation(32.6))
        val unknown = Track(2.0, every2.map { null }, listOf(0.0), listOf("A"), 0.95)
        assertNull(unknown.nearestStation(100.0))
    }
}
