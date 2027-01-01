package io.github.danielkarp.trainfusion.core

import io.github.danielkarp.trainfusion.core.inference.Belief
import io.github.danielkarp.trainfusion.core.inference.InferenceEngine
import io.github.danielkarp.trainfusion.core.inference.Model
import io.github.danielkarp.trainfusion.core.inference.Replay
import io.github.danielkarp.trainfusion.core.inference.ReplayControl
import io.github.danielkarp.trainfusion.core.inference.SampleRide
import io.github.danielkarp.trainfusion.core.inference.StopInstance
import io.github.danielkarp.trainfusion.core.recording.Ride
import io.github.danielkarp.trainfusion.core.recording.stationShortName
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/**
 * The sample ride (docs/recorder.md, "The sample ride"), generated and played through the
 * real features and engine, as the app plays it back.
 */
class SampleRideTest {
    private val model = Model.load(File(System.getProperty("repo.root"), "ios/TrainRecorder/model.json"))

    /** Every second through the engine (the first `seconds`), as replay does it. */
    private fun play(sample: SampleRide, seconds: Int = sample.duration.toInt()): List<Belief> {
        val engine = InferenceEngine(model, deviceMotion = sample.deviceMotion)
        val out = ArrayList<Belief>()
        for (second in 0 until seconds) {
            sample.feed(second, engine.features)
            out.addAll(engine.process())
        }
        return out
    }

    @Test
    fun theModelHearsItsStopsAndNamesItsStations() {
        val sample = SampleRide(model)
        assertEquals(15, sample.stops.size)
        assertEquals("San Francisco 4th & King Street", sample.stops.first().station)
        assertEquals("Palo Alto", sample.stops.last().station)
        assertTrue("about a ride's length: ${sample.duration}", sample.duration in 1200.0..3600.0)

        val beliefs = play(sample)
        val last = beliefs.last()
        assertEquals("every stop found", sample.stops.size, last.stops)
        // its door chimes heard within a few seconds of when they sounded
        for ((stop, heard) in sample.stops.zip(last.stopLog)) {
            val opened = heard.opened
            assertTrue("${stop.station}: chime ${stop.opened}, heard $opened", opened != null && opened - stop.opened in -2.0..6.0)
        }
        // each found at 10 Hz too, its wheels and doors to a few tenths of a second; the sample
        // ends with the doors open at the last
        for ((stop, heard) in sample.stops.zip(last.stopLog).drop(1)) {
            val i = heard.instance ?: throw AssertionError("${stop.station}: no instance")
            assertEquals(stop.station, stop.opened - 2, i.start, 0.4)
            assertEquals(stop.station, stop.opened, i.events.first { it.kind == StopInstance.Kind.OPEN_START }.t, 0.4)
            if (heard === last.stopLog.last()) {
                assertEquals(null, i.end)
            } else {
                assertEquals(stop.station, stop.closed, i.lastClose!!, 0.4)
                assertEquals(stop.station, stop.closed + 13, i.end!!, 0.4)
                // shown, by its name, from about when the train stops to 10 s after it starts
                val shown = beliefs.filter { it.standing?.instance?.id == i.id }
                assertEquals(stop.station, i.start, shown.first().second + 1.0, 3.0)
                assertEquals(stop.station, i.end!! + 9.5, shown.last().second + 1.0, 0.6)
                assertTrue(stop.station, shown.all { it.standing!!.station == stop.station && it.standing!!.confidence > 0.9 })
            }
        }
        // and, at the end, every station named, going south
        assertEquals(sample.stops.map { it.station }, last.stopLog.map { it.station })
        assertTrue(last.stations.first().southbound)
        assertTrue("sure of it: ${last.stations.first().p}", last.stations.first().p > 0.9)
        // and a time marked as the wheels stopped or started at each is put at that station
        val track = last.track!!
        for (stop in last.stopLog) {
            assertEquals(stationShortName(stop.station!!), track.nearestStation(stop.stood.toDouble()))
            stop.left?.let { assertEquals(stationShortName(stop.station!!), track.nearestStation(it.toDouble())) }
        }
    }

    @Test
    fun sameSeedSameRide() {
        val sample = SampleRide(model)
        val first = play(sample, 300).map { it.speedMean }
        sample.rewind()
        assertEquals(first, play(sample, 300).map { it.speedMean })
    }

    @Test
    fun replayKnowsTheSampleByItsMetaJson() {
        val sample = SampleRide(model)
        val dir = Files.createTempDirectory("sample").toFile().resolve("20000102T030405Z").also { it.mkdirs() }
        File(dir, "meta.json").writeText(sample.meta(1_000_000.0).toString())
        assertTrue(Replay.isSample(dir))
        val ride = Ride.read(dir, dir.name)
        assertTrue(ride.isSample)
        assertEquals("Sample: San Francisco → Palo Alto", ride.place)
        assertEquals(1_000_000.0 + sample.stops[1].opened, ride.stops[1].doorsOpened!!, 1e-9)
        val instance = ride.stops[1].instance!!
        assertEquals(StopInstance.Kind.entries.toList(), instance.events.map { it.kind })
        assertEquals(1_000_000.0 + sample.stops[1].closed, instance.lastClose!!, 1e-9)
        // (and the phone's own list of rides keeps it)
        assertEquals(listOf(ride), Ride.decodeList(Ride.encodeList(listOf(ride))))
        // and plays it, to the end, without a single file but meta.json
        class Done : Exception()
        var seconds = 0
        runBlocking {
            try {
                Replay.run(Replay.source(dir, model) { error("no audio file to open") }, model, ReplayControl().apply { speed = null }) { u ->
                    seconds = u.second
                    if (u.atEnd) throw Done()
                }
            } catch (_: Done) {
            }
        }
        assertEquals(sample.duration.toInt(), seconds)
        dir.parentFile.deleteRecursively()
    }
}
