package io.github.danielkarp.trainfusion.recording

import android.os.Looper
import androidx.test.core.app.ApplicationProvider
import androidx.work.Configuration
import androidx.work.WorkManager
import io.github.danielkarp.trainfusion.TrainFusionApp
import io.github.danielkarp.trainfusion.core.inference.Belief
import io.github.danielkarp.trainfusion.core.inference.InferenceEngine
import io.github.danielkarp.trainfusion.core.inference.SampleRide
import io.github.danielkarp.trainfusion.core.recording.Ride
import io.github.danielkarp.trainfusion.platform.Storage
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.GZIPInputStream

/**
 * The end of a ride, as the Recorder does it when a recording is stopped (as the iOS app's
 * simulator harness checks it): a ride (the first minutes of the sample ride) through the
 * engine, then the final snapshot through the Recorder's own steps, `inferred` (meta.json)
 * and `saveStats` (the .psf1.gz sharing uploads); then the ride made from them, and what
 * sharing it sends.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class FinishRideTest {
    private val app = ApplicationProvider.getApplicationContext<TrainFusionApp>()

    private fun finalSnapshot(seconds: Int): LiveInference.FinalSnapshot {
        val model = SharedModel.get(app).getOrThrow()
        val sample = SampleRide(model)
        val engine = InferenceEngine(model, deviceMotion = sample.deviceMotion)
        val beliefs = ArrayList<Belief>()
        for (second in 0 until seconds) {
            sample.feed(second, engine.features)
            beliefs.addAll(engine.process())
        }
        return LiveInference.FinalSnapshot(beliefs.last(), engine.smoothedTrajectory(), engine.sufficientStats())
    }

    @Test
    fun whatTheEndOfARideSaves() {
        val final = finalSnapshot(400)
        val stats = final.stats!!
        val started = 1000.0 to 1_700_000_000.0  // uptime, unix (made up)
        val id = "20000102T030405Z"  // made up
        val dir = File(Storage.recordings(app), id).also { it.mkdirs() }

        // meta.json's inferred: the model's hash and the trajectory, from the recording's start
        val inferred = Recorder.inferred(app, final.belief, final, started, tripOverride = null).jsonObject
        val hash = SharedModel.hash(app)!!
        assertTrue(hash, Regex("[0-9a-f]{64}").matches(hash))
        assertEquals(hash, inferred["model_hash"]!!.jsonPrimitive.content)
        val trajectory = inferred["trajectory"]!!.jsonObject
        assertEquals(1000.0, trajectory["started_uptime_s"]!!.jsonPrimitive.double, 0.0)
        assertEquals(2.0, trajectory["step_s"]!!.jsonPrimitive.double, 0.0)
        val speeds = trajectory["speed_mps"]!!.jsonArray
        assertEquals((stats.steps.size + 1) / 2, speeds.size)  // every 2 s from second 0
        assertTrue("it moved: $speeds", speeds.maxOf { it.jsonPrimitive.double } > 10)

        // the sufficient statistics, where sharing finds them (no clock.csv: timed by the clock)
        Recorder.saveStats(app, final, id, dir, started)
        val file = Storage.posterior(app, id)
        val bytes = GZIPInputStream(file.inputStream()).readBytes()
        val newline = bytes.indexOf('\n'.code.toByte())
        val headerText = String(bytes, 0, newline)
        val header = Json.parseToJsonElement(headerText).jsonObject
        assertEquals(header.keys.sorted(), header.keys.toList())  // sorted, as the iOS app writes it
        assertEquals("psf_l1_stats", header["format"]!!.jsonPrimitive.content)
        assertEquals(1, header["version"]!!.jsonPrimitive.int)
        assertEquals(hash, header["model_hash"]!!.jsonPrimitive.content)
        assertTrue(headerText, "\"started_unix_s\":1700000000," in headerText)  // (not 1.7E9)
        assertEquals(stats.steps.size, header["n_seconds"]!!.jsonPrimitive.int)
        assertEquals(stats.nStopped, header["n_stopped"]!!.jsonPrimitive.int)
        assertEquals(stats.dvs.toList(), header["dvs"]!!.jsonArray.map { it.jsonPrimitive.double })
        assertEquals(stats.realDvIdx.toList(), header["real_dv_idx"]!!.jsonArray.map { it.jsonPrimitive.int })
        // then one record a second: flags, emission, factor, AR term, little-endian float32s
        val body = ByteBuffer.wrap(bytes, newline + 1, bytes.size - newline - 1).order(ByteOrder.LITTLE_ENDIAN)
        for (step in stats.steps) {
            assertEquals(step.flags, body.get().toInt() and 0xff)
            for (x in step.emit) assertEquals(x, body.float, 0f)
            step.factor?.let { f ->
                assertEquals(if (step.flags and 0x04 != 0) stats.dvs.size else stats.realDvIdx.size, f.size)
                for (x in f) assertEquals(x, body.float, 0f)
            }
            if (step.flags and 0x10 != 0) {
                assertEquals(step.arY!!, body.float, 0f)
                assertEquals(step.arSd!!, body.float, 0f)
            }
        }
        assertEquals("nothing after the last record", 0, body.remaining())
        assertTrue("some seconds with each", stats.steps.any { it.flags and 0x02 != 0 } && stats.steps.any { it.flags and 0x10 != 0 })

        // the ride made from meta.json: its times in clock time, and what sharing sends
        File(dir, "meta.json").writeText(buildJsonObject {
            put("id", id); put("complete", true)
            put("started_uptime_s", started.first); put("started_unix_s", started.second)
            put("ended_uptime_s", started.first + 400); put("ended_unix_s", started.second + 400)
            put("inferred", inferred)
        }.toString())
        val ride = Ride.read(dir, id)
        assertEquals(hash, ride.modelHash)
        assertEquals(started.second, ride.trajectory!!.startedUnixS, 1e-6)
        assertEquals(speeds.size, ride.trajectory!!.speedMps.size)
        assertTrue(ride.stops.isNotEmpty() && ride.stops.all { it.firstStationary != null })
        // each stop as it unfolded, in clock time
        val instance = ride.stops[1].instance!!
        assertEquals(ride.stops[1].firstStationary!!, instance.start, 3.0)
        assertTrue(instance.lastClose!! in instance.start..instance.end!!)
        val body2 = ride.apiBody()
        assertEquals(hash, body2["model_hash"]!!.jsonPrimitive.content)
        val sent = body2["trajectory"]!!.jsonObject
        assertEquals(speeds.size, sent["speed_mps"]!!.jsonArray.size)
        val stop = body2["stops"]!!.jsonArray[0].jsonObject
        assertEquals(setOf("station", "first_stationary_unix_s", "last_stationary_unix_s", "doors_opened_unix_s", "doors_closed_unix_s",
            "scheduled_departure_unix_s"), stop.keys)

        // ended with sharing on: its statistics are to be uploaded once it's shared
        app.settings.shareMeasurements = true
        app.store.refresh(excluding = null)
        val ended = app.store.rideEnded(id)!!
        assertEquals(true, ended.sharePending)
        assertEquals(true, ended.posteriorPending)
        shadowOf(Looper.getMainLooper()).idle()
        // deleting the ride deletes them too (and forgets its upload, through WorkManager)
        WorkManager.initialize(app, Configuration.Builder().build())
        app.store.delete(app.store.ride(id)!!)
        assertTrue(!file.exists())
    }

    /** A recording too short for the model to settle a second: nothing saved, nothing to upload. */
    @Test
    fun aRideWithNothingInferred() {
        val final = LiveInference.FinalSnapshot(null, null, null)
        val id = "20000103T030405Z"  // made up
        Recorder.saveStats(app, final, id, null, 1.0 to 2.0)
        assertTrue(!Storage.posterior(app, id).exists())
        assertEquals(kotlinx.serialization.json.JsonNull, Recorder.inferred(app, null, final, 1.0 to 2.0, null))
    }
}

private fun ByteArray.indexOf(b: Byte): Int = indices.first { this[it] == b }
