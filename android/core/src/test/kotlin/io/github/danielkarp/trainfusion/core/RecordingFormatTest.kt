package io.github.danielkarp.trainfusion.core

import io.github.danielkarp.trainfusion.core.recording.GzipCsv
import io.github.danielkarp.trainfusion.core.recording.GzipWriter
import io.github.danielkarp.trainfusion.core.recording.Ntp
import io.github.danielkarp.trainfusion.core.recording.RecordingID
import io.github.danielkarp.trainfusion.core.recording.Ride
import io.github.danielkarp.trainfusion.core.recording.RideInfo
import io.github.danielkarp.trainfusion.core.recording.formatBytes
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.double
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.Date

class RecordingFormatTest {
    private fun tmp() = Files.createTempDirectory("rec").toFile()

    @Test
    fun gzipCsvKeepsWhatAFileCutShortHas() {
        val dir = tmp()
        val f = File(dir, "accel.csv.gz")
        val w = GzipWriter(f, "uptime_s,x_g,y_g,z_g\n", now = { 0.0 })
        for (i in 0 until 1000) w.write("$i.5,1,2,3\n")
        w.close()
        assertEquals(4000, GzipCsv.read(f, intArrayOf(0, 1, 2, 3)).size)
        assertArrayEquals(doubleArrayOf(0.5, 3.0, 1.5, 3.0), GzipCsv.read(f, intArrayOf(0, 3)).copyOf(4), 0.0)
        // killed mid-write: the end is missing, and so is half of the last line
        val bytes = f.readBytes()
        File(dir, "cut.csv.gz").writeBytes(bytes.copyOf(bytes.size - 9))
        val cut = GzipCsv.read(File(dir, "cut.csv.gz"), intArrayOf(0, 1, 2, 3))
        assertEquals(0, cut.size % 4)
        assertTrue("most rows survive: ${cut.size / 4}", cut.size / 4 >= 950)
        // a missing file is an empty one (older recordings lack some sensors)
        assertEquals(0, GzipCsv.read(File(dir, "nope.csv.gz"), intArrayOf(0)).size)
        dir.deleteRecursively()
    }

    @Test
    fun gzipWriterFlushesSoAKilledAppLeavesData() {
        val dir = tmp()
        val f = File(dir, "gyro.csv.gz")
        var t = 0.0
        val w = GzipWriter(f, "uptime_s,x\n", now = { t })
        for (i in 0 until 100) w.write("$i,0\n")
        t = 6.0  // more than 5 s later: flushed
        w.write("100,0\n")
        // not closed: the app was killed
        assertEquals(101 * 2, GzipCsv.read(f, intArrayOf(0, 1)).size)
        w.close()
        dir.deleteRecursively()
    }

    @Test
    fun recordingIds() {
        // (made up)
        assertEquals("20000102T030405Z", RecordingID.make(Date(946782245_000L)))
        assertEquals(946782245_000L, RecordingID.date("20000102T030405Z")!!.time)
        // (an id from the bucket carries a suffix: its date is what it starts with)
        assertEquals(946782245_000L, RecordingID.date("20000102T030405Z-3f9a0c1d")!!.time)
        assertNull(RecordingID.date("2000-01-02"))
    }

    @Test
    fun byteCounts() {
        assertEquals("12 bytes", formatBytes(12))
        assertEquals("980 KB", formatBytes(980_000))
        assertEquals("45.2 MB", formatBytes(45_234_567))
        assertEquals("200 MB", formatBytes(200_000_000))
        assertEquals("You already have an account with a@example.com. Sign in with Apple and Google, as you did before.",
            io.github.danielkarp.trainfusion.core.backend.Identity.alreadyRegistered("a@example.com", listOf("google.com", "apple.com", "google.com")))
        assertEquals("You already have an account with this email. Sign in the way you did before.",
            io.github.danielkarp.trainfusion.core.backend.Identity.alreadyRegistered(null, listOf("phone")))
        assertEquals("1.2 GB", formatBytes(1_200_000_000))
        assertEquals("1.23 GB", formatBytes(1_234_000_000))
    }

    @Test
    fun rideInfoProblems() {
        assertNull(RideInfo.tripProblem("123"))
        assertNull(RideInfo.tripProblem("901"))
        assertNull(RideInfo.tripProblem("401"))  // limited
        assertNull(RideInfo.tripProblem("502"))  // express
        assertNull(RideInfo.tripProblem("601"))  // weekend local
        assertNull(RideInfo.tripProblem("312"))  // as the iOS app allows
        assertNotNull(RideInfo.tripProblem("805"))  // South County: outside the project
        assertNotNull(RideInfo.tripProblem("223"))
        assertNotNull(RideInfo.tripProblem("12"))
        assertNotNull(RideInfo.tripProblem("１２３"))  // not ASCII digits
        assertNull(RideInfo.carProblem("312"))
        assertNull(RideInfo.carProblem("3012"))
        assertNotNull(RideInfo.carProblem("412"))
        assertNotNull(RideInfo.carProblem("31"))
        // the sheet doesn't offer a vestibule in the middle of the car, but nothing else refuses one
        assertEquals(false, RideInfo.fits(RideInfo.Position.VESTIBULE, RideInfo.End.MIDDLE))
        assertEquals(true, RideInfo.fits(RideInfo.Position.VESTIBULE, RideInfo.End.NORTH))
        assertEquals(true, RideInfo.fits(RideInfo.Position.UPPER, RideInfo.End.MIDDLE))
        // nothing set is no ride
        assertNull(RideInfo().orNull)
        assertEquals(RideInfo(trip = 123), RideInfo(trip = 123).orNull)
    }

    @Test
    fun rideFromMetaUsesTheBestNtpRow() {
        val dir = tmp()
        File(dir, "clock.csv").writeText(
            "uptime_s,unix_s,ntp_offset_s,ntp_round_trip_s\n" +
                "100.000000,1000.000000,,\n" +
                "101.000000,1001.000000,0.500000,0.200000\n" +
                "102.000000,1002.000000,0.250000,0.020000\n",
        )
        File(dir, "meta.json").writeText(
            """{"started_uptime_s": 100.0, "started_unix_s": 1000.0, "ended_uptime_s": 700.0, "complete": true,
               "wheel_start_stop_uptime_s": [194.8761, 235.5],
               "app_version": "0.1 (1)", "ride": {"trip_number": null, "car_number": 312, "car_position": "upper", "car_end": "north"},
               "inferred": {"model_hash": "abc123", "direction": "southbound", "station_confidence": 0.95,
               "trajectory": {"started_uptime_s": 100.0, "step_s": 2.0, "speed_mps": [0.0, 1.25, 3], "position_m": [0.0, null, 5.5]},
               "stops": [
                 {"station": "Example", "stopped_uptime_s": 195.0, "left_uptime_s": 235.0, "doors_opened_uptime_s": 200.0,
                  "doors_closed_uptime_s": 230.0, "scheduled_departure_unix_s": 1130.0},
                 {"station": "Other", "doors_opened_uptime_s": 400.0, "doors_closed_uptime_s": null}],
               "trip": {"status": "found", "name": "101"}}}""",
        )
        val ride = Ride.read(dir, "20000102T030405Z")
        assertEquals(1000.25, ride.started!!, 1e-9)  // 100 + (1002 + 0.25 - 102)
        assertEquals(1600.25, ride.ended!!, 1e-9)
        assertTrue(ride.stoppedProperly)
        assertEquals(Ride.Train(null, 312, "upper", "north"), ride.train)
        assertEquals(1095.25, ride.stops[0].firstStationary!!, 1e-9)
        assertEquals(1135.25, ride.stops[0].lastStationary!!, 1e-9)
        assertEquals(1100.25, ride.stops[0].doorsOpened!!, 1e-9)
        assertEquals(1130.0, ride.stops[0].scheduledDeparture!!, 1e-9)  // (unix already)
        assertEquals(1095.1261, ride.wheelStartStop[0], 1e-9)
        assertEquals(94.8761, ride.wheelSeconds[0], 1e-9)
        assertNull(ride.stops[1].doorsClosed)
        assertNull(ride.stops[1].firstStationary)  // (from before it was saved)
        assertEquals(io.github.danielkarp.trainfusion.core.inference.Belief.Trip.Named("101"), ride.inferredTrip?.trip)
        assertEquals("abc123", ride.modelHash)
        assertEquals(Ride.Trajectory(1000.25, 2.0, listOf(0.0, 1.25, 3.0), listOf(0.0, null, 5.5)), ride.trajectory)
        assertEquals("Example → Other", ride.place)
        assertEquals("Jan 2 · Example → Other", ride.title { "Jan 2" })
        val body = ride.apiBody()
        assertEquals("[1095.126,1135.75]", body["wheel_start_stop_unix_s"].toString())  // to the millisecond
        assertTrue("wheel_start_stop_unix_s" !in Ride("x").apiBody())
        assertEquals("southbound", body["direction"]!!.jsonPrimitive.content)
        assertEquals(JsonNull, body["stops"]!!.jsonArray[1].jsonObject["doors_closed_unix_s"])
        assertEquals(312, body["train"]!!.jsonObject["car_number"]!!.jsonPrimitive.content.toInt())
        assertEquals(JsonNull, body["train"]!!.jsonObject["trip_number"])
        assertEquals("north", body["train"]!!.jsonObject["car_end"]!!.jsonPrimitive.content)
        assertEquals("abc123", body["model_hash"]!!.jsonPrimitive.content)
        assertEquals("""{"started_unix_s":1000.25,"step_s":2,"speed_mps":[0,1.25,3],"position_m":[0,null,5.5]}""",
            body["trajectory"].toString())
        assertEquals(1095.25, body["stops"]!!.jsonArray[0].jsonObject["first_stationary_unix_s"]!!.jsonPrimitive.double, 0.0)
        assertEquals(1130.0, body["stops"]!!.jsonArray[0].jsonObject["scheduled_departure_unix_s"]!!.jsonPrimitive.double, 0.0)
        // and it survives rides.json
        assertEquals(listOf(ride), Ride.decodeList(Ride.encodeList(listOf(ride))))
        assertEquals("Unknown ride", Ride("x").place)
        assertEquals("Unknown ride", Ride("x").title { "never" })  // (an id that isn't a date: no day)
        assertEquals("Sample ride", Ride("x", sample = true).place)
        // the short names, as History shows them
        assertEquals("San Francisco → San Jose", Ride("x", stationConfidence = 0.95,
            stops = listOf(Ride.Stop("San Francisco 4th & King Street", doorsOpened = 1.0), Ride.Stop("San Jose Diridon", doorsOpened = 2.0))).place)
        assertEquals("A (unsure)", Ride("x", stops = listOf(Ride.Stop("A", doorsOpened = 1.0)), stationConfidence = 0.5).place)
        dir.deleteRecursively()
    }

    /** The API's numbers: at most two decimals, written digit for digit; nothing it can't take. */
    @Test
    fun apiBodyNumbersHaveTwoDecimals() {
        val ride = Ride("x", started = 1_763_230_502.123456, ended = 27.43, stationConfidence = 0.976,
            stops = listOf(Ride.Stop("A", firstStationary = -0.005, lastStationary = Double.NaN, doorsOpened = 1e16, doorsClosed = 100.0)))
        val text = ride.apiBody().toString()
        assertTrue(text, "\"started_unix_s\":1763230502.12," in text)
        assertTrue(text, "\"ended_unix_s\":27.43," in text)
        assertTrue(text, "\"station_confidence\":0.98," in text)
        assertTrue(text, "\"first_stationary_unix_s\":-0.01," in text)  // (half away from zero, as Swift rounds)
        assertTrue(text, "\"last_stationary_unix_s\":null," in text)
        assertTrue(text, "\"doors_opened_unix_s\":null," in text)
        assertTrue(text, "\"doors_closed_unix_s\":100," in text)
        assertTrue(text, "\"trajectory\":null" in text)
        // and it's JSON whatever reads it
        assertEquals(1763230502.12, Json.parseToJsonElement(text).jsonObject["started_unix_s"]!!.jsonPrimitive.double, 0.0)
        // the server's measurement, with where its sufficient statistics went
        val back = Ride.fromServer("x", Json.parseToJsonElement(
            """{"started_unix_s": 1.5, "model_hash": "h", "posterior_blob": "gs://b/m.psf1.gz",
               "trajectory": {"started_unix_s": 1.5, "step_s": 2, "speed_mps": [0, 1.5], "position_m": null}}""").jsonObject)
        assertEquals("gs://b/m.psf1.gz", back.posteriorBlob)
        assertEquals(Ride.Trajectory(1.5, 2.0, listOf(0.0, 1.5), null), back.trajectory)
        assertEquals("h", back.modelHash)
        // a trajectory with a speed missing isn't one
        assertNull(Ride.fromServer("x", Json.parseToJsonElement(
            """{"trajectory": {"started_unix_s": 1.5, "step_s": 2, "speed_mps": [0, null]}}""").jsonObject).trajectory)
    }

    @Test
    fun ntpReply() {
        val request = Ntp.request()
        val reply = ByteArray(48)
        reply[0] = 0x24  // version 4, mode 4 (server)
        reply[1] = 2  // stratum
        System.arraycopy(request, 40, reply, 24, 8)
        // the server received at unix 1000.5 and sent at 1000.6 (seconds since 1900)
        fun put(at: Int, unix: Double) {
            val ntp = unix + 2_208_988_800.0
            val s = ntp.toLong()
            val frac = ((ntp - s) * 4_294_967_296.0).toLong()
            for (i in 0 until 4) reply[at + i] = (s shr (24 - 8 * i)).toByte()
            for (i in 0 until 4) reply[at + 4 + i] = (frac shr (24 - 8 * i)).toByte()
        }
        put(32, 1000.5)
        put(40, 1000.6)
        // sent at uptime 10 (clock 1000.0), received at uptime 10.3
        val s = Ntp.parse(request, reply, 48, 10.0, 1000.0, 10.3)!!
        assertEquals(10.3, s.uptime, 1e-9)
        assertEquals(1000.3, s.unix, 1e-6)
        assertEquals(0.2, s.roundTrip, 1e-6)  // 0.3 elapsed, 0.1 at the server
        assertEquals(0.4, s.offset, 1e-6)  // ((1000.5 - 1000) + (1000.6 - 1000.3)) / 2
        // a reply to someone else's request
        reply[24] = (reply[24] + 1).toByte()
        assertNull(Ntp.parse(request, reply, 48, 10.0, 1000.0, 10.3))
    }
}
