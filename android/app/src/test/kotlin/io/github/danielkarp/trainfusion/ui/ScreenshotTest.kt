package io.github.danielkarp.trainfusion.ui

import android.app.Application
import android.graphics.Bitmap
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column

import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import android.graphics.Canvas
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.unit.dp
import io.github.danielkarp.trainfusion.core.inference.AccelDial
import io.github.danielkarp.trainfusion.core.inference.Belief
import io.github.danielkarp.trainfusion.core.inference.StopInstance
import io.github.danielkarp.trainfusion.core.inference.Quat
import io.github.danielkarp.trainfusion.core.inference.Track
import io.github.danielkarp.trainfusion.core.inference.Vec2
import io.github.danielkarp.trainfusion.core.inference.Vec3
import io.github.danielkarp.trainfusion.core.recording.RideInfo
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The Measure screen's tabs and a consent question, rendered on the JVM (Robolectric's
 * native graphics) from made-up beliefs, into app/build/screenshots/: for looking at layout
 * changes without a phone. Nothing here comes from a recording.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class, qualifiers = "w393dp-h852dp-xxhdpi")
class ScreenshotTest {
    @get:Rule val compose = createAndroidComposeRule<ComponentActivity>()
    private val out = File("build/screenshots").also { it.mkdirs() }

    private fun shot(name: String, content: @Composable () -> Unit) {
        // (the clock driven by hand: the acceleration dial redraws 30 times a second, so the
        // screen is never idle on its own)
        compose.mainClock.autoAdvance = false
        compose.setContent {
            TrainFusionTheme {
                Column(Modifier.width(393.dp).background(Palette.background).padding(16.dp)) { content() }
            }
        }
        compose.mainClock.advanceTimeBy(2000)
        compose.waitForIdle()
        // (captureToImage waits for a frame on the thread that would draw it: draw it here instead)
        val view = compose.activity.window.decorView
        val content = (view.findViewById<android.view.ViewGroup>(android.R.id.content)).getChildAt(0)
        val bitmap = Bitmap.createBitmap(content.width, content.height, Bitmap.Config.ARGB_8888)
        content.draw(Canvas(bitmap))
        File(out, "$name.png").outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    }

    private val started = 1_700_000_000_000L  // ms
    private fun at(second: Int) = started / 1000.0 + second

    /** At a station every 300 s, 1 km apart, running evenly between them. */
    private val track = List(1501) { it / 0.3 }.let { run ->
        Track(1.0, run, listOf(1000.0, 2000.0, 3000.0, 4000.0, 5000.0),
            listOf("Hillsdale", "Belmont", "San Carlos", "Redwood City", "Menlo Park"), 0.97)
    }

    private val moving = Belief(
        track = track,
        second = 1234, speedMean = 24.6, speedSd = 1.1, stops = 3, regimeP = doubleArrayOf(0.1, 0.2, 0.69, 0.01),
        modeP = doubleArrayOf(0.97, 0.03, 0.0, 0.0, 0.0, 0.0), phoneState = 0,
        speedHist = FloatArray(39) { k -> if (k in 22..26) 0.2f else 0f }, pStanding = 0.03,
        distanceSinceStop = 1800.0, legs = listOf(2900.0, 3100.0),
        stopLog = listOf(
            Belief.Stop(305, 294, 298, 330, "Hillsdale", left = 333),
            Belief.Stop(605, 594, null, 628, "Belmont", left = 631),
            Belief.Stop(905, 894, 897, null, "San Carlos", left = 935),
        ),
        place = Belief.Place("San Carlos", "Redwood City", southbound = true, confidence = 0.97, progress = 0.55,
            metresFromLast = 1800.0, metresToNext = 1450.0, alternative = null),
        stations = listOf(Belief.Station("San Carlos", true, 0.97), Belief.Station("Belmont", true, 0.02), Belief.Station("Redwood City", false, 0.01)),
        patterns = listOf(
            Belief.Pattern("Local SB (22 stops)", "Local Weekday", true, false, 0.62),
            Belief.Pattern("Local SB (21 stops)", "Local Weekday", true, false, 0.3),
            Belief.Pattern("Limited SB (14 stops)", "Limited", true, false, 0.06),
            Belief.Pattern("unknown SB", "Unknown", true, true, 0.02),
            Belief.Pattern("Express SB (9 stops)", "Express", true, false, 0.0004), // (too unlikely to show)
        ),
        trip = Belief.Trip.Named("123"),
        schedule = listOf("Hillsdale" to 320, "Belmont" to 620, "San Carlos" to 925, "Redwood City" to 1230, "Menlo Park" to 1500, "Palo Alto" to 1680)
            .map { Belief.Scheduled(it.first, at(it.second)) },
        accelInUse = true, accelReading = 0.28, toneEvidence = 2.3, wheelEvidence = 0.9,
        accelDial = AccelDial(
            belief = DoubleArray(36) { k -> if (k == 0) 0.6 else if (k == 1 || k == 35) 0.15 else 0.1 / 33 }, turned = 0.4,
            e1 = Vec3(1.0, 0.0, 0.0), e2 = Vec3(0.0, 1.0, 0.0), down = Vec3(0.0, 0.0, -1.0), g = 9.81,
            reading = Vec2(0.3, 0.12), zero = Vec3(0.004, 0.001, 0.003), axis = Vec2(cos(0.4), sin(0.4)), forward = Vec2(cos(0.4), sin(0.4)),
            attitude = Quat.IDENTITY, time = 1234.0,
        ),
        speedStep = 0.25,
        speedP = DoubleArray(161) { k ->
            if (k == 0) 0.03 else 0.97 * 0.25 / (1.1 * sqrt(2 * PI)) * exp(-0.5 * ((k * 0.25 - 24.6) / 1.1).pow(2))
        },
        speedMoving = 24.6,
        trainPositionP = DoubleArray(35) { k ->
            val x = -85.0 + (k + 0.5) * (170.0 / 35.0)
            exp(-0.5 * ((x - 32.0) / 14.0).pow(2))
        }.let { a -> val s = a.sum(); DoubleArray(a.size) { a[it] / s } },
        trainPositionMean = 32.0,
        trainPositionSd = 14.0,
        levels = listOf(
            Belief.Level("Vib", -38.0, -40.5, 3.0, true, -58.0..-20.0),
            Belief.Level("Sway", -24.0, -25.5, 2.5, true, -42.0..-12.0),
            Belief.Level("Rumble", 51.0, 49.0, 2.5, true, 36.0..64.0),
        ),
        tone = spectrum(1234, 16000.0 / 4096, 620, listOf(310.0, 620.0, 930.0, 1240.0), seed = 1),
        wheel = spectrum(1231, 100.0 / 512, 257, listOf(7.6, 15.2, 22.8, 30.4), seed = 2),
    )

    /** A made-up line spectrum: a little noise, and a peak at each of `lines` (Hz). */
    private fun spectrum(second: Int, hzPerBin: Double, bins: Int, lines: List<Double>, seed: Long): Belief.Spectrum {
        val rng = Random(seed)
        val db = FloatArray(bins) { (rng.nextDouble() * 2.5).toFloat() }
        for (hz in lines) {
            val k = (hz / hzPerBin).roundToInt()
            for (d in -1..1) if (k + d in 0 until bins) db[k + d] += (14 - 6 * abs(d)).toFloat()
        }
        val raw = FloatArray(bins) { k -> (-30 - 25 * k.toFloat() / bins + db[k] + rng.nextDouble() * 4).toFloat() }
        return Belief.Spectrum(second, db, raw, hzPerBin, lines, 24.6, 0.97, true)
    }

    @Test
    fun waiting() = shot("measure-waiting") { BeliefView(null, null, null, "Listening…", Units(false)) }

    @Test
    fun movingBetweenStations() = shot("measure-moving") { BeliefView(moving, started, null, "Listening…", Units(false)) }

    @Test
    fun atAStation() = shot("measure-station") {
        BeliefView(moving.copy(modeP = doubleArrayOf(0.02, 0.0, 0.0, 0.95, 0.03, 0.0), distanceSinceStop = 5.0, speedMean = 0.0, stops = 4,
            stopLog = moving.stopLog + Belief.Stop(1225, 1214, 1218, null, "Redwood City", instance = standing),
            standing = Belief.Standing(standing, "Redwood City", 0.97, 4),
            place = moving.place!!.copy(last = "Redwood City", next = "Menlo Park", progress = 0.0, metresFromLast = 5.0, metresToNext = 3000.0)),
            started, null, "Listening…", Units(true))
    }

    /** At Redwood City, scheduled to leave at 1230: the doors opened, and still open. */
    private val standing = instance(1214.3, null, StopInstance.Kind.WHEEL_STOP to 0.0, StopInstance.Kind.OPEN_START to 2.4, StopInstance.Kind.OPEN_END to 8.1)

    private fun instance(start: Double, end: Double?, vararg events: Pair<StopInstance.Kind, Double>) =
        StopInstance(1, start, end, events.map { StopInstance.Event(it.first, start + it.second) })

    /** A stop whose doors closed twice, the second time around when it was scheduled to leave. */
    private val longStop = instance(894.2, 1007.0,
        StopInstance.Kind.WHEEL_STOP to 0.0, StopInstance.Kind.OPEN_START to 2.5, StopInstance.Kind.OPEN_END to 8.2,
        StopInstance.Kind.CLOSE_START to 29.0, StopInstance.Kind.CLOSE_END to 37.0,
        StopInstance.Kind.OPEN_START to 41.0, StopInstance.Kind.OPEN_END to 46.5,
        StopInstance.Kind.CLOSE_START to 98.0, StopInstance.Kind.CLOSE_END to 106.1, StopInstance.Kind.WHEEL_START to 112.8)

    @Test
    fun stopSheet() = shot("sheet-stop") {
        Column(Modifier.background(Palette.groupedBackground)) { StopSheetContent("San Carlos", longStop, 1235.0, 925.0) {} }
    }

    /** A row of the stops table brings up its stop's widget, and Done puts it away; a stop without one does nothing. */
    @Test
    fun aRowBringsUpItsStop() {
        val stops = listOf(moving.stopLog[1], moving.stopLog[2].copy(instance = longStop))
        compose.setContent {
            TrainFusionTheme {
                StopsCard(stops, 0.97, 1234, moving.trip, moving.schedule, started, Modifier)
            }
        }
        compose.onNodeWithText("1:52").assertExists()  // its dwell: the instance's length
        compose.onNodeWithText("Belmont").performClick()
        compose.onNodeWithText("Done").assertDoesNotExist()
        compose.onNodeWithText("San Carlos").performClick()
        compose.onNodeWithText("Done").assertExists()
        compose.onAllNodesWithContentDescription("Doors closing").assertCountEquals(2)
        compose.onNodeWithContentDescription("Scheduled departure").assertExists()
        compose.onNodeWithText("Done").performClick()
        compose.onNodeWithText("Done").assertDoesNotExist()
    }

    @Test
    fun unsure() = shot("measure-unsure") {
        BeliefView(moving.copy(place = moving.place!!.copy(confidence = 0.55, alternative = "Belmont → Hillsdale"), trip = Belief.Trip.NotYetKnown,
            schedule = emptyList()), null, null, "", Units(false))
    }

    @Test
    fun notAStation() = shot("measure-hold") {
        BeliefView(moving.copy(place = moving.place!!.copy(confidence = 0.8), stops = 4, distanceSinceStop = 400.0,
            stopLog = moving.stopLog + Belief.Stop(1100, 1080, null, null, null)), started, null, "", Units(false))
    }

    @Test
    fun sensors() = shot("measure-sensors") { BeliefView(moving, started, null, "", Units(false), initialTab = BeliefTab.SENSORS) }

    @Test
    fun belief() = shot("measure-belief") { BeliefView(moving, started, null, "", Units(false), initialTab = BeliefTab.BELIEF) }

    @Test
    fun beliefBeforeTheFirstStop() = shot("measure-belief-waiting") {
        BeliefView(null, null, null, "Listening…", Units(false), initialTab = BeliefTab.BELIEF)
    }

    @Test
    fun sensorsCleaned() = shot("measure-sensors-cleaned") {
        BeliefView(moving, started, null, "", Units(false), initialTab = BeliefTab.SENSORS, rawSpectra = false)
    }

    @Test
    fun label() = shot("measure-label") {
        BeliefView(moving, started, null, "", Units(false), initialTab = BeliefTab.LABEL,
            ride = RideInfo(car = 312, position = RideInfo.Position.UPPER, end = RideInfo.End.NORTH),
            wheelTimes = listOf(594.312, 630.944, 893.871, 935.205, 1233.518), labelling = Labelling({}, {}, {}))
    }

    /** A playback: every time has its station, from the whole ride. */
    @Test
    fun labelPlayback() = shot("measure-label-playback") {
        BeliefView(moving, started, null, "", Units(false), initialTab = BeliefTab.LABEL,
            ride = RideInfo(car = 312), wheelTimes = listOf(594.312, 630.944, 1500.25), track = track)
    }

    @Test
    fun tripOverride() = shot("measure-trip-override") {
        BeliefView(moving, started, null, "", Units(false), ride = RideInfo(trip = 123), tripOverride = 123, onSetTrip = {})
    }

    @Test
    fun carSheet() = shot("sheet-car") {
        RideSheetContent(RideInfo(trip = 123, car = 312, position = RideInfo.Position.UPPER, end = RideInfo.End.NORTH), {}, {})
    }

    @Test
    fun tripSheet() = shot("sheet-trip") {
        Column(Modifier.background(Palette.groupedBackground)) {
            TripSheetContent(Belief.Trip.Named("101"), 123, known = { false }, onSave = {}, onDismiss = {})
        }
    }

    @Test
    fun shareQuestion() = shot("consent-measurements") {
        ConsentContent("Share Train Measurements?", SharingInfo.MEASUREMENTS_PURPOSE, SharingInfo.measurementsRows + SharingInfo.deleteRow,
            listOf(ConsentChoice("Always share", primary = true) {}, ConsentChoice("Share just this ride") {}, ConsentChoice("No, and don't ask again") {}))
    }

    @Test
    fun uploadQuestion() = shot("consent-upload") {
        ConsentContent("Share full recording?", SharingInfo.RECORDING_PURPOSE + " · 45.2 MB", SharingInfo.recordingRows + SharingInfo.deleteRow,
            listOf(ConsentChoice("Share", primary = true) {}, ConsentChoice("Don't share") {}, ConsentChoice("Don't ask again") {}))
    }
}

