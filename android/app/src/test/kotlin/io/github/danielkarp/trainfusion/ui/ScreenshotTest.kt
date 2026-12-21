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
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.unit.dp
import io.github.danielkarp.trainfusion.core.inference.AccelDial
import io.github.danielkarp.trainfusion.core.inference.Belief
import io.github.danielkarp.trainfusion.core.inference.Quat
import io.github.danielkarp.trainfusion.core.inference.Vec2
import io.github.danielkarp.trainfusion.core.inference.Vec3
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import kotlin.math.cos
import kotlin.math.sin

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

    private val moving = Belief(
        second = 1234, speedMean = 24.6, speedSd = 1.1, stops = 3, regimeP = doubleArrayOf(0.1, 0.2, 0.7),
        modeP = doubleArrayOf(0.97, 0.01, 0.0, 0.0, 0.0, 0.02), phoneState = 0,
        speedHist = FloatArray(39) { k -> if (k in 22..26) 0.2f else 0f }, pStanding = 0.03,
        distanceSinceStop = 1800.0, legs = listOf(2900.0, 3100.0),
        stopLog = listOf(
            Belief.Stop(305, 294, 298, 330, "Hillsdale"),
            Belief.Stop(605, 594, null, 628, "Belmont"),
            Belief.Stop(905, 894, 897, 931, "San Carlos"),
        ),
        place = Belief.Place("San Carlos", "Redwood City", southbound = true, confidence = 0.97, progress = 0.55,
            metresFromLast = 1800.0, metresToNext = 1450.0, alternative = null),
        stations = listOf(Belief.Station("San Carlos", true, 0.97), Belief.Station("Belmont", true, 0.02), Belief.Station("Redwood City", false, 0.01)),
        patterns = listOf(
            Belief.Pattern("Local SB (22 stops)", "Local Weekday", true, false, 0.62),
            Belief.Pattern("Local SB (21 stops)", "Local Weekday", true, false, 0.3),
            Belief.Pattern("Limited SB (14 stops)", "Limited", true, false, 0.06),
            Belief.Pattern("unknown SB", "Unknown", true, true, 0.02),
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
    )

    @Test
    fun waiting() = shot("measure-waiting") { BeliefView(null, null, null, "Listening…", Units(false)) }

    @Test
    fun movingBetweenStations() = shot("measure-moving") { BeliefView(moving, started, null, "Listening…", Units(false)) }

    @Test
    fun atAStation() = shot("measure-station") {
        BeliefView(moving.copy(modeP = doubleArrayOf(0.02, 0.0, 0.0, 0.95, 0.03, 0.0), distanceSinceStop = 5.0, speedMean = 0.0, stops = 4,
            stopLog = moving.stopLog + Belief.Stop(1225, 1214, 1218, null, "Redwood City"),
            place = moving.place!!.copy(last = "Redwood City", next = "Menlo Park", progress = 0.0, metresFromLast = 5.0, metresToNext = 3000.0)),
            started, null, "Listening…", Units(true))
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

