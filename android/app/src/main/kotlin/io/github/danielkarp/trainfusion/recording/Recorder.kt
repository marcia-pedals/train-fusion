package io.github.danielkarp.trainfusion.recording

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import io.github.danielkarp.trainfusion.BuildConfig
import io.github.danielkarp.trainfusion.TrainFusionApp
import io.github.danielkarp.trainfusion.core.inference.Belief
import io.github.danielkarp.trainfusion.core.recording.Ntp
import io.github.danielkarp.trainfusion.core.recording.NtpSample
import io.github.danielkarp.trainfusion.core.recording.RecordingID
import io.github.danielkarp.trainfusion.core.recording.Ride
import io.github.danielkarp.trainfusion.core.recording.RideInfo
import io.github.danielkarp.trainfusion.core.recording.SufficientStatsWriter
import io.github.danielkarp.trainfusion.platform.AndroidClock
import io.github.danielkarp.trainfusion.platform.Storage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File
import java.util.Date

/**
 * One recording at a time: audio + motion sensors (+ the barometer, with Record Barometer on) + clock log, into
 * recordings/<id>/ (ios/TrainRecorder/Recorder.swift; docs/recorder.md describes the files).
 * Its state is read by the screens; everything here runs on the main thread.
 */
class Recorder(private val app: TrainFusionApp) {
    data class Live(
        val audio: AudioCapture.Status = AudioCapture.Status(),
        val accelSamples: Int = 0,
        val gyroSamples: Int = 0,
        val magSamples: Int = 0,
        val baroSamples: Int = 0,
        val fusedSamples: Int = 0,
        val ntp: NtpSample? = null,
    )

    var activeID by mutableStateOf<String?>(null)
        private set
    /** When the recording started, unix milliseconds. */
    var startedAt by mutableStateOf<Long?>(null)
        private set
    var live by mutableStateOf(Live())
        private set
    var busy by mutableStateOf(false)  // starting or stopping
        private set
    var stopping by mutableStateOf(false)  // stopped, and saving what it inferred
        private set
    var starting by mutableStateOf(false)  // starting the sensors
        private set
    var error by mutableStateOf<String?>(null)
    /** Microphone access was refused: nothing can be recorded (the Measure screen says so, with a way to Settings). */
    var microphoneDenied by mutableStateOf(false)
        private set
    /**
     * Car (and where in it) of the recording in progress (or, typed in before starting, of the
     * next one), and the trip override. Set with `setRide`.
     */
    var ride by mutableStateOf<RideInfo?>(null)
        private set
    /**
     * When the rider marked the wheels starting or stopping (the Labels tab), uptime seconds, in
     * order. Saved in meta.json at every change.
     */
    var wheelTimes by mutableStateOf<List<Double>>(emptyList())
        private set
    /** wheelTimes in seconds into the recording. */
    val wheelSeconds: List<Double> get() = wheelTimes.map { it - started.first }
    /** What the model believes about the recording in progress. */
    val inference = InferenceStore()

    private var dir: File? = null
    private var started = 0.0 to 0.0  // uptime, unix
    private var audio: AudioCapture? = null
    private var motion: MotionCapture? = null
    private var clock: ClockLog? = null
    private var poll: Job? = null
    private var liveInference: LiveInference? = null

    /** While it starts: its directory is there already. */
    private var startingID: String? = null
    /** The recording in progress or being started, which isn't a ride yet. */
    val currentID: String? get() = activeID ?: startingID

    val isRecording: Boolean get() = activeID != null

    suspend fun start() {
        if (isRecording || busy) return
        busy = true
        starting = true
        error = null
        try {
            microphoneDenied = !microphoneGranted()
            if (microphoneDenied) return
            val now = AndroidClock.now()
            val id = RecordingID.make(Date((now.second * 1000).toLong()))
            val dir = File(Storage.recordings(app), id)
            startingID = id
            try {
                dir.mkdirs()
                // keeps the app running with the screen off, and says so in a notification
                RecordingService.start(app, (now.second * 1000).toLong())
                val clock = ClockLog(dir)
                val motion = MotionCapture(app, dir, barometer = app.settings.recordBarometer)
                val audio = AudioCapture(app, dir)
                // the model runs alongside, fed from the same callbacks that write the files
                val inference = LiveInference(app, inference, now.first, now.second, motion.deviceMotion)
                audio.onBuffer = { x, n, t -> inference.audio(x, n, t) }
                motion.inference = inference
                try {
                    // off the main thread: starting the audio hardware can take a moment
                    withContext(Dispatchers.IO) { audio.start() }
                } catch (e: Exception) {
                    withContext(Dispatchers.IO) { clock.stop(finalNTP = false); motion.stop() }
                    inference.stop()
                    throw e
                }
                motion.start()
                this.clock = clock; this.motion = motion; this.audio = audio; this.liveInference = inference
            } catch (e: Exception) {
                dir.deleteRecursively()
                RecordingService.stop(app)
                error = "Couldn't start: ${e.message ?: e.javaClass.simpleName}"
                return
            }
            this.dir = dir
            started = now
            startedAt = (now.second * 1000).toLong()
            activeID = id
            live = Live()
            wheelTimes = emptyList()
            writeMeta(ended = null)  // so a recording that never gets stopped is still described
            poll = app.scope.launch {
                while (true) {
                    delay(1000)
                    refreshLive()
                }
            }
        } finally {
            busy = false
            starting = false
            startingID = null
        }
    }

    private fun microphoneGranted() =
        ContextCompat.checkSelfPermission(app, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    /**
     * Looks again at what was refused, without asking: at launch, and on coming back to the
     * app (perhaps from Settings). What hasn't been asked yet doesn't count as refused.
     * (Android has no permission for the barometer, so there's no Motion & Fitness to refuse.)
     */
    fun checkPermissions() {
        microphoneDenied = app.settings.askedMicrophone && !microphoneGranted()
    }

    @JvmName("changeRide")  // (the property's own setter is setRide)
    fun setRide(ride: RideInfo?) {
        this.ride = ride?.orNull
        writeMeta(ended = null)  // nothing happens if no recording is in progress yet
    }

    /** The wheels started or stopped at `uptime`. */
    fun markWheel(uptime: Double) {
        if (!isRecording) return
        wheelTimes = (wheelTimes + uptime).sorted()
        writeMeta(ended = null)
    }

    /** Forgets wheelTimes[index]. */
    fun deleteWheel(index: Int) {
        if (!isRecording) return
        wheelTimes = wheelTimes.filterIndexed { i, _ -> i != index }
        writeMeta(ended = null)
    }

    /**
     * Stops the sensors, then waits while the model smooths the whole ride and works out
     * what to save of it (the header says "Saving…"), and writes it.
     */
    suspend fun stop() {
        if (!isRecording || busy) return
        busy = true
        stopping = true
        try {
            val (audio, motion, clock) = Triple(audio, motion, clock)
            withContext(Dispatchers.IO) {
                audio?.stop()
                motion?.stop()
                clock?.stop(finalNTP = true)
            }
            poll?.cancel()
            finish(liveInference?.finish())
        } finally {
            busy = false
            stopping = false
        }
    }

    private suspend fun finish(final: LiveInference.FinalSnapshot?) {
        val id = activeID ?: return
        final?.belief?.let { inference.publish(listOf(it)) }
        val ended = AndroidClock.now()
        val (dir, started) = dir to started
        withContext(Dispatchers.IO) { saveStats(app, final, id, dir, started) }
        writeMeta(ended = ended, final = final)
        poll = null; audio = null; motion = null; clock = null; this.dir = null; liveInference = null
        activeID = null
        startedAt = null
        ride = null  // the next recording is another train
        wheelTimes = emptyList()
        RecordingService.stop(app)
        app.recordingEnded(id)
    }

    private fun refreshLive() {
        val audio = audio ?: return
        val motion = motion ?: return
        live = Live(audio.status, motion.accelCount, motion.gyroCount, motion.magCount, motion.baroCount, motion.fusedCount, clock?.latestNTP)
    }

    /**
     * What the model believed when the recording was stopped: the stops it found, when the
     * train stood, left, and the doors opened and closed at each (the start of each chime), its
     * best guess at the stations and when the trip was scheduled to leave each, the 0.5 Hz
     * smoothed trajectory, and the trip. Null if it never ran.
     */
    private fun inferred(final: LiveInference.FinalSnapshot?): JsonElement =
        inferred(app, final?.belief ?: inference.belief, final, started, ride?.trip)

    private fun writeMeta(ended: Pair<Double, Double>?, final: LiveInference.FinalSnapshot? = null) {
        val dir = dir ?: return
        val id = activeID ?: return
        try {
            writeMeta(dir, id, ended, final)
        } catch (e: Exception) {
            Log.e("Recorder", "couldn't write meta.json", e)
            error = "Couldn't save the recording's description (meta.json): ${e.message ?: e.javaClass.simpleName}"
        }
    }

    private fun writeMeta(dir: File, id: String, ended: Pair<Double, Double>?, final: LiveInference.FinalSnapshot?) {
        val fields = sortedMapOf<String, JsonElement>(
            "format_version" to JsonPrimitive(1),
            "id" to JsonPrimitive(id),
            "complete" to JsonPrimitive(ended != null),
            "started_uptime_s" to JsonPrimitive(started.first),
            "started_unix_s" to JsonPrimitive(started.second),
            "ended_uptime_s" to (ended?.let { JsonPrimitive(it.first) } ?: JsonNull),
            "ended_unix_s" to (ended?.let { JsonPrimitive(it.second) } ?: JsonNull),
            // iOS has device_model ("iPhone15,2") and ios_version; Android says what it is instead
            "platform" to JsonPrimitive("android"),
            "device_model" to JsonPrimitive(Build.MODEL),
            "device_manufacturer" to JsonPrimitive(Build.MANUFACTURER),
            "device" to JsonPrimitive(Build.DEVICE),
            "android_version" to JsonPrimitive(Build.VERSION.RELEASE),
            "android_sdk" to JsonPrimitive(Build.VERSION.SDK_INT),
            "app_version" to JsonPrimitive(appVersion),
            "ntp_server" to JsonPrimitive(Ntp.SERVER),
            "audio" to (audio?.meta ?: JsonObject(emptyMap())),
            "motion" to (motion?.meta ?: JsonObject(emptyMap())),
            "inferred" to (if (ended == null) JsonNull else inferred(final)),
            "wheel_start_stop_uptime_s" to JsonArray(wheelTimes.map(::JsonPrimitive)),
            // typed in by the rider; null if they didn't
            "ride" to (ride?.let {
                buildJsonObject {
                    put("trip_number", it.trip?.let(::JsonPrimitive) ?: JsonNull)
                    put("car_number", it.car?.let(::JsonPrimitive) ?: JsonNull)
                    put("car_position", it.position.raw)
                    put("car_end", it.end.raw)
                }
            } ?: JsonNull),
        )
        val text = pretty.encodeToString(JsonElement.serializer(), JsonObject(fields))
        val tmp = File(dir, ".meta.json.tmp")
        tmp.writeText(text)
        if (!tmp.renameTo(File(dir, "meta.json"))) throw java.io.IOException("couldn't replace meta.json")
    }

    companion object {
        val appVersion = "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})"
        private val pretty = Json { prettyPrint = true }

        /**
         * Writes the final snapshot's Layer 1 sufficient statistics where the ride's sharing
         * finds them ([Storage.posterior]), timed by the recording's NTP offset if it has one.
         * `started`: uptime, unix.
         */
        fun saveStats(context: Context, final: LiveInference.FinalSnapshot?, id: String, dir: File?, started: Pair<Double, Double>) {
            val stats = final?.stats ?: return
            val startedUnix = dir?.let { Ride.ntpOffset(it) }?.let { started.first + it } ?: started.second
            try {
                SufficientStatsWriter.write(stats, SharedModel.hash(context), startedUnix, Storage.posterior(context, id))
            } catch (e: Exception) {
                Log.e("Recorder", "couldn't write the sufficient statistics", e)
            }
        }

        /**
         * meta.json's `inferred`, for a recording that started at `started` (uptime, unix).
         * Each stop's scheduled departure is from the trip typed in over the inferred one, if
         * there is one (as the stops table shows it), else from the inferred trip.
         */
        fun inferred(
            context: Context, belief: Belief?, final: LiveInference.FinalSnapshot?, started: Pair<Double, Double>, tripOverride: Int?,
        ): JsonElement {
            belief ?: return JsonNull
            val startedUptime = started.first
            val best = belief.stations.firstOrNull()
            val schedule = tripOverride?.let { SharedModel.departures(context, it, started.second) ?: emptyList() } ?: belief.schedule
            val scheduled = HashMap<String, Double>()
            for (s in schedule) scheduled.putIfAbsent(s.station, s.time)
            val trajectory = final?.trajectory?.let { tr ->
                buildJsonObject {
                    put("started_uptime_s", startedUptime)
                    put("step_s", tr.stepS)
                    put("speed_mps", JsonArray(tr.speedMps.map(::JsonPrimitive)))
                    put("position_m", tr.positionM?.let { p -> JsonArray(p.map(::JsonPrimitive)) } ?: JsonNull)
                }
            } ?: JsonNull
            return buildJsonObject {
                put("model_hash", SharedModel.hash(context)?.let(::JsonPrimitive) ?: JsonNull)
                put("direction", best?.let { JsonPrimitive(if (it.southbound) "southbound" else "northbound") } ?: JsonNull)
                put("station_confidence", best?.let { JsonPrimitive(it.p) } ?: JsonNull)  // of the last stop's station and the direction
                put("stops", buildJsonArray {
                    belief.stopLog.forEach { stop ->
                        add(buildJsonObject {
                            put("station", stop.station?.let(::JsonPrimitive) ?: JsonNull)
                            put("stopped_uptime_s", startedUptime + stop.stood)
                            put("left_uptime_s", stop.left?.let { JsonPrimitive(startedUptime + it) } ?: JsonNull)
                            put("doors_opened_uptime_s", stop.opened?.let { JsonPrimitive(startedUptime + it) } ?: JsonNull)
                            put("doors_closed_uptime_s", stop.closed?.let { JsonPrimitive(startedUptime + it) } ?: JsonNull)
                            put("scheduled_departure_unix_s", stop.station?.let { scheduled[it] }?.let(::JsonPrimitive) ?: JsonNull)
                            put("instance", stop.instance?.shifted(startedUptime)?.meta() ?: JsonNull)
                        })
                    }
                })
                put("trajectory", trajectory)
                put("trip", buildJsonObject {
                    put("status", belief.trip.status)
                    put("name", belief.trip.name?.let(::JsonPrimitive) ?: JsonNull)
                })
            }
        }
    }
}
