package io.github.marcia_pedals.trainfusion.recording

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.Process
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import io.github.marcia_pedals.trainfusion.core.inference.Belief
import io.github.marcia_pedals.trainfusion.core.inference.InferenceEngine
import io.github.marcia_pedals.trainfusion.core.inference.LiveDial
import io.github.marcia_pedals.trainfusion.core.inference.Model
import io.github.marcia_pedals.trainfusion.core.inference.Quat
import io.github.marcia_pedals.trainfusion.core.inference.Schedule
import io.github.marcia_pedals.trainfusion.core.inference.Vec3
import kotlinx.coroutines.CompletableDeferred
import java.security.MessageDigest
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

/** What a screen shows: the latest belief. */
class InferenceStore {
    var belief by mutableStateOf<Belief?>(null)
        private set
    var message by mutableStateOf<String?>(null)
    /** The acceleration dial between beliefs: fed by whatever feeds the engine. */
    val dial = LiveDial()

    fun publish(beliefs: List<Belief>) {
        beliefs.lastOrNull()?.let {
            belief = it
            dial.believe(it.accelDial)
        }
    }

    /** dial: false when whoever feeds the dial has started it over already (a replay). */
    fun reset(dial: Boolean = true) {
        belief = null
        message = null
        if (dial) this.dial.reset()
    }
}

/** model.json (about a megabyte of JSON) and gtfs.json, each loaded once. */
object SharedModel {
    private class Loaded(val model: Model, val hash: String)
    @Volatile private var loaded: Result<Loaded>? = null
    @Volatile private var schedule: Result<Schedule?>? = null

    private fun load(context: Context): Result<Loaded> = loaded ?: synchronized(this) {
        loaded ?: runCatching {
            val bytes = context.assets.open("model.json").use { it.readBytes() }
            val hash = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            Loaded(Model.load(bytes.inputStream()), hash)
        }.also { loaded = it }
    }

    fun get(context: Context): Result<Model> = load(context).map { it.model }

    /** SHA-256 hex digest of the bundled model.json; null if it doesn't load. */
    fun hash(context: Context): String? = load(context).getOrNull()?.hash

    /**
     * The timetable the app was built with (gtfs.json, from app/export.py); null if it isn't
     * in the assets or doesn't load: the station layer then knows no stop patterns.
     */
    fun schedule(context: Context): Schedule? = (schedule ?: synchronized(this) {
        schedule ?: runCatching<Schedule?> { Schedule.load(context.assets.open("gtfs.json")) }.also { schedule = it }
    }).getOrNull()

    /**
     * The GTFS trip named `trip` on the service day of a ride that started at `startedUnix`: its
     * stations and when it is scheduled to leave each (Unix s), in travel order; null if there
     * is none.
     */
    fun departures(context: Context, trip: Int, startedUnix: Double): List<Belief.Scheduled>? {
        val schedule = schedule(context) ?: return null
        val model = get(context).getOrNull() ?: return null
        val (stops, departures) = schedule.trip(trip.toString(), startedUnix, model) ?: return null
        return stops.zip(departures) { s, t -> Belief.Scheduled(model.track.stations[s], t) }
    }
}

/**
 * Inference alongside a recording in progress (ios/TrainRecorder/Inference/Drivers.swift's
 * LiveInference). The sensor callbacks only append to buffers under a lock; once a second a
 * low-priority thread drains them, runs the model for whatever seconds are complete, and
 * publishes the newest belief.
 *
 * `deviceMotion`: whether [deviceMotion] will be called ([MotionCapture.deviceMotion]): the
 * model waits for it when it will.
 */
class LiveInference(
    context: Context,
    private val store: InferenceStore,
    private val t0: Double,
    startedUnix: Double,
    deviceMotion: Boolean,
) {
    private val dial = store.dial
    private val lock = Any()
    private var engine: InferenceEngine? = null
    private var executor: ScheduledExecutorService? = null
    private val main = Handler(Looper.getMainLooper())

    private class Chunk(val t: Double?, val x: FloatArray)
    private class Fused(val t: Double, val q: Quat, val rate: Vec3, val gravity: Vec3, val accuracy: Int)
    private var audio = ArrayList<Chunk>()
    private var accel = ArrayList<Pair<Double, Vec3>>()
    private var gyro = ArrayList<Pair<Double, Vec3>>()
    private var fused = ArrayList<Fused>()
    private var badAudio = false

    init {
        store.reset()
        SharedModel.get(context)
            .onSuccess {
                val timetable = Schedule.timetable(SharedModel.schedule(context), startedUnix, it)
                engine = InferenceEngine(it, deviceMotion = deviceMotion, timetable = timetable)
            }
            .onFailure { store.message = "No model: ${it.message}" }
        if (engine != null) {
            executor = Executors.newSingleThreadScheduledExecutor { r ->
                Thread({ Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND); r.run() }, "inference")
            }.also { it.scheduleWithFixedDelay({ pump() }, 1, 1, TimeUnit.SECONDS) }
        }
    }

    /** What the model believed at the end of a recording, and what to save of it. */
    class FinalSnapshot(
        val belief: Belief?,
        val trajectory: InferenceEngine.Trajectory?,
        val stats: InferenceEngine.SufficientStats?,
    )

    fun stop() {
        executor?.shutdownNow()
        executor = null
    }

    /**
     * Stops the timer, drains the samples still buffered, and computes the final smoothed
     * 0.5 Hz trajectory and exact Layer 1 sufficient statistics on the inference thread
     * (smoothing an hour takes a second or so: not on the main thread).
     */
    suspend fun finish(): FinalSnapshot {
        val executor = executor ?: return FinalSnapshot(null, null, null)
        // (a pump already running finishes first: the executor runs one thing at a time)
        val snapshot = CompletableDeferred<FinalSnapshot>()
        try {
            executor.execute {
                snapshot.complete(
                    try {
                        finalSnapshot()
                    } catch (e: Exception) {
                        main.post { store.message = "The model stopped: ${e.message}" }
                        FinalSnapshot(null, null, null)
                    },
                )
            }
        } catch (_: RejectedExecutionException) {  // the model stopped on its own (pump)
            return FinalSnapshot(null, null, null)
        }
        return try {
            snapshot.await()
        } finally {
            stop()
        }
    }

    /** On the inference thread. */
    private fun finalSnapshot(): FinalSnapshot {
        val engine = engine ?: return FinalSnapshot(null, null, null)
        val (beliefs, _) = drain()
        return FinalSnapshot(beliefs.lastOrNull(), engine.smoothedTrajectory(), engine.sufficientStats())
    }

    // MARK: from the capture threads

    fun audio(x: FloatArray, count: Int, uptime: Double?, sampleRate: Int = AudioCapture.SAMPLE_RATE) {
        if (sampleRate != 48000) { synchronized(lock) { badAudio = true }; return }
        val copy = x.copyOf(count)
        synchronized(lock) { audio.add(Chunk(uptime?.let { it - t0 }, copy)) }
    }

    fun accel(t: Double, x: Double, y: Double, z: Double) {
        dial.addAccel(t - t0, Vec3(x, y, z))
        synchronized(lock) { accel.add(t - t0 to Vec3(x, y, z)) }
    }

    fun gyro(t: Double, x: Double, y: Double, z: Double) = synchronized(lock) { gyro.add(t - t0 to Vec3(x, y, z)); Unit }

    /**
     * One sample of the fused device motion, as device_motion.csv.gz has it: attitude, the
     * rotation rate with the gyro's bias out, gravity, and the magnetometer's accuracy.
     */
    fun deviceMotion(t: Double, attitude: Quat, rotationRate: Vec3, gravity: Vec3, magAccuracy: Int) {
        dial.addRate(t - t0, rotationRate)
        synchronized(lock) { fused.add(Fused(t - t0, attitude, rotationRate, gravity, magAccuracy)) }
    }

    // MARK: on the inference thread

    /** Feeds the engine what's buffered, and runs it: the beliefs, and whether the audio was unusable. */
    private fun drain(): Pair<List<Belief>, Boolean> {
        val engine = engine ?: return emptyList<Belief>() to false
        val a: List<Chunk>; val ac: List<Pair<Double, Vec3>>; val gy: List<Pair<Double, Vec3>>
        val fu: List<Fused>; val bad: Boolean
        synchronized(lock) {
            a = audio; ac = accel; gy = gyro; fu = fused; bad = badAudio
            audio = ArrayList(); accel = ArrayList(); gyro = ArrayList(); fused = ArrayList()
        }
        val f = engine.features
        for (chunk in a) f.addAudio48k(chunk.x, 0, chunk.x.size, chunk.t)
        for (s in ac) f.addAccel(s.first, s.second)
        for (s in gy) f.addGyro(s.first, s.second)
        for (s in fu) f.addDeviceMotion(s.t, s.q, s.rate, s.gravity, s.accuracy)
        return engine.process() to bad
    }

    private fun pump() {
        if (engine == null) return
        try {
            val (beliefs, bad) = drain()
            if (beliefs.isNotEmpty() || bad) {
                main.post {
                    store.publish(beliefs)
                    if (bad) store.message = "Inference needs 48 kHz audio from the phone's own microphone."
                }
            }
        } catch (e: Exception) {
            main.post { store.message = "The model stopped: ${e.message}" }
            stop()
        }
    }
}
