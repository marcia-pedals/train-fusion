package io.github.danielkarp.trainfusion.core.inference

import io.github.danielkarp.trainfusion.core.recording.GzipCsv
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.io.Closeable
import java.io.File
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** A recording's audio as 48 kHz mono floats, frame 0 first (priming already dropped, by the file's edit list). */
interface AudioReader : Closeable {
    val sampleRate: Int

    /** Up to `frames` frames into `buf`; 0 at the end. */
    fun read(buf: FloatArray, frames: Int): Int
}

/**
 * What the replay loop reads as it goes, so that pausing, changing speed and skipping
 * take effect straight away.
 */
class ReplayControl {
    enum class Command { NEXT_STOP, PREVIOUS_STOP, RESTART }

    @Volatile var paused = false

    /** Recording seconds per second; null = as fast as it goes. */
    @Volatile var speed: Double? = 16.0

    private var command: Command? = null

    @Synchronized fun send(c: Command) { command = c }
    val hasCommand: Boolean @Synchronized get() = command != null
    @Synchronized fun takeCommand(): Command? = command.also { command = null }
}

/** Plays an existing recording through the engine (ios/TrainRecorder/Inference/Drivers.swift, `Replay`). */
object Replay {
    class Failure(message: String) : Exception(message)

    data class Update(
        val beliefs: List<Belief>,
        val second: Int,
        val restarted: Boolean = false,  // the beliefs start over from the beginning of the recording
        val atEnd: Boolean = false,
    )

    private sealed interface Target {
        data class Stops(val k: Int) : Target
        data class Second(val t: Int) : Target
    }

    /** The clock [LiveDial.play] and [LiveDial.shown] are given, s. */
    fun clock(): Double = System.nanoTime() / 1e9

    /** Whether the recording in `dir` is the generated sample ride (its meta.json says so). */
    fun isSample(dir: File): Boolean = try {
        (Json.parseToJsonElement(File(dir, "meta.json").readText()).jsonObject["sample"] as? JsonPrimitive)?.content == "true"
    } catch (_: Exception) {
        false
    }

    /** What to replay `dir` from: the sample ride's generator, or the recording's files (audio opened with `openAudio`). */
    fun source(dir: File, model: Model, openAudio: (File) -> AudioReader): ReplaySource =
        if (isSample(dir)) SampleRide(model) else FileSource(dir, openAudio)

    /**
     * Runs until cancelled: plays to the end at the control's speed, obeys its commands,
     * and at the end waits for more. The model only runs forwards, so going back means
     * starting over and running flat out to the place (a whole ride takes a few seconds).
     * `options`: [InferenceEngine.Options.causal] and [InferenceEngine.Options.exact] leave out
     * what the pipeline has differently, to compare (app/compare.py). `schedule`: the
     * timetable the app was built with (gtfs.json). `dial`: fed the samples as they are
     * replayed, and told when each second is shown. `onEngine`: told each engine it makes (one
     * per pass).
     */
    suspend fun run(
        source: ReplaySource,
        model: Model,
        control: ReplayControl,
        options: InferenceEngine.Options = InferenceEngine.Options(),
        schedule: Schedule? = null,
        dump: ReplayDump? = null,
        dial: LiveDial? = null,
        onEngine: (InferenceEngine) -> Unit = {},
        report: suspend (Update) -> Unit,
    ) {
        try {
            val duration = source.duration
            fun makeEngine(): InferenceEngine {
                val engine = InferenceEngine(
                    model, options, source.deviceMotion, Schedule.timetable(schedule, source.startedUnix, model),
                )
                dump?.attach(engine)
                onEngine(engine)
                if (dial != null) {
                    engine.features.onAccel = { t, a -> dial.addAccel(t, a) }
                    engine.features.onRotationRate = { t, w -> dial.addRate(t, w) }
                }
                return engine
            }

            var engine = makeEngine()
            var second = 0
            val unsent = ArrayList<Belief>()
            var restarted = false
            var stops = 0  // heard so far in this pass
            val stopTimes = ArrayList<Int>()  // when each was heard, over all passes
            var target: Target? = null  // running flat out towards this

            fun restart() {
                engine = makeEngine()
                dial?.reset()
                source.rewind()
                second = 0; stops = 0
                unsent.clear()
                restarted = true
            }

            while (true) {
                currentCoroutineContext().ensureActive()
                when (control.takeCommand()) {
                    ReplayControl.Command.NEXT_STOP -> target = Target.Stops(stops + 1)
                    ReplayControl.Command.PREVIOUS_STOP -> {
                        val t = stopTimes.lastOrNull { it < second - 5 } ?: 0
                        restart()
                        target = Target.Second(t)
                    }
                    ReplayControl.Command.RESTART -> { restart(); target = null }
                    null -> {}
                }
                if (second >= duration) {  // the end: say so, and wait for a command
                    target = null
                    dump?.flush()  // (all of it on disk, for whoever pulls it off the phone now)
                    report(Update(unsent.toList(), second, restarted, atEnd = true))
                    unsent.clear(); restarted = false
                    while (!control.hasCommand) {
                        currentCoroutineContext().ensureActive()
                        delay(100)
                    }
                    continue
                }
                val tick = clock()
                source.feed(second, engine.features)
                // the dial shows this second's samples over the time the second is given
                dial?.play(second.toDouble(), (second + 1).toDouble(), tick, if (target == null) control.speed else null)
                second += 1

                while (true) {
                    val b = engine.processNext() ?: break
                    unsent.add(b)
                    if (b.stops > stops) {
                        stops = b.stops
                        if (b.second > (stopTimes.lastOrNull() ?: -1)) stopTimes.add(b.second)
                    }
                    dump?.write(b, engine)
                }
                val arrived = when (val t = target) {
                    is Target.Stops -> stops >= t.k
                    is Target.Second -> second >= t.t
                    null -> false
                }
                if (arrived) target = null
                val speed = control.speed
                // the screen needs no more than a few updates a second, however fast this runs
                if (arrived || (target == null && speed != null) || second % 20 == 0) {
                    report(Update(unsent.toList(), second, restarted))
                    unsent.clear(); restarted = false
                }
                if (target == null) {
                    if (speed != null) {
                        val waitMs = ((1 / speed - (clock() - tick)) * 1000).toLong()
                        if (waitMs > 0) delay(waitMs)
                    }
                    while (control.paused && !control.hasCommand) {
                        currentCoroutineContext().ensureActive()
                        delay(100)
                    }
                }
            }
        } finally {
            source.close()
            dump?.flush()
        }
    }
}

/** Where a replay's sensor streams come from: a recording's files, or the sample ride. */
interface ReplaySource : Closeable {
    /** Seconds. */
    val duration: Double

    /** Whether it feeds the OS's device motion (older recordings, and phones without a rotation-vector sensor, have none). */
    val deviceMotion: Boolean

    /** When it started (Unix s), which says which trains were running; null: not a real ride. */
    val startedUnix: Double?

    /** Feed one second of every stream (seconds are asked for in order from 0, and again from 0 after `rewind`). */
    fun feed(second: Int, f: FeatureExtractor)
    fun rewind()
    override fun close() {}
}

/**
 * A recording's files: its audio (opened with `openAudio`) and the sensors' .csv.gz.
 *
 * The audio is put on the recording's clock as the pipeline puts it
 * (phone-sensor-fusion/common/recording.py, audio_runs): audio_timing.csv.gz says when each
 * buffer was captured; buffers captured back to back make a run, placed at the median of
 * the times its buffers imply, and where capture stopped between runs there is silence.
 * (iOS shifts each run by the recording's encoder delay, because its decoder assumes one;
 * the decoders here honour the file's edit list, as the pipeline's ffmpeg does, so frame 0
 * is already the audio's frame 0.)
 */
class FileSource(dir: File, openAudio: (File) -> AudioReader) : ReplaySource {
    override val duration: Double
    override val deviceMotion: Boolean get() = fused.isNotEmpty()
    override val startedUnix: Double?
    private val t0: Double

    /** A run: the decoded file's frames [frame, end) go at `at` and on, in 48 kHz samples since `audioStart`; end null: to the end of the file. */
    private class Run(val frame: Long, val end: Long?, val at: Long)

    private val runs: List<Run>
    private val audioStart: Double  // recording time of the first sample fed
    private val audio: SeekableAudio
    private val chunk = FloatArray(48000)
    private val accel: DoubleArray
    private val gyro: DoubleArray
    private val fused: DoubleArray
    private var ia = 0
    private var ig = 0
    private var ifu = 0

    init {
        val meta = try {
            Json.parseToJsonElement(File(dir, "meta.json").readText()).jsonObject
        } catch (_: Exception) {
            null
        }
        val t0 = meta?.get("started_uptime_s")?.jsonPrimitive?.doubleOrNull
        val audioMeta = meta?.get("audio") as? JsonObject
        val segment = (audioMeta?.get("segments") as? JsonArray)?.firstOrNull() as? JsonObject
        val name = (segment?.get("file") as? JsonPrimitive)?.takeIf { it.isString }?.content
        val firstFrame = (segment?.get("first_frame_uptime_s") as? JsonPrimitive)?.doubleOrNull
        if (t0 == null || name == null || firstFrame == null) throw Replay.Failure("This recording's meta.json is incomplete.")
        this.t0 = t0
        startedUnix = unixMinusUptime(dir)?.let { it + t0 }
        duration = ((meta?.get("ended_uptime_s") as? JsonPrimitive)?.doubleOrNull ?: t0) - t0
        audio = SeekableAudio { openAudio(File(dir, name)) }
        // segment, frame, frames, uptime_s: the first segment's buffers
        val latency = (audioMeta?.get("input_latency_s") as? JsonPrimitive)?.doubleOrNull ?: 0.0
        class Row(val frame: Long, val implied: Double)  // each buffer's frame, and when it implies frame 0 was
        val rows = ArrayList<Row>()
        val timing = GzipCsv.read(File(dir, "audio_timing.csv.gz"), intArrayOf(0, 1, 3))
        var i = 0
        while (i < timing.size - 2) {
            if (timing[i] == 0.0) rows.add(Row(timing[i + 1].toLong(), timing[i + 2] - timing[i + 1] / 48000 - (t0 + latency)))
            i += 3
        }
        class Found(val frame: Long, val end: Long?, val t: Double)
        val found = ArrayList<Found>()
        var a = 0
        while (a < rows.size) {
            var b = a + 1
            while (b < rows.size && abs(rows[b].implied - rows[b - 1].implied) <= JUMP) b += 1
            val implied = DoubleArray(b - a) { rows[a + it].implied }.sortedArray()
            val c = implied.size
            val median = if (c % 2 == 1) implied[c / 2] else (implied[c / 2 - 1] + implied[c / 2]) / 2
            found.add(Found(rows[a].frame, if (b < rows.size) rows[b].frame else null, median + rows[a].frame / 48000.0))
            a = b
        }
        if (found.isEmpty()) found.add(Found(0, null, firstFrame - t0))  // (no timing: as one run)
        val first = found.minOf { it.t }
        audioStart = first
        runs = found.map { Run(it.frame, it.end, roundHalfAway((it.t - first) * 48000).toLong()) }
        accel = GzipCsv.read(File(dir, "accel.csv.gz"), intArrayOf(0, 1, 2, 3))
        gyro = GzipCsv.read(File(dir, "gyro.csv.gz"), intArrayOf(0, 1, 2, 3))
        // time; attitude x, y, z, w; rotation rate; gravity; the magnetometer's accuracy
        fused = GzipCsv.read(File(dir, "device_motion.csv.gz"), intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17))
    }

    override fun rewind() {
        ia = 0; ig = 0; ifu = 0
    }

    /** A run's end, as far as is known: the file's length bounds it once the end has been read. */
    private fun end(r: Run): Long? {
        val length = audio.length
        return when {
            r.end == null -> length
            length == null -> r.end
            else -> min(r.end, length)
        }
    }

    override fun feed(second: Int, f: FeatureExtractor) {
        // the 48000 samples from 48000 * second on: silence, then each run's part of them
        // (a later run over an earlier one where their times overlap)
        val lo = 48000L * second
        chunk.fill(0f)
        for (r in runs) {
            val from = max(r.at, lo)
            val to = min(end(r)?.let { r.at + (it - r.frame) } ?: Long.MAX_VALUE, lo + 48000)
            if (to <= from) continue
            audio.read(r.frame + (from - r.at), (to - from).toInt(), chunk, (from - lo).toInt())
        }
        // (the file's length, if this second read to its end, now bounds the runs)
        val reach = runs.maxOfOrNull { r -> end(r)?.let { r.at + it - r.frame } ?: Long.MAX_VALUE } ?: 0
        val count = min(48000L, reach - lo).toInt()
        if (count > 0) f.addAudio48k(chunk, 0, count, if (second == 0) audioStart else null)
        val until = t0 + second + 1
        while (ia < accel.size / 4 && accel[4 * ia] < until) {
            f.addAccel(accel[4 * ia] - t0, Vec3(accel[4 * ia + 1], accel[4 * ia + 2], accel[4 * ia + 3])); ia += 1
        }
        while (ig < gyro.size / 4 && gyro[4 * ig] < until) {
            f.addGyro(gyro[4 * ig] - t0, Vec3(gyro[4 * ig + 1], gyro[4 * ig + 2], gyro[4 * ig + 3])); ig += 1
        }
        val w = FUSED_COLUMNS
        while (ifu < fused.size / w && fused[w * ifu] < until) {
            val r = w * ifu
            f.addDeviceMotion(
                fused[r] - t0, Quat(fused[r + 1], fused[r + 2], fused[r + 3], fused[r + 4]),
                Vec3(fused[r + 5], fused[r + 6], fused[r + 7]), Vec3(fused[r + 8], fused[r + 9], fused[r + 10]),
                roundHalfAway(fused[r + 11]).toInt(),
            )
            ifu += 1
        }
    }

    override fun close() = audio.close()

    companion object {
        private const val JUMP = 0.005  // s: buffers whose timing disagrees by more than this are a new run
        private const val FUSED_COLUMNS = 12

        /**
         * Unix time less uptime, from clock.csv: the NTP exchange with the shortest round trip,
         * or the phone's own clock if there was none (common/recording.py, unix_minus_uptime).
         */
        fun unixMinusUptime(dir: File): Double? {
            val text = try { File(dir, "clock.csv").readText() } catch (_: Exception) { return null }
            // uptime_s, unix_s, ntp_offset_s, ntp_round_trip_s
            val rows = text.lines().filter { it.isNotEmpty() }.drop(1).map { line -> line.split(",").map { it.toDoubleOrNull() } }
            rows.filter { it.size >= 4 && it[2] != null && it[3] != null }.minByOrNull { it[3]!! }?.let { best ->
                return best[1]!! + best[2]!! - best[0]!!
            }
            val first = rows.firstOrNull() ?: return null
            if (first.size < 2) return null
            val up = first[0] ?: return null
            val unix = first[1] ?: return null
            return unix - up
        }
    }
}

/**
 * Random access to a decoder that only reads forwards: the last few seconds decoded are
 * kept, so reading a little way back (where two runs of a recording's audio overlap) costs
 * nothing; further back, the file is decoded again from the start.
 */
private class SeekableAudio(private val open: () -> AudioReader) : Closeable {
    private var reader = open().also { checkRate(it) }
    private var pos = 0L  // frames decoded so far
    private val window = FloatArray(WINDOW)  // the latest frames decoded: frame k at k % WINDOW
    private val buf = FloatArray(4800)
    private var ended = false

    /** The file's length in frames, once its end has been read. */
    var length: Long? = null
        private set

    private companion object {
        const val WINDOW = 10 * 48000
    }

    private fun checkRate(r: AudioReader) {
        if (r.sampleRate != 48000) {
            r.close()
            throw Replay.Failure("Replay needs 48 kHz audio.")
        }
    }

    /** Frames [at, at + frames) into `out` from `offset`, as many as the file has. */
    fun read(at: Long, frames: Int, out: FloatArray, offset: Int) {
        if (at < pos - WINDOW) {  // too far back: from the start again
            reader.close()
            reader = open().also { checkRate(it) }
            pos = 0
            ended = false
        }
        val want = at + frames
        while (pos < want && !ended) {
            val k = reader.read(buf, buf.size)
            if (k <= 0) {
                ended = true
                length = pos
                break
            }
            for (i in 0 until k) window[((pos + i) % WINDOW).toInt()] = buf[i]
            pos += k
        }
        for (k in at until min(want, pos)) out[offset + (k - at).toInt()] = window[(k % WINDOW).toInt()]
    }

    override fun close() = reader.close()
}

/**
 * For checking the port (app/compare.py): what the engine made of a replay, as files.
 * <id>.jsonl: a line per second; <id>.tone.f32, <id>.accel.f32: every second's line spectra,
 * float32 (little-endian), one after the other (the pipeline is run on them).
 */
class ReplayDump(folder: File, id: String) : Closeable {
    private val out: OutputStream
    private val tone: OutputStream
    private val accel: OutputStream
    private var first = true
    private var instancesWritten = 0  // of the finished ones

    init {
        folder.mkdirs()
        out = File(folder, "$id.jsonl").outputStream().buffered()
        tone = File(folder, "$id.tone.f32").outputStream().buffered()
        accel = File(folder, "$id.accel.f32").outputStream().buffered()
    }

    /** Take down this engine's line spectra as it makes them. */
    fun attach(engine: InferenceEngine) {
        engine.spectra = { t, a ->
            t?.let { tone.write(bytes(it)) }
            a?.let { accel.write(bytes(it)) }
        }
    }

    private fun bytes(x: FloatArray): ByteArray {
        val b = ByteBuffer.allocate(4 * x.size).order(ByteOrder.LITTLE_ENDIAN)
        b.asFloatBuffer().put(x)
        return b.array()
    }

    /** One line: the belief the engine just gave, and the measurements behind it. */
    fun write(b: Belief, engine: InferenceEngine) {
        val f = engine.lastFrame ?: return
        val o = buildJsonObject {
            put("n", b.second); put("v", b.speedMean); put("v_sd", b.speedSd)
            put("mode", nums(b.modeP)); put("phone", b.phoneState)
            put("dist", b.distanceSinceStop); put("stops", b.stops)
            put("legs", buildJsonArray { b.legs.forEach { add(JsonPrimitive(it)) } })
            put("p_real", b.pReal?.let(::JsonPrimitive) ?: JsonNull)
            put("stations", buildJsonArray {
                b.stations.forEach { add(buildJsonObject { put("name", it.name); put("south", it.southbound); put("p", it.p) }) }
            })
            put("stop_log", buildJsonArray {
                b.stopLog.forEach {
                    add(buildJsonObject {
                        put("at", it.at); put("stood", it.stood)
                        put("opened", it.opened?.let(::JsonPrimitive) ?: JsonNull)
                        put("closed", it.closed?.let(::JsonPrimitive) ?: JsonNull)
                        put("station", it.station?.let(::JsonPrimitive) ?: JsonNull)
                    })
                }
            })
            put("open_chime", f.openChime); put("close_chime", f.closeChime); put("rumble_db", f.rumbleDb)
            put("vib_db", f.vibDb); put("gyro_rms", f.gyroRms)
            put("acc_mean", nums(f.accMean.x, f.accMean.y, f.accMean.z))
            put("acc_live", nums(f.accLive.x, f.accLive.y, f.accLive.z))
            put("live_q", nums(f.liveQ.x, f.liveQ.y, f.liveQ.z, f.liveQ.w))
            put("sway_cov", entries(f.swayCov))
            put("tone_spec", picks(f.toneSpec, 150, 300, 475, 700))
            fun ticks(x: (Frame.Tick) -> Float) = nums(DoubleArray(10) { x(f.ticks[it]).toDouble() })
            put("ticks", buildJsonObject {
                put("open_p1", ticks { it.openP1 }); put("open_p2", ticks { it.openP2 })
                put("close_p1", ticks { it.closeP1 }); put("close_p2", ticks { it.closeP2 }); put("close_fund", ticks { it.closeFund })
                put("rumble_db", ticks { it.rumbleDb }); put("vib_db", ticks { it.vibDb })
                put("sway_db_live", ticks { it.swayDb }); put("gyro_rms", ticks { it.gyroRms })
            })
            // the stop instances that may have changed: those finished since the last line, and the one going on
            val stops = engine.stopTimeline
            put("instances", buildJsonArray {
                for (e in stops.finished.drop(instancesWritten) + listOfNotNull(stops.current)) add(buildJsonObject {
                    put("id", e.instance.id); put("station", e.isStation); put("visible", e.isVisible)
                    put("start", e.instance.start); put("end", e.instance.end?.let(::JsonPrimitive) ?: JsonNull)
                    put("events", buildJsonArray {
                        e.instance.events.forEach { add(buildJsonArray { add(JsonPrimitive(it.kind.raw)); add(JsonPrimitive(it.t)) }) }
                    })
                })
            })
            instancesWritten = stops.finished.size
            b.standing?.let { s ->
                put("standing", buildJsonObject {
                    put("id", s.instance.id); put("station", s.station?.let(::JsonPrimitive) ?: JsonNull); put("p", s.confidence)
                })
            }
            // the settled belief (all measurements of its second) is for an earlier second
            // than the rest of the line; so are the accelerometer spectrum and the tracker's belief
            engine.lastSettled?.let { s ->
                put("settled", buildJsonObject { put("n", s.second); put("v", s.v); put("moving", s.moving) })
            }
            engine.lastTracked?.let { t ->
                put("tracked", buildJsonObject {
                    put("n", t.second); put("u", nums(t.u.x, t.u.y)); put("known", t.known)
                    put("yaw_cross", t.yawCross?.let(::JsonPrimitive) ?: JsonNull)
                })
            }
            engine.lastToneSteady?.let { put("tone_steady", picks(it, 150, 300, 475, 700)) }
            engine.lastAccelSpec?.let { late ->
                put("accel_n", late.second)
                put("accel_spec", picks(late.spec, 100, 250, 500))
                put("accel_steady", picks(late.steady, 100, 250, 500))
            }
            b.toneEvidence?.let { put("tone_ev", it) }
            b.wheelEvidence?.let { put("wheel_ev", it) }
            b.accelReading?.let { put("a_long", it) }
            b.trackPositionM?.let { put("s_mean", it) }
            b.trainPositionMean?.let { put("delta_mean", it) }
            put("pattern_p", buildJsonArray { b.patterns.forEach { add(JsonPrimitive(it.p)) } })
            put("trip", when (val t = b.trip) {
                is Belief.Trip.Named -> t.name
                Belief.Trip.Missing -> "(missing)"
                Belief.Trip.NotYetKnown -> "(not yet known)"
                Belief.Trip.UnknownPattern -> "(unknown pattern)"
                Belief.Trip.NoneFits -> "(none fits)"
            })
            if (first) put("patterns", buildJsonArray { b.patterns.forEach { add(JsonPrimitive(it.name)) } })
        }
        first = false
        out.write((o.toString() + "\n").toByteArray())
    }

    fun flush() {
        out.flush(); tone.flush(); accel.flush()
    }

    override fun close() {
        out.close(); tone.close(); accel.close()
    }

    /** xx, yy, zz, xy, xz, yz. */
    private fun entries(m: Mat3) = nums(doubleArrayOf(m.m[0], m.m[4], m.m[8], m.m[1], m.m[2], m.m[5]))
    private fun nums(a: DoubleArray) = buildJsonArray { a.forEach { add(JsonPrimitive(it)) } }
    private fun nums(x: Double, y: Double) = nums(doubleArrayOf(x, y))
    private fun nums(x: Double, y: Double, z: Double) = nums(doubleArrayOf(x, y, z))
    private fun nums(x: Double, y: Double, z: Double, w: Double) = nums(doubleArrayOf(x, y, z, w))
    private fun picks(a: FloatArray, vararg at: Int) = buildJsonArray { at.forEach { add(JsonPrimitive(a[it])) } }
}
