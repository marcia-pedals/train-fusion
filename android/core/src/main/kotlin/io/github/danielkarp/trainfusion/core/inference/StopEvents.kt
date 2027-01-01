package io.github.danielkarp.trainfusion.core.inference

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.put
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * A stop as it unfolds: when the wheels stopped and started, and the doors' chimes, each to
 * about 0.1 s (docs/stop-timeline.md). What the stop widget draws. Times are seconds into the
 * recording (in a `Ride`, Unix s). A port of ios/TrainRecorder/Inference/StopEvents.swift, as
 * is the rest of this file.
 */
@Serializable
data class StopInstance(
    val id: Int,
    val start: Double,  // the wheels stopping; if that wasn't seen, the first thing that was
    val end: Double? = null,  // the wheels starting for good; null while the train is still there
    val events: List<Event> = emptyList(),  // in order
) {
    @Serializable
    enum class Kind(val raw: String) {
        @SerialName("wheel_stop") WHEEL_STOP("wheel_stop"),
        @SerialName("open_start") OPEN_START("open_start"),
        @SerialName("open_end") OPEN_END("open_end"),
        @SerialName("close_start") CLOSE_START("close_start"),
        @SerialName("close_end") CLOSE_END("close_end"),
        @SerialName("wheel_start") WHEEL_START("wheel_start");

        /** A door chime starting. */
        val isChime: Boolean get() = this == OPEN_START || this == CLOSE_START
    }

    @Serializable data class Event(val kind: Kind, val t: Double)

    /** When the doors last began to close. */
    val lastClose: Double? get() = events.lastOrNull { it.kind == Kind.CLOSE_START }?.t

    /** With its times moved by `seconds`. */
    fun shifted(seconds: Double) =
        StopInstance(id, start + seconds, end?.let { it + seconds }, events.map { Event(it.kind, it.t + seconds) })

    /** As meta.json has it (docs/recorder.md), its times uptimes. */
    fun meta(): JsonObject = buildJsonObject {
        put("started_uptime_s", start)
        put("ended_uptime_s", end?.let(::JsonPrimitive) ?: JsonNull)
        put("events", buildJsonArray {
            events.forEach { add(buildJsonObject { put("kind", it.kind.raw); put("uptime_s", it.t) }) }
        })
    }

    companion object {
        fun from(meta: JsonObject): StopInstance? {
            fun JsonObject.num(key: String) = (this[key] as? JsonPrimitive)?.doubleOrNull
            val start = meta.num("started_uptime_s") ?: return null
            val events = (meta["events"] as? JsonArray).orEmpty().mapNotNull { e ->
                val o = e as? JsonObject ?: return@mapNotNull null
                val name = (o["kind"] as? JsonPrimitive)?.contentOrNull
                val kind = Kind.entries.firstOrNull { it.raw == name } ?: return@mapNotNull null
                o.num("uptime_s")?.let { Event(kind, it) }
            }
            return StopInstance(0, start, meta.num("ended_uptime_s"), events)
        }
    }
}

/**
 * The 10 Hz stop-event HMM (phone-sensor-fusion/model/stop_events.py): a strictly causal
 * forward filter over the phases of a stop, and each tick the posterior of the last 2 s again
 * given everything up to now (model/stop_timeline.py, RollingSmoother).
 */
class StopEventFilter(model: Model) {
    /** What the 1 Hz model believed at the end of the second before a tick's. */
    data class Context(
        val gravity: Vec3? = null,  // g, in the gyro frame; null: that frame can't be used yet
        val gravityVar: Double = 0.0,  // along the track, (m/s^2)^2
        val forward: Vec3? = null,  // the direction of travel in the gyro frame; null: not known
        val pFast: Double = 0.0, val pChimeFast: Double = 0.0, val pStopped: Double = 0.0,
        val rumbleOffset: Double? = null,
    )

    private val p = model.stop_events
    private val g = model.along.getValue("G")
    private val restingMax = model.phone.resting_max
    private val heldMax = model.phone.held_max
    private val accelSdPerRad = model.along.getValue("ACCEL_SD_PER_RAD_S")
    private val calmTurning = model.along.getValue("CALM_TURNING")
    private val startVar = model.along.getValue("ZERO_START_SD").let { it * it }
    private val n = p.prior.size
    private val lag = p.constants.SETTLE_LAG_TICKS.toInt()
    private val from = IntArray(p.transitions.size) { p.transitions[it][0].toInt() }
    private val to = IntArray(p.transitions.size) { p.transitions[it][1].toInt() }
    private val prob = DoubleArray(p.transitions.size) { p.transitions[it][2] }

    /** The latest tick taken in. */
    var tick = -1
        private set
    private val alphas = ArrayList<DoubleArray>()  // the latest lag + 1 ticks'
    private val bs = ArrayList<DoubleArray>()
    private val recentAccel = ArrayList<Double?>()  // along the track, the latest 7 ticks

    /**
     * Take in the next tick. Returns P(mode) (Belief.modeP's order) for the last ticks up to
     * it, at most `lag` + 1 of them, as they are believed now.
     */
    fun step(f: Frame.Tick, c: Context): List<DoubleArray> {
        tick += 1
        val lb = emissions(f, c)
        val top = lb.max()
        val b = DoubleArray(n) { exp(lb[it] - top) }
        val before = alphas.lastOrNull()
        val a = if (before == null) p.prior.copyOf() else DoubleArray(n).also {
            for (e in from.indices) it[to[e]] += before[from[e]] * prob[e]
        }
        for (s in 0 until n) a[s] *= b[s]
        alphas.add(normalised(a))
        bs.add(b)
        if (alphas.size > lag + 1) { alphas.removeAt(0); bs.removeAt(0) }

        val m = alphas.size
        val out = ArrayList<DoubleArray>(m)
        out.add(modes(alphas[m - 1]))
        var beta = DoubleArray(n) { 1.0 }
        for (i in m - 2 downTo 0) {
            val prev = DoubleArray(n)
            for (e in from.indices) prev[from[e]] += prob[e] * bs[i + 1][to[e]] * beta[to[e]]
            beta = normalised(prev)
            out.add(modes(normalised(DoubleArray(n) { alphas[i][it] * beta[it] })))
        }
        out.reverse()
        return out
    }

    private fun normalised(x: DoubleArray): DoubleArray {
        val total = x.sum()
        return if (total > 0) DoubleArray(x.size) { x[it] / total } else DoubleArray(x.size) { 1.0 / x.size }
    }

    private fun modes(post: DoubleArray): DoubleArray {
        val out = DoubleArray(6)
        for (s in 0 until n) out[p.mode[s]] += post[s]
        return out
    }

    /** np.digitize: how many of the edges x has reached. */
    private fun bin(x: Float, edges: DoubleArray): Int = edges.count { x.toDouble() >= it }

    private fun logAddExp(a: Double, b: Double): Double {
        val hi = max(a, b)
        return hi + ln(1 + exp(min(a, b) - hi))
    }

    /** Log-likelihoods per state (stop_events.py, log_emissions). */
    private fun emissions(f: Frame.Tick, c: Context): DoubleArray {
        val k = p.constants
        val lb = DoubleArray(n)

        // the chimes
        val open = k.W_OPEN_CHIME * p.open_llr[bin(f.openP1, p.open_edges[0])][bin(f.openP2, p.open_edges[1])]
        for (s in p.open_chime) lb[s] += open
        val close = k.W_CLOSE_CHIME *
            p.close_llr[bin(f.closeP1, p.close_edges[0])][bin(f.closeP2, p.close_edges[1])][bin(f.closeFund, p.close_edges[2])]
        for (s in p.close_chime) lb[s] += close
        for (s in p.close_gap) lb[s] -= 0.05

        // the acceleration along the track, and its latest change; before the direction of
        // travel is known, the size of the horizontal acceleration
        val turning = 10.0.pow(f.gyroRms.toDouble())
        val turnVar = (accelSdPerRad * turning) * (accelSdPerRad * turning)
        var along: Double? = null
        var level: Double? = null
        val gravityVar = if (c.gravity == null) startVar else c.gravityVar
        if (c.gravity != null) {
            val d = (f.acc - c.gravity) * g
            if (c.forward != null) {
                along = -(d dot c.forward)
            } else if (gravityVar < 0.35 * 0.35) {
                val up = c.gravity / max(c.gravity.length, 1e-9)
                level = (d - up * (d dot up)).length
            }
        }
        recentAccel.add(along)
        if (recentAccel.size > 7) recentAccel.removeAt(0)
        fun add(q: Model.StopEvents.Gauss, x: Double, extra: Double, weight: Double) {
            val outlier = k.ACCEL_OUTLIER_SD * k.ACCEL_OUTLIER_SD
            val lpOut = -0.5 * x * x / outlier - 0.5 * ln(outlier) + ln(k.ACCEL_OUTLIER_EPS)
            val ll = DoubleArray(q.mu.size) {
                val v = q.sd[it] * q.sd[it] + extra
                weight * logAddExp(-0.5 * (x - q.mu[it]) * (x - q.mu[it]) / v - 0.5 * ln(v) + ln(1 - k.ACCEL_OUTLIER_EPS), lpOut)
            }
            for (s in 0 until n) lb[s] += ll[p.accel_group[s]]
        }
        if (turning < k.ACCEL_TURN_GATE) {
            if (along != null) {
                add(p.accel, along, gravityVar + turnVar, k.W_ACCEL)
                // the last two ticks' mean less that of the four from six ago
                if (recentAccel.size == 7 && turning < calmTurning) {
                    val now = listOfNotNull(recentAccel[5], recentAccel[6])
                    val before = listOfNotNull(recentAccel[0], recentAccel[1], recentAccel[2], recentAccel[3])
                    if (now.size == 2 && before.size == 4) add(p.da, now.sum() / 2 - before.sum() / 4, 1.5 * turnVar, k.W_DA)
                }
            } else if (level != null) {
                add(p.hmag, level, gravityVar + turnVar, k.W_HMAG)
            }
        }

        // the vibration, sway and rumble levels
        fun addLevel(q: Model.StopEvents.Gauss, x: Double, weight: Double) {
            val ll = DoubleArray(q.mu.size) {
                val z = (x - q.mu[it]) / q.sd[it]
                weight * ln((1 - k.LEVEL_OUTLIER_EPS) * exp(-0.5 * z * z) + k.LEVEL_OUTLIER_EPS * k.LEVEL_OUTLIER_FLOOR)
            }
            for (s in 0 until n) lb[s] += ll[p.level_group[s]]
        }
        val gyro = f.gyroRms.toDouble()
        if (gyro < restingMax) {
            addLevel(p.vib, f.vibDb.toDouble(), k.W_VIB)
            addLevel(p.sway_rest, f.swayDb.toDouble(), k.W_SWAY)
        } else if (gyro < heldMax) {
            addLevel(p.sway_held, f.swayDb.toDouble(), k.W_SWAY)
        }
        if (c.rumbleOffset != null) addLevel(p.rumble, f.rumbleDb - c.rumbleOffset, k.W_RUMBLE)

        // the 1 Hz model's speed
        fun penalise(states: IntArray, x: Double, weight: Double) {
            val by = weight * ln(1 - min(max(x, 0.0), 0.999))
            for (s in states) lb[s] += by
        }
        penalise(p.fast_vetoed, c.pFast, k.W_FAST_VETO)
        penalise(p.chime_fast_vetoed, c.pChimeFast, k.W_CHIME_FAST)
        penalise(p.stop_penalized, c.pStopped, k.W_STOP_CTX)
        return lb
    }
}

/**
 * The stop instances of a ride, from the filter's beliefs as they come (the state machine of
 * phone-sensor-fusion/model/stop_timeline.py, simulate_timeline). Every tick the events of the
 * last 2 s are made again from what is believed of them now; older ones are final.
 */
class StopTimeline(model: Model) {
    /** A station the train may be standing at, and how likely that is. */
    data class Place(val station: String, val southbound: Boolean, val p: Double)

    /** An instance as it is now, and whether it is a stop at a station. */
    class Entry(
        val instance: StopInstance,
        val isStation: Boolean,
        val isVisible: Boolean,  // false: too short so far to say it is a stop at all
        val place: Place?,
    )

    private class Found(val tick: Int, val event: StopInstance.Event)
    private enum class State { PENDING, ACTIVE, LEFT }

    private class Working(
        val id: Int,
        var state: State,
        val from: Int,  // the first tick whose events are its
        val opened: Double,  // when it was opened
        val settled: ArrayList<Found>,
    ) {
        var metres = 0.0  // since the wheels started
        var topSpeed = 0.0
        var fastTicks = 0
        var seenSlow = false
        /** At a station, not held somewhere else: decided while the train stands there. */
        var isStation = false
        var place: Place? = null
    }

    companion object {
        private const val DT = 0.1
        private const val ENTER = 0.65
        private const val EXIT = 0.35
        /** How long a stop is still shown once the train has left it, s. */
        private const val SHOWN_AFTER = 10.0

        /** The likeliest mode, of those from `from` on. */
        private fun likeliest(p: DoubleArray, from: Int = 0): Int {
            var best = from
            for (i in from until p.size) if (p[best] < p[i]) best = i
            return best
        }
    }

    private val c = model.stop_events.constants
    private val lag = c.SETTLE_LAG_TICKS.toInt()
    private val lookback = c.LOOKBACK.toInt()

    private val _finished = ArrayList<Entry>()
    val finished: List<Entry> get() = _finished  // oldest first
    private var working: Working? = null
    private var live = emptyList<Found>()  // of the last 2 s, as believed now
    private val settled = ArrayList<Found>()  // older, not in a finished instance
    private var consumed = -1  // the last tick whose events an earlier instance had
    private var nextID = 1

    private var mode = 0  // at the last settled tick
    private var lastSettled = 0
    private val rows = ArrayList<DoubleArray>()  // P(mode) of the last settled ticks, up to `lastSettled`

    /** The instance going on (or just left, and maybe not for good), if there is one. */
    val current: Entry? get() = working?.let { entry(it, null) }

    /** The stop at a station to show at time t: the one the train stands at, or has just left. */
    fun shown(t: Double): Entry? {
        val w = working
        if (w != null && w.state == State.ACTIVE && w.isStation) return current
        val last = (if (w?.state == State.LEFT) current else _finished.lastOrNull()) ?: return null
        val end = last.instance.end ?: return null
        return if (last.isStation && t - end < SHOWN_AFTER) last else null
    }

    /**
     * What the localiser has to say about where the train stands: `served`, P(within
     * STATION_TOL_M of a station the train calls at); `near`, P(within STATION_CHIME_MAX_M of
     * any), or null while it doesn't know where it is; and the likeliest station there.
     */
    fun locate(served: Double, near: Double?, place: Place?) {
        val w = working ?: return
        if (w.state == State.LEFT) return
        val chime = events(w).any { it.event.kind.isChime }
        w.isStation = served >= c.STATION_P_MIN || (chime && (near ?: 1.0) >= 0.5)
        w.place = place
    }

    /**
     * Take in tick `now`. tail: P(mode) of the last ticks up to it (StopEventFilter.step);
     * speed: m/s, and served: as in [locate], both a second ago.
     */
    fun step(now: Int, tail: List<DoubleArray>, speed: Double, served: Double) {
        // 1. settle the tick that is now `lag` old
        val rest = tail.subList(1, tail.size)
        if (now <= lag) {
            rows.clear()
            rows.add(tail[0])
            mode = likeliest(tail[0])
        } else {
            rows.add(tail[0])
            lastSettled += 1
            val window = rows.takeLast(lookback + 1)
            val (found, next) = transitions(window, window.size - 1, lastSettled - window.size + 1, mode)
            mode = next
            settled += found
            working?.let { w -> w.settled += found.filter { it.tick >= w.from } }
            if (rows.size > lookback + 1) rows.removeAt(0)
        }
        if (now == 0) return
        // 2. the events since, as believed now
        val before = rows.takeLast(lookback)
        live = transitions(before + rest, before.size, lastSettled - before.size + 1, mode).first

        val t = (now + 1) * DT
        if (advance(now, t, likeliest(rest.lastOrNull() ?: rows.last()), speed, served)) openNext(t, served)
    }

    // MARK: the events

    /**
     * Changes of mode with hysteresis, each timed where its probability crossed a half, and the
     * mode after them. rows[i] is tick offset + i.
     */
    private fun transitions(rows: List<DoubleArray>, from: Int, offset: Int, start: Int): Pair<List<Found>, Int> {
        val out = ArrayList<Found>()
        var mode = start
        fun change(next: Int, j: Int, p: (Int) -> Double) {
            var at = j.toDouble()
            for (i in j downTo max(1, j - lookback)) {
                if (p(i - 1) < 0.5 && p(i) >= 0.5) {
                    at = i - 0.5 + (0.5 - p(i - 1)) / max(p(i) - p(i - 1), 1e-9)
                    break
                }
            }
            val t = (at + offset) * DT
            fun add(k: StopInstance.Kind) { out.add(Found(offset + j, StopInstance.Event(k, t))) }
            if (mode == 0) add(StopInstance.Kind.WHEEL_STOP) else if (next == 0) add(StopInstance.Kind.WHEEL_START)
            if (next == 2) add(StopInstance.Kind.OPEN_START) else if (mode == 2) add(StopInstance.Kind.OPEN_END)
            if (next == 4) add(StopInstance.Kind.CLOSE_START) else if (mode == 4) add(StopInstance.Kind.CLOSE_END)
            mode = next
        }
        for (j in from until rows.size) {
            val p = rows[j]
            if (p[mode] > EXIT) continue
            if (mode == 0 && 1 - p[0] >= ENTER) {
                change(likeliest(p, 1), j) { 1 - rows[it][0] }
                continue
            }
            val next = likeliest(p)
            if (next != mode && p[next] >= ENTER) change(next, j) { rows[it][next] }
        }
        return out to mode
    }

    // MARK: the instances

    private fun events(w: Working): List<Found> = w.settled + live.filter { it.tick >= w.from }

    /** The last tick of the wheels starting, and of anything a standing train does (-1: none). */
    private fun lastTicks(e: List<Found>): Pair<Int, Int> =
        (e.lastOrNull { it.event.kind == StopInstance.Kind.WHEEL_START }?.tick ?: -1) to
            (e.lastOrNull { it.event.kind != StopInstance.Kind.WHEEL_START }?.tick ?: -1)

    /** Move the instance going on along. Returns whether to look for the next one. */
    private fun advance(now: Int, t: Double, modeNow: Int, speed: Double, served: Double): Boolean {
        val w = working ?: return true
        val all = events(w)
        if (all.isEmpty()) {  // on second thoughts, nothing happened
            working = null
            return false
        }
        val chime = all.any { it.event.kind.isChime }
        val (left, stood) = lastTicks(all)
        val departed = left >= 0 && left >= stood

        if (w.state == State.PENDING) {
            if (departed && !chime) {  // too short to be a stop
                consumed = max(consumed, left)
                working = null
                return false
            }
            val start = (all.firstOrNull { it.event.kind == StopInstance.Kind.WHEEL_STOP } ?: all[0]).event.t
            if (chime || served >= c.STATION_P_MIN || t - start >= c.HOLD_CONFIRM_S) w.state = State.ACTIVE
        }
        when (w.state) {
            State.PENDING -> {}
            State.ACTIVE -> {
                if (departed) {
                    w.state = State.LEFT
                    w.metres = 0.0; w.topSpeed = speed; w.fastTicks = 0
                    return false
                }
                // going fast, whatever became of the wheels starting
                if (speed < c.FORCE_CLOSE_SLOW_V) w.seenSlow = true
                val armed = w.seenSlow || t - w.opened >= c.FORCE_CLOSE_MIN_AGE_S
                w.fastTicks = if (armed && modeNow != 2 && modeNow != 4 && speed >= c.FORCE_CLOSE_V) w.fastTicks + 1 else 0
                if (w.fastTicks >= roundHalfAway(c.FORCE_CLOSE_S / DT)) {
                    finish(w, end = t)
                    consumed = max(consumed, now)
                }
            }
            State.LEFT -> {
                if (left < 0) {  // on second thoughts, it didn't leave
                    w.state = State.ACTIVE
                    return false
                }
                w.metres += max(speed, 0.0) * DT
                w.topSpeed = max(w.topSpeed, speed)
                if (stood > left) {
                    // it stopped again: the same stop if it only crept along
                    val new = all.filter { it.tick > left }
                    val newChime = new.any { it.event.kind.isChime }
                    if (w.metres < c.MERGE_DIST_M && (newChime || w.topSpeed < c.MERGE_MAX_V)) {
                        w.state = State.ACTIVE
                    } else {
                        finish(w, before = new[0].tick)
                        working = open(new[0].tick, t, visible = newChime || served >= c.STATION_P_MIN)
                    }
                } else if (w.metres >= c.MERGE_DIST_M && left <= lastSettled) {
                    finish(w)
                    return true
                }
            }
        }
        return false
    }

    private fun openNext(t: Double, served: Double) {
        settled.removeAll { it.tick <= consumed }
        val free = settled + live.filter { it.tick > consumed }
        val first = free.firstOrNull { it.event.kind != StopInstance.Kind.WHEEL_START } ?: return
        // (the wheels stopping may yet turn up a little before the doors)
        val from = max(consumed + 1, first.tick - lag)
        val its = free.filter { it.tick >= from }
        val chime = its.any { it.event.kind.isChime }
        val (left, stood) = lastTicks(its)
        if (left >= 0 && left >= stood && !chime) {
            consumed = max(consumed, left)
        } else {
            working = open(from, t, visible = chime || served >= c.STATION_P_MIN)
        }
    }

    private fun open(from: Int, t: Double, visible: Boolean) =
        Working(nextID++, if (visible) State.ACTIVE else State.PENDING, from, t, settled.filterTo(ArrayList()) { it.tick >= from })

    private fun entry(w: Working, end: Double?, before: Int = Int.MAX_VALUE): Entry {
        val all = events(w).filter { it.tick < before }
        val (left, stood) = lastTicks(all)
        val start = all.firstOrNull { it.event.kind == StopInstance.Kind.WHEEL_STOP }
            ?: all.firstOrNull { it.event.kind != StopInstance.Kind.WHEEL_START } ?: all.firstOrNull()
        val wheelsStarted = if (left >= 0 && left >= stood) all.last { it.event.kind == StopInstance.Kind.WHEEL_START }.event.t else null
        return Entry(
            StopInstance(w.id, start?.event?.t ?: w.opened, wheelsStarted ?: end, all.map { it.event }),
            isStation = w.isStation, isVisible = w.state != State.PENDING, place = w.place,
        )
    }

    private fun finish(w: Working, end: Double? = null, before: Int = Int.MAX_VALUE) {
        _finished.add(entry(w, end, before))
        consumed = max(consumed, events(w).lastOrNull { it.tick < before }?.tick ?: w.from)
        working = null
    }
}
