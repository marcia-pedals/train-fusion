package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * The online version of phone-sensor-fusion's model: per second, phone state ->
 * emissions -> one forward step of the HMM over (mode, regime, speed), weighed by the
 * along-track acceleration -> stops -> at each stop, the station layer. Only the past is
 * used. Not thread-safe: use from one thread.
 * A port of ios/TrainRecorder/Inference/Engine.swift; see there (and docs/recorder.md,
 * "Online inference") for the reasoning.
 *
 * Two beliefs are kept, because one measurement (the accelerometer's line spectrum, for
 * the wheel-rotation lines) arrives about 3 s after the second it describes:
 *  - the *settled* belief, 3 s behind, which has every measurement of its second;
 *  - the *current* belief: the settled one stepped forward through the seconds since,
 *    using everything already in for them (all but those lines). It is exactly the belief
 *    about now given all that has arrived, and is what gets shown. It is recomputed each
 *    second (three extra forward steps), so nothing in it is ever double-counted.
 * Stops and the station layer advance with the current belief (smoothing the settled
 * history plus the pending seconds).
 *
 * The along-track acceleration is model/infer.py's online filter: the reading in the
 * gyro frame, in any phone state, along a heading and about a gravity that a tracker
 * ([AlongLive]) finds as it goes, from the door chimes and the carbody's vibration.
 *
 * The rumble is weighed by the gain offset [RumbleLive] learns as it goes from the
 * filter's own belief, on each step (its AR(1) residual).
 *
 * The phone's state is read off each second's gyro level against two thresholds.
 *
 * Stops and the station layer are model/stations.py's, run causally (`localise(causal=True)`):
 *  - the first stop is when a door chime, opening or closing, has been heard for 1 s;
 *    after it, each time the current filter has had the train standing for 5 s after
 *    moving for 20 s;
 *  - at each stop the ride so far is read again with the heading and gravity as they are
 *    known by then (`reproject`): the acceleration of every second, and the filter over it;
 *  - those beliefs since the first stop are smoothed given
 *    everything up to then (a backward pass, in which only the first door-open chime
 *    may re-anchor), and the station layer is run again over
 *    all the stops so far on those speeds, with the yaw rate along each leg (the gyro's
 *    where the phone rests, else the one the sideways acceleration implies) and the
 *    compass heading of travel. Any stop may be false (not at a station).
 *
 * One thing can't be quite as the pipeline has it: the gyro's yaw rate leaves out the last
 * 2 s of a resting stretch, and stretches too short; the pipeline knows where a stretch
 * ends, this only how far it has got at each stop. With [Options.causal] (no gyro yaw)
 * the beliefs should match the pipeline's run the same way throughout; with [Options.exact] (no acceleration, yaw or heading) likewise
 * (app/compare.py).
 *
 * `deviceMotion`: whether the OS's fused device motion will be fed ([FeatureExtractor]).
 * `timetable`: the stop patterns the station layer weighs and the trips running
 * ([Schedule.timetable]); null, only the all-stations fallback and no trips.
 */
class InferenceEngine(
    val model: Model,
    val options: Options = Options(),
    deviceMotion: Boolean = true,
    private val timetable: RideTimetable? = null,
) {
    data class Options(
        val accel: Boolean = true,  // the along-track acceleration, and with it the yaw rate from the sideways one
        val gyroYaw: Boolean = true,  // the gyro's yaw rate, phone resting
        val heading: Boolean = true,
    ) {
        companion object {
            val causal = Options(gyroYaw = false)
            val exact = Options(accel = false, gyroYaw = false, heading = false)
        }
    }

    /** The hidden-state belief and what rides along with it. [copy] is Swift's value copy. */
    private class Filter(
        var alpha: DoubleArray,
        var tracker: AlongLive? = null,  // (not before the gyro frame can be used)
        var from: Pending? = null,  // the second this belief is about; null before the first
        // the rumble's gain offset (null: no rumble in the model), learnt from the first
        // door cycle on
        var rumble: RumbleLive?,
        var seenDoor: Boolean = false,  // the belief has been sure of a door cycle
        var leftDoor: Boolean = false,  // ... and then of having left it
        var jumped: Double = 0.0,  // P(at the door-open chime, by a re-anchor no train could make)
    ) {
        fun copy() = Filter(alpha.copyOf(), tracker?.copy(), from, rumble?.copy(), seenDoor, leftDoor, jumped)
    }

    /** What a step did, beyond the belief. */
    private class Step(
        var b: DoubleArray,  // the emission likelihoods used, scaled to a maximum of 1 (the rumble's included)
        var factor: FloatArray? = null,  // the acceleration's weight on each speed change (null: none)
        var known: Boolean = false,  // whether the tracker knew the direction of travel, and gravity
        var axis: Vec3? = null,  // the track's axis from the vibration alone, gyro frame (null: not known)
        var isStop: Boolean = false,  // whether the tracker had the train standing at a door chime
        var yawCross: Double? = null,  // the yaw rate the sideways acceleration implied in the second stepped from
        var uFrame: Vec3? = null,  // the direction of travel the tracker believes after the step, gyro frame (null: not known)
        var reading: Double? = null,  // m/s^2 along the track, where the direction is known
        var ar: RumbleLive.Obs? = null,  // the rumble's AR(1) observation on the step, if it weighed it
    )

    /** A second whose prompt measurements are in but whose accelerometer spectrum isn't. */
    private class Pending(
        val frame: Frame,
        val lb: DoubleArray,  // log emissions from everything prompt
        val phoneState: Int,  // resting, held, handled
        val toneRel: DoubleArray,  // the motor tone's relative log-likelihood per speed
        val toneSteady: FloatArray,  // the audio line spectrum with its steady lines out
        val heard: Boolean,  // a door-open chime is heard: the step into this second may re-anchor
        val heardSmooth: Boolean,  // for smoothing: only the first door-open chime cluster may re-anchor
        val along: AlongSecond,  // what the acceleration's tracker reads
    )

    /** A settled second: what smoothing and exact Layer 1 posterior reconstruction need. */
    private class Kept(
        val alpha: FloatArray,  // the filter's belief
        val b: FloatArray,  // the emission likelihoods, scaled to a maximum of 1
        val heard: Boolean,  // for the step into this second, as the smoothing has it (the first door-open chime only)
        val heardOnline: Boolean,  // for the step into this second, as the online filter has it
        val factor: FloatArray?,  // the acceleration's weight on the step into this second
        val ar: RumbleLive.Obs?,  // the rumble's AR(1) observation on the step into this second
        val v: Double, val vSd: Double, val running: Double,  // the filter's mean speed, its sd, and P(3 m/s or more)
    )

    /** A settled second, from the start: what the station layer's measurements are made from. */
    private class Second(
        val along: AlongSecond,
        val heading: TravelHeading.Second,  // (its direction known once the next second is settled)
        // known once the next second is settled: what the step out of this one gave
        var yawCross: Double? = null,
        var axis: Vec3? = null,
        var isStop: Boolean = false,
    ) {
        constructor(p: Pending) : this(
            p.along,
            TravelHeading.Second(p.frame.liveQ, p.frame.attitude, p.frame.magAccuracy),
        )

        val resting get() = along.phone == 0

        /** This second with another heading and yaw rate: a copy, as these are shared. */
        fun with(uFrame: Vec3?, yawCross: Double?, axis: Vec3? = this.axis, isStop: Boolean = this.isStop) = Second(
            along,
            TravelHeading.Second(heading.liveQ, heading.attitude, heading.magAccuracy, uFrame), yawCross, axis, isStop,
        )

        fun leftBy(step: Step) = with(step.uFrame, step.yawCross, step.axis, step.isStop)
    }

    /** For checking the port (below). */
    class AccelSpec(val second: Int, val spec: FloatArray, val steady: FloatArray)
    class Settled(val second: Int, val v: Double, val moving: Double)  // what the pipeline calls v_filt
    class Tracked(val second: Int, val u: Vec2, val known: Boolean, val yawCross: Double?)

    val features = FeatureExtractor(model, deviceMotion)
    private val along = AlongConstants(model.along)
    private val n = model.n
    private val nSt = model.n_stopped
    private val nV = model.n_v
    private val nR = model.n_r
    // the transition matrix's nonzeros (without the re-anchor), and the speed change of
    // each as an index into dvs: those between two standing states, and the rest
    private val sFrom: IntArray
    private val sTo: IntArray
    private val sP: DoubleArray
    private val mFrom: IntArray
    private val mTo: IntArray
    private val mP: DoubleArray
    private val mDv: IntArray
    private val dvs: DoubleArray  // the distinct speed changes of a step, the re-anchor's included
    private val reDv: IntArray  // per state: the speed change of its re-anchor (to a stand), in dvs
    private val dv0: Int  // no speed change, in dvs
    private val openStays: Int  // the transition from the door-open chime to itself, in sFrom
    // the door cycle's states: door-open chime, doors open, door-close chime
    private val door = intArrayOf(model.open_chime_state, model.open_state, model.close_chime_state)
    private val jump: BooleanArray  // per state: a re-anchor from it is a speed change no train makes
    // the rumble's AR(1) residual: the distinct expected innovations (mu[to] - phi mu[from])
    // of the transitions, and each transition's, as an index into them
    private val rumble: RumbleLive?
    private val dmus: DoubleArray
    private val sDmu: IntArray
    private val mDmu: IntArray
    private var settled: Filter
    private val pending = ArrayList<Pending>()
    private var lastPrepared: Pending? = null
    private val toneRecent = ArrayList<Double>()  // evidence over the last few seconds, for the status display
    private val wheelRecent = ArrayList<Double?>()

    /**
     * For checking the port: the latest prompt frame (and its audio line spectrum with the
     * steady lines out), the latest accelerometer spectrum before and after (and which
     * second it belongs to), the settled belief, and what the acceleration's tracker
     * believed after the latest settled step (out of second `second`).
     */
    var lastFrame: Frame? = null
        private set
    var lastToneSteady: FloatArray? = null
        private set
    var lastAccelSpec: AccelSpec? = null
        private set
    var lastSettled: Settled? = null
        private set
    var lastTracked: Tracked? = null
        private set

    /** The latest accelerometer spectrum as the wheel comb weighed it, for the Sensors tab. */
    private var lastWheel: Belief.Spectrum? = null

    /**
     * Also for checking the port: given every second's line spectra as they are made, the
     * audio's with its prompt frame (`tone`), the accelerometer's when it arrives.
     */
    var spectra: ((tone: FloatArray?, accel: FloatArray?) -> Unit)? = null

    // the line spectra of the recent past, as excess power over the floor (for taking out steady lines)
    private val toneHistory = SteadyLines()
    private val accelHistory = SteadyLines()

    // stops (current): model/stations.py's stops(causal=True)
    private val chimeRun = doubleArrayOf(0.0, 0.0)  // door-open / door-close chime heard so far in a row
    private var movingRun = 0
    private var standingRun = 0
    private var standStart = 0
    private var leg = false  // has moved long enough since the last stop for a stand to count
    private val stopTimes = ArrayList<Int>()
    private val stopStood = ArrayList<Int>()
    private val stopLeft = ArrayList<Int?>()  // the first second moving after each stop; null while still there
    private val legs = ArrayList<Double>()
    private val openEdges = ArrayList<Int>()  // leading edges of the door chimes (current)
    private val closeEdges = ArrayList<Int>()
    private var openArmed = true
    private var closeArmed = true
    private var firstHeard: Int? = null  // the first second a door-open chime was heard in (prompt)
    private val kept = ArrayList<Kept>()  // every settled second (indexed by second t)
    private val seconds = ArrayList<Second>()  // every settled second
    private val run = arrayListOf(0.0)  // m run by the start of each settled second, and by the end of the last
    private var since = 0.0  // m since the latest stop, from settled seconds strictly after it
    private val stationLayer: StationLayer

    companion object {
        private const val EVIDENCE_SPAN = 5

        /** The most samples a trajectory has: the API's limit (docs/api.md). */
        const val MAX_TRAJECTORY_SAMPLES = 10_000
    }

    init {
        val dvIndex = HashMap<Double, Int>()
        val dvList = ArrayList<Double>()
        // (Swift's dictionary takes -0.0 for 0.0; a boxed Kotlin Double doesn't)
        fun index(d: Double): Int {
            val key = if (d == 0.0) 0.0 else d
            dvIndex[key]?.let { return it }
            dvIndex[key] = dvList.size
            dvList.add(key)
            return dvList.size - 1
        }
        val sf = ArrayList<Int>()
        val st = ArrayList<Int>()
        val sp = ArrayList<Double>()
        val mf = ArrayList<Int>()
        val mt = ArrayList<Int>()
        val mp = ArrayList<Double>()
        val md = ArrayList<Int>()
        for (t in model.transitions) {
            val i = t[0].toInt()
            val j = t[1].toInt()
            if (i < model.n_stopped && j < model.n_stopped) {
                sf.add(i); st.add(j); sp.add(t[2])
            } else {
                mf.add(i); mt.add(j); mp.add(t[2]); md.add(index(model.v[j] - model.v[i]))
            }
        }
        dv0 = index(0.0)
        openStays = sf.indices.first { sf[it] == model.open_chime_state && st[it] == model.open_chime_state }
        reDv = IntArray(model.v.size) { index(-model.v[it]) }
        jump = BooleanArray(model.v.size) { model.v[it] > model.along.getValue("MAX_DV") }
        sFrom = sf.toIntArray(); sTo = st.toIntArray(); sP = sp.toDoubleArray()
        mFrom = mf.toIntArray(); mTo = mt.toIntArray(); mP = mp.toDoubleArray(); mDv = md.toIntArray()
        dvs = dvList.toDoubleArray()
        rumble = model.level["rumble"]?.let { RumbleLive(it, model) }
        val mu = model.level["rumble"]?.mu
        if (rumble != null && rumble.usesAR && mu != null) {
            val at = HashMap<Double, Int>()
            val list = ArrayList<Double>()
            fun index2(i: Int, j: Int): Int {
                val d = mu[j] - rumble.phi * mu[i]
                val key = if (d == 0.0) 0.0 else d
                at[key]?.let { return it }
                at[key] = list.size
                list.add(key)
                return list.size - 1
            }
            sDmu = IntArray(sFrom.size) { index2(sFrom[it], sTo[it]) }
            mDmu = IntArray(mFrom.size) { index2(mFrom[it], mTo[it]) }
            dmus = list.toDoubleArray()
        } else {
            dmus = DoubleArray(0); sDmu = IntArray(0); mDmu = IntArray(0)
        }
        settled = Filter(model.prior.copyOf(), rumble = rumble?.copy())
        stationLayer = StationLayer(model, timetable?.patterns)
    }

    /** The belief about every second that has become available since the last call. */
    fun process(): List<Belief> {
        val out = ArrayList<Belief>()
        while (true) {
            val b = processNext() ?: break
            out.lastOrNull()?.track = null  // (as long as the ride: only the latest is of use)
            out.add(b)
        }
        return out
    }

    /** The current belief about the next second whose prompt measurements are in, if any. */
    fun processNext(): Belief? {
        if (!features.promptReady) return null
        val frame = features.makePromptFrame()
        lastFrame = frame
        spectra?.invoke(frame.toneSpec, null)
        val prepared = prepare(frame)
        lastPrepared = prepared
        lastToneSteady = prepared.toneSteady
        pending.add(prepared)
        // settle every second whose accelerometer spectrum has now arrived
        while (features.lateReady && pending.isNotEmpty()) {
            val spec = features.makeAccelSpec()
            settle(pending.removeAt(0), spec, features.accelRaw)
        }
        // the current belief: the settled one carried through what is still pending
        val now = settled.copy()
        val run = ArrayList(run)  // ... and of each pending one
        var ahead = 0.0  // m beyond the settled belief (from pending seconds strictly after the latest stop)
        var reading: Double? = null
        val pendingKept = ArrayList<Kept>(pending.size)
        val pendingSteps = ArrayList<Step>(pending.size)
        for (p in pending) {
            val step = advance(now, p.lb, p)
            reading = step.reading
            pendingSteps.add(step)
            pendingKept.add(keep(now.alpha, step, p))
            val lastStop = stopTimes.lastOrNull()
            val ran = travelled(now.alpha)
            run.add(run.last() + ran)
            if (lastStop != null && p.frame.second > lastStop) ahead += ran
        }
        val b = summarise(now.alpha, frame.second)

        // stops (model/stations.py: start, stops_from, on the current belief)
        val t = frame.second
        val stand = b.modeP[0] < 0.5
        if (stand) {
            if (standingRun == 0) standStart = t
            movingRun = 0; standingRun += 1
        } else {
            movingRun += 1; standingRun = 0
        }
        var stop = false
        if (stopTimes.isEmpty()) {
            val s = model.stations
            for ((k, x) in listOf(frame.openChime, frame.closeChime).withIndex()) {
                chimeRun[k] = if (x.toDouble() >= s.getValue("START_CHIME_MIN")) chimeRun[k] + x.toDouble() else 0.0
                if (chimeRun[k] >= s.getValue("START_CHIME_S")) stop = true
            }
            if (stop) { movingRun = 0; standingRun = 0 }  // (the rule counts from the second after)
        } else {
            leg = leg || movingRun >= model.stations.getValue("STAND_AFTER_MOVING_S").toInt()
            if (leg && standingRun >= model.stations.getValue("STAND_MIN_S").toInt()) {
                stop = true
                leg = false
            }
        }
        if (stop) {
            stopStood.add(if (stand) standStart else t)  // (the start of this stand: the counters are reset, not standStart)
            stopTimes.add(t)
            stopLeft.add(null)
            localise(pendingKept, pendingSteps)
            since = 0.0
            ahead = 0.0
        } else if (stopTimes.isNotEmpty()) {
            if (!stand && stopLeft.last() == null) stopLeft[stopLeft.size - 1] = t
        }
        // the leading edges of the door chimes, for the log of stops
        val pOpen = now.alpha[model.open_chime_state]
        val pClose = now.alpha[model.close_chime_state]
        if (openArmed && pOpen > 0.5) { openArmed = false; openEdges.add(t) } else if (pOpen < 0.1) openArmed = true
        if (closeArmed && pClose > 0.5) { closeArmed = false; closeEdges.add(t) } else if (pClose < 0.1) closeArmed = true

        b.phoneState = prepared.phoneState
        b.accelInUse = pendingSteps.lastOrNull()?.known ?: false
        b.accelReading = if (b.accelInUse) reading else null
        b.accelDial = now.tracker?.dial(frame.liveQ, frame.second + 0.5)  // (liveQ: at the second's middle)
        b.stops = stopTimes.size
        b.legs = legs.toList()
        b.distanceSinceStop = since + ahead
        b.stations = stationLayer.top(5)
        b.patterns = stationLayer.patterns.zip(stationLayer.patternP.toList()).map { (pat, p) ->
            Belief.Pattern(pat.name, pat.route, pat.direction == 0, pat.isUnknown, p)
        }
        b.pReal = stationLayer.pReal
        b.place = stationLayer.place(since + ahead)
        b.stopLog = stopLog()
        b.track = Track(
            1.0, stationLayer.positions(stopTimes, run.toDoubleArray())?.asList(),
            stationLayer.pathDirection?.let { model.track.stationM(southbound = it == 0) } ?: emptyList(),
            model.track.stations, b.place?.confidence ?: 0.0,
        )
        val (trip, schedule) = trip(b)
        b.trip = trip
        b.schedule = schedule
        (pending.lastOrNull() ?: lastPrepared)?.let { p ->
            toneRecent.add(evidence(p.toneRel, b.speedMean))
            if (toneRecent.size > EVIDENCE_SPAN) toneRecent.removeAt(0)
        }
        b.toneEvidence = if (toneRecent.isEmpty()) null else toneRecent.sum() / toneRecent.size
        val wheel = wheelRecent.filterNotNull()
        b.wheelEvidence = if (wheelRecent.lastOrNull() == null || wheel.isEmpty()) null else wheel.sum() / wheel.size
        val latest = prepared  // (the second this belief is about)
        b.levels = levels(frame, now.alpha, if (now.seenDoor) now.rumble?.delta else null, latest.phoneState == 0)
        b.tone = Belief.Spectrum(
            frame.second, latest.toneSteady, frame.toneRaw, model.dsp.fs.toDouble() / model.dsp.tone.nfft,
            combLines(model.tone, b.speedMoving).map { it * model.dsp.fs / model.dsp.tone.nfft }, b.speedMoving, b.modeP[0], true,
        )
        b.wheel = lastWheel
        return b
    }

    /**
     * The vibration level and the rumble of second `f`, and what the belief `alpha` expects
     * of each. `rumble`: the rumble's gain offset, if it is being weighed.
     */
    private fun levels(f: Frame, alpha: DoubleArray, rumble: Double?, resting: Boolean): List<Belief.Level> {
        fun level(name: String, key: String, x: Double, offset: Double?, used: Boolean): Belief.Level? {
            val q = model.level[key] ?: return null
            val lo = q.mu.min()
            val hi = q.mu.max()
            if (offset == null) return Belief.Level(name, x, null, q.sd, false, (x - 12)..(x + 12))
            var e = 0.0
            for (k in 0 until n) e += alpha[k] * q.mu[k]
            return Belief.Level(name, x, e + offset, q.sd, used, (lo + offset - 8)..(hi + offset + 8))
        }
        return listOfNotNull(
            level("Vibration", "vib", f.vibDb.toDouble(), 0.0, resting),
            level("Rumble", "rumble", f.rumbleDb.toDouble(), rumble, rumble != null),
        )
    }

    /** The spectrum bins where a comb expects its lines at `speed` (m/s, moving). */
    private fun combLines(c: Model.Comb, speed: Double): List<Double> {
        val v = min(max(roundHalfAway(speed / model.dv).toInt() - 1, 0), nV - 1)
        return c.partials.map { it.bin[v] }.filter { it >= 0 }.map { it.toDouble() }
    }

    /** Everything about a second that doesn't wait for the accelerometer spectrum. */
    private fun prepare(f: Frame): Pending {
        // phone state (features/phone_state.py): the gyro level against two thresholds
        val g = f.gyroRms.toDouble()
        val state = if (g < model.phone.resting_max) 0 else if (g < model.phone.held_max) 1 else 2

        // emissions from the prompt measurements
        val lb = DoubleArray(n)
        for ((name, x, st) in listOf(
            Triple("open", f.openChime, model.open_chime_state), Triple("close", f.closeChime, model.close_chime_state),
        )) {
            val cat = (if (x.toDouble() >= model.chime_edges[0]) 1 else 0) + (if (x.toDouble() >= model.chime_edges[1]) 1 else 0)
            val c = model.chime.getValue(name)
            for (k in 0 until n) lb[k] += c.log_out[cat]
            lb[st] += c.log_in[cat] - c.log_out[cat]
        }
        val toneSteady = toneHistory.removeSteady(f.toneSpec, model.steady.getValue("tone"))
        val toneRel = addComb(model.tone, toneSteady, lb)
        // (the rumble is weighed in each step, by the gain offset learnt so far: advance)
        if (state == 0) model.level["vib"]?.let { addLevel(it, f.vibDb.toDouble(), lb) }  // a resting phone only
        val heard = f.openChime.toDouble() >= model.chime_edges[0]
        // the smoothing re-anchors only at the first door-open chime (within 20 s of the
        // first second one is heard in: model/infer.py, _first_chime_only)
        // (a chime in the very first second has no step into it)
        if (heard && f.second > 0 && firstHeard == null) firstHeard = f.second
        val heardSmooth = heard && f.second > 0 && f.second <= firstHeard!! + 20
        // what the acceleration's tracker reads (model/along.py, chime_flags)
        val before = lastPrepared
        val strong = model.along.getValue("CHIME_STRONG")
        val open = f.openChime.toDouble()
        val close = f.closeChime.toDouble()
        val along = AlongSecond(
            acc = f.accLive, liveQ = f.liveQ, liveOK = f.liveOK, sway = f.swayCov, roll = f.rollCov, turning = 10.0.pow(g),
            phone = state, phoneBefore = before?.phoneState ?: state,
            turnedBy = before?.let { f.liveQ * it.frame.liveQ.conjugate },
            opening = open >= strong && (before?.frame?.openChime ?: 0f).toDouble() >= strong,
            closing = close >= strong && (before?.frame?.closeChime ?: 0f).toDouble() >= strong,
            closeHeard = close >= model.chime_edges[0],
        )
        return Pending(
            f, lb, state, toneRel, toneSteady, heard, heardSmooth, along,
        )
    }

    /**
     * A second's accelerometer spectrum has arrived: finish its emissions and make it part
     * of the settled belief. `raw`: the accelerometer's power spectrum behind `accelSpec`,
     * for display.
     */
    private fun settle(p: Pending, accelSpec: FloatArray, raw: FloatArray) {
        val t = p.frame.second
        spectra?.invoke(null, accelSpec)
        val steady = accelHistory.removeSteady(accelSpec, model.steady.getValue("accel"))
        lastAccelSpec = AccelSpec(t, accelSpec, steady)
        val lb = p.lb.copyOf()
        var wheelRel: DoubleArray? = null
        val comb = if (p.phoneState < 2) model.wheel[if (p.phoneState == 0) "resting" else "held"] else null
        if (comb != null) wheelRel = addComb(comb, steady, lb)
        val step = advance(settled, lb, p)
        val b = summarise(settled.alpha, t)
        // the lines where the comb expects them at the speed believed for this very second
        // (the spectrum is ~3 s behind the current belief)
        val hzPerBin = 100.0 / model.dsp.accel.nfft  // (the IMU at 100 Hz)
        lastWheel = Belief.Spectrum(
            t, steady, raw, hzPerBin,
            (comb ?: model.wheel["resting"])?.let { c -> combLines(c, b.speedMoving).map { it * hzPerBin } } ?: emptyList(),
            b.speedMoving, b.modeP[0], comb != null,
        )
        lastSettled = Settled(t, b.speedMean, b.modeP[0])
        if (t > 0) {
            seconds[t - 1] = seconds[t - 1].leftBy(step)
            settled.tracker?.u?.let { lastTracked = Tracked(t - 1, it, step.known, step.yawCross) }
        }
        wheelRecent.add(wheelRel?.let { evidence(it, b.speedMean) })
        if (wheelRecent.size > EVIDENCE_SPAN) wheelRecent.removeAt(0)
        seconds.add(Second(p))
        kept.add(keep(settled.alpha, step, p))
        val lastStop = stopTimes.lastOrNull()
        val ran = travelled(settled.alpha)
        run.add(run.last() + ran)
        if (lastStop != null && t > lastStop) since += ran
    }

    /** Per-second mean speed, standing flag, and cumulative distance since the first second smoothed. */
    private class Smoothed(val v: DoubleArray, val stand: BooleanArray, val dist: DoubleArray)

    /** What to keep of second `p`, at the filter's belief `alpha` about it after `step`. */
    private fun keep(alpha: DoubleArray, step: Step, p: Pending): Kept {
        var v = 0.0
        var v2 = 0.0
        var running = 0.0
        for (k in 0 until n) {
            v += alpha[k] * model.v[k]
            v2 += alpha[k] * model.v[k] * model.v[k]
            if (model.v[k] >= 3) running += alpha[k]
        }
        return Kept(
            FloatArray(n) { alpha[it].toFloat() }, FloatArray(n) { step.b[it].toFloat() },
            p.heardSmooth, p.heard, step.factor, step.ar, v, sqrt(max(v2 - v * v, 0.0)), running,
        )
    }

    /**
     * Backward smoother from `base` through the seconds `kept`,
     * returning per-second mean speed, standing flag, and cumulative distance since `base`.
     */
    private fun smooth(kept: List<Kept>, base: Int): Smoothed {
        if (base >= kept.size) return Smoothed(DoubleArray(0), BooleanArray(0), DoubleArray(0))
        val m = kept.size - base
        val pr = model.p_reanchor
        val chime = model.open_chime_state
        val v = DoubleArray(m)
        val stand = BooleanArray(m)
        val beta = DoubleArray(n) { 1.0 }
        val next = DoubleArray(n)
        val gamma = DoubleArray(n)
        for (i in m - 1 downTo 0) {
            if (i < m - 1) {
                // beta_i = A_(i -> i+1) (b_(i+1) * beta_(i+1)), rescaled
                val k = kept[base + i + 1]
                for (s in 0 until n) next[s] = k.b[s].toDouble() * beta[s]
                for (s in 0 until n) beta[s] = 0.0
                val f = k.factor
                val (sp, mp) = k.ar?.let { arWeighed(it) } ?: (sP to mP)
                val stay = f?.get(dv0)?.toDouble() ?: 1.0
                for (e in sFrom.indices) beta[sFrom[e]] += sp[e] * stay * next[sTo[e]]
                if (f != null) {
                    for (e in mFrom.indices) beta[mFrom[e]] += mp[e] * f[mDv[e]].toDouble() * next[mTo[e]]
                } else {
                    for (e in mFrom.indices) beta[mFrom[e]] += mp[e] * next[mTo[e]]
                }
                if (k.heard) {
                    val into = pr * next[chime]
                    for (s in 0 until n) beta[s] = (1 - pr) * beta[s] + into * (f?.get(reDv[s])?.toDouble() ?: 1.0)
                }
                val top = beta.max()
                if (top > 0) for (s in 0 until n) beta[s] /= top
            }
            var total = 0.0
            val a = kept[base + i].alpha
            for (s in 0 until n) { gamma[s] = a[s].toDouble() * beta[s]; total += gamma[s] }
            var mean = 0.0
            var moving = 0.0
            for (s in 0 until n) {
                val g = gamma[s] / total
                mean += g * model.v[s]
                if (s >= nSt) moving += g
            }
            v[i] = mean
            stand[i] = moving < 0.5
        }
        // odometry since `base`: no distance while standing
        val dist = DoubleArray(m)
        for (i in 1 until max(m, 1)) dist[i] = dist[i - 1] + if (stand[i - 1]) 0.0 else v[i - 1]
        return Smoothed(v, stand, dist)
    }

    /** Subsampled smoothed trajectory (0.5 Hz = every 2 s), in recording seconds starting at 0. */
    class Trajectory(val stepS: Double, val speedMps: List<Double>, val positionM: List<Double>?)

    /**
     * Exact float32 Layer 1 sufficient statistics to reconstruct the full joint posterior
     * p(z_0...z_{T-1} | y_{0...T-1}) together with model.json.
     */
    class SufficientStats(
        val nStopped: Int,
        val nV: Int,
        val nR: Int,
        val dvs: DoubleArray,
        val realDvIdx: IntArray,
        val steps: List<Step>,
    ) {
        class Step(
            val flags: Int,  // a byte
            val emit: FloatArray,  // nStopped + nV scaled emission likelihoods
            val factor: FloatArray?,  // null, realDvIdx.size (normal), or dvs.size (chime)
            val arY: Float?,
            val arSd: Float?,
        )
    }

    /**
     * Final smoothed trajectory every `step` seconds (0.5 Hz = 2 s) from second 0 to the end;
     * every few more seconds for a ride so long (over 5.5 hours at 2 s) that it would have
     * more than [MAX_TRAJECTORY_SAMPLES].
     */
    fun smoothedTrajectory(step: Int = 2): Trajectory? {
        if (step <= 0 || kept.isEmpty()) return null
        val sm = smooth(kept, 0)
        val v = sm.v
        val every = max(step, (v.size + MAX_TRAJECTORY_SAMPLES - 1) / MAX_TRAJECTORY_SAMPLES)
        val pos = stationLayer.positions(stopTimes, sm.dist)
        val speeds = ArrayList<Double>()
        val positions = if (pos != null) ArrayList<Double>() else null
        for (t in 0 until v.size step every) {
            speeds.add(roundHalfAway(v[t] * 100) / 100)
            if (pos != null) positions!!.add(roundHalfAway(pos[t] * 10) / 10)
        }
        return Trajectory(every.toDouble(), speeds, positions)
    }

    /** Exact float32 Layer 1 sufficient statistics from second 0 to the end. */
    fun sufficientStats(): SufficientStats? {
        if (kept.isEmpty()) return null
        val maxDv = model.along.getValue("MAX_DV")
        val realDvIdx = dvs.indices.filter { kotlin.math.abs(dvs[it]) <= maxDv }.toIntArray()
        val nEmit = nSt + nV
        val steps = kept.map { k ->
            var flags = 0
            if (k.heard) flags = flags or 0x01
            if (k.heardOnline) flags = flags or 0x08
            var fac: FloatArray? = null
            val f = k.factor
            if (f != null) {
                flags = flags or 0x02
                if (k.heard || k.heardOnline) {
                    flags = flags or 0x04
                    fac = f
                } else {
                    fac = FloatArray(realDvIdx.size) { f[realDvIdx[it]] }
                }
            }
            var arY: Float? = null
            var arSd: Float? = null
            k.ar?.let {
                flags = flags or 0x10
                arY = it.y.toFloat()
                arSd = it.sd.toFloat()
            }
            SufficientStats.Step(flags, k.b.copyOfRange(0, nEmit), fac, arY, arSd)
        }
        return SufficientStats(nSt, nV, nR, dvs.copyOf(), realDvIdx, steps)
    }

    /**
     * The ride so far (`kept`, `seconds`: every second up to now) read again with the heading
     * and gravity as they are known by now (model/infer.py, _run_pending_reproj): the
     * filter's beliefs with that acceleration, and in `seconds` the heading and the yaw rate
     * from the sideways acceleration. null, leaving all as it is: too early, or nothing known
     * of the heading.
     */
    private fun reproject(kept: List<Kept>, seconds: MutableList<Second>): List<Kept>? {
        val steps = kept.size - 1
        if (!options.accel || steps < model.reproject_min_t) return null
        val signed = List(steps) { seconds[it].heading.uFrame }
        val isSigned = signed.any { it != null }
        val s = seconds.map { it.along }
        val u = AlongPrefix.fill(if (isSigned) signed else List(steps) { seconds[it].axis }, s) ?: return null
        val isStop = BooleanArray(seconds.size) { seconds[it].isStop }
        isStop[steps] = isStop[steps - 1]
        val read = AlongPrefix.smooth(
            along, s, isStop, u, DoubleArray(kept.size) { kept[it].v }, DoubleArray(kept.size) { kept[it].vSd },
            DoubleArray(kept.size) { kept[it].running }, flipBelow = if (isSigned) -2.0 else 0.0,
        )
        val eps = model.accel.outlier
        val sdOut = model.accel.sd_outlier
        val out = ArrayList<Kept>(kept.size)
        var alpha = model.prior
        for ((t, k) in kept.withIndex()) {
            val b = DoubleArray(n) { k.b[it].toDouble() }
            var factor: DoubleArray? = null
            if (t == 0) {
                alpha = normalised(DoubleArray(n) { model.prior[it] * b[it] })
            } else {
                val i = t - 1
                val usable = s[i].liveOK && s[t].liveOK
                if (usable) {  // model/emissions.py, accel_factor
                    val a = read.a[i]
                    val sd = read.sd[i]
                    val nudge = eps * exp(-0.5 * (a / sdOut) * (a / sdOut)) / sdOut
                    factor = DoubleArray(dvs.size) {
                        val z = (a - dvs[it]) / sd
                        (1 - eps) * exp(-0.5 * z * z) / sd + nudge
                    }
                }
                var v = 0.0
                for (j in nSt until n) v += alpha[j] * model.v[j]
                seconds[i] = seconds[i].with(read.u[i], if (usable && v > along.crossMinV) read.across[i] / v else null)
                val (sp, mp) = k.ar?.let { arWeighed(it) } ?: (sP to mP)
                alpha = normalised(weighed(alpha, b, k.heard, factor, sp, mp).first)
            }
            val belief = alpha
            out.add(Kept(
                FloatArray(n) { belief[it].toFloat() }, k.b, k.heard, k.heardOnline,
                factor?.let { f -> FloatArray(f.size) { f[it].toFloat() } }, k.ar, k.v, k.vSd, k.running,
            ))
        }
        return out
    }

    /**
     * The station layer at the stop just found: read the ride so far again with what is known
     * by now ([reproject]), smooth the filter's beliefs since the first
     * stop given everything up to now (settled history plus unsettled pending seconds), and
     * run the layer over every stop so far on the speeds that gives (model/stations.py,
     * localise(causal=True)).
     */
    private fun localise(pendingKept: List<Kept>, pendingSteps: List<Step>) {
        val base = stopTimes[0]
        // the settled seconds and the pending ones, as they would be settled now (the
        // settled seconds' own are left as they are: a copy where one changes)
        val allSeconds = ArrayList<Second>(seconds.size + pending.size)
        allSeconds.addAll(seconds)
        for ((idx, p) in pending.withIndex()) {
            val t = p.frame.second
            if (t > 0) allSeconds[t - 1] = allSeconds[t - 1].leftBy(pendingSteps[idx])
            allSeconds.add(Second(p))
        }
        val allKept = kept + pendingKept
        val sm = smooth(reproject(allKept, allSeconds) ?: allKept, base)
        val v = sm.v
        val dist = sm.dist
        val m = v.size

        // the yaw rate: the gyro's where the phone rests; elsewhere the one the train's
        // sideways acceleration implies
        val yaw = arrayOfNulls<Double>(m)
        val yawSd = DoubleArray(m) { model.stations.getValue("YAW_SD") }
        val gyro = if (options.gyroYaw) gyroYaw(allSeconds) else null
        for (i in 0 until m) {
            val y = gyro?.get(base + i)
            if (y != null) {
                yaw[i] = y
            } else if (options.accel) {
                allSeconds[base + i].yawCross?.let { yaw[i] = it; yawSd[i] = model.stations.getValue("YAW_CROSS_SD") }
            }
        }
        val heading = if (options.heading) TravelHeading.measure(allSeconds.subList(base, allSeconds.size).map { it.heading }, model) else null
        stationLayer.run(
            IntArray(stopTimes.size) { stopTimes[it] - base },
            StationLayer.Measured(dist, v, yaw, yawSd, heading),
        )
        stationLayer.lastLeg?.let { legs.add(it) }
    }

    /**
     * The gyro's rotation rate about the vertical in every second in `secs` (rad/s, positive
     * = turning left), where the phone rests: how the attitude in the gyro frame turned from
     * the second before, about the vertical there. That frame has the gyro's bias out already,
     * so a short stretch on a curve keeps its turn. null outside resting stretches
     * (features/motion.py, yaw_rate(causal=True), on the seconds so far).
     */
    private fun gyroYaw(secs: List<Second>): Array<Double?> {
        val T = secs.size
        val edge = model.motion.getValue("EDGE_S").toInt()
        val least = model.motion.getValue("MIN_YAW_STRETCH_S").toInt()
        val out = arrayOfNulls<Double>(T)
        fun rests(t: Int) = secs[t].resting && secs[t].along.liveOK
        var t = 0
        while (t < T) {
            if (!rests(t)) { t += 1; continue }
            var end = t
            while (end < T && rests(end)) end += 1
            val a = max(t + edge, 1)
            val b = end - edge
            t = end
            if (b - a < least) continue
            for (k in a until b) {
                val dq = secs[k].along.turnedBy ?: continue
                val s = if (dq.w < 0) -1.0 else 1.0
                val axis = Vec3(s * dq.x, s * dq.y, s * dq.z)
                val sine = axis.length
                val turn = axis * (if (sine > 1e-12) 2 * atan2(sine, s * dq.w) / sine else 2.0)
                val g = (secs[k - 1].along.acc + secs[k].along.acc) * 0.5
                out[k] = -(turn dot g) / max(g.length, 1e-9)  // readings have iOS's sign: -1 g on the axis pointing up
            }
        }
        return out
    }

    /**
     * One forward step of the HMM into the second `p` with log emissions `lb` (all but the
     * rumble's) (model/infer.py's online filter), the transition weighed by the
     * acceleration read over the step and by the rumble.
     */
    private fun advance(f: Filter, lb: DoubleArray, p: Pending): Step {
        val step = advanceFrom(f, lb, p)
        f.from = p
        return step
    }

    private fun advanceFrom(f: Filter, lb: DoubleArray, p: Pending): Step {
        val bBase = likelihoods(lb)
        val step = Step(bBase)
        val x = p.frame.rumbleDb.toDouble()
        val from = f.from
        if (from == null) {  // the first second: the prior times its emissions
            f.alpha = normalised(DoubleArray(n) { f.alpha[it] * bBase[it] })
            f.seenDoor = door.sumOf { f.alpha[it] } > 0.8
            if (f.seenDoor) f.rumble?.update(x, f.alpha, model.v, handled = p.phoneState == 2)
            return step
        }
        // the rumble, about the gain offset learnt so far: on the step (AR(1) residual) or
        // on this second; nothing before the first door cycle or before the offset has
        // locked on
        var sp = sP
        var mp = mP
        val r = f.rumble
        if (r != null && f.seenDoor && r.delta != null) {
            if (r.usesAR) {
                r.arObs(from.frame.rumbleDb.toDouble(), x)?.let { obs ->
                    step.ar = obs
                    val w = arWeighed(obs)
                    sp = w.first
                    mp = w.second
                }
            } else {
                r.emit(x)?.let { ll -> step.b = likelihoods(DoubleArray(n) { lb[it] + ll[it] }) }
            }
        }
        val b = step.b
        val pr = model.p_reanchor
        val chime = model.open_chime_state
        // the acceleration read over the step
        val alpha = f.alpha
        var factor: DoubleArray? = null
        val turning = max(from.along.turning, p.along.turning)
        if (options.accel && from.along.liveOK) {
            val tracker = f.tracker
                ?: AlongLive(along, model.accel.outlier, model.accel.sd_outlier, dvs, from.along.acc).also { f.tracker = it }
            var v = 0.0
            var moving = 0.0
            for (s in nSt until n) { v += alpha[s] * model.v[s]; moving += alpha[s] }
            val read = tracker.step(from.frame.second, from.along, p.along, f.seenDoor, v, moving, allDv = p.heard)
            factor = read.factor
            step.factor = FloatArray(read.factor.size) { read.factor[it].toFloat() }
            step.known = tracker.locked
            step.isStop = tracker.isStop
            step.uFrame = tracker.uFrame
            step.axis = tracker.axisFrame
            if (step.known) {
                step.reading = tracker.reading
                if (v > along.crossMinV) step.yawCross = read.across?.let { it / v }
            }
        }
        // on a fast cruise, the step without the acceleration too: what the tracker checks
        // gravity along the track against
        var plain: DoubleArray? = null
        if (step.known && !step.isStop && turning < along.calmTurning) {
            var fast = 0.0
            for (s in nSt until n) if (model.v[s] >= along.fastV) fast += alpha[s]
            if (fast >= 0.9) plain = normalised(weighed(alpha, b, p.heard, null, sp, mp).first)
        }

        val (a, jumped) = weighed(alpha, b, p.heard, factor, sp, mp)
        // how much of the belief is at the door-open chime by a re-anchor from a speed no train
        // stops from: by one on this step, or by an earlier one and there since
        val stays = f.jumped * sp[openStays] * (factor?.get(dv0) ?: 1.0) * (if (p.heard) 1 - pr else 1.0)
        f.jumped = (stays + pr * jumped) * b[chime] / a.sum()
        f.alpha = normalised(a)
        if (!f.jumped.isFinite()) f.jumped = 0.0
        if (f.jumped > 0.5) {
            // the belief jumped at boarding: it wasn't following the train, and so neither were
            // the heading and the rumble's offset
            f.tracker?.let { if (it.chimeStops <= 1) it.resetForBoarding() }
            if (!f.leftDoor) r?.forget()
            f.jumped = 0.0
        }
        if (plain != null) f.tracker?.cruise(alpha, plain, b, turning, model.v, nSt)
        val pDoor = door.sumOf { f.alpha[it] }
        if (!f.seenDoor) {
            f.seenDoor = pDoor > 0.8
        } else if (pDoor < 0.2) {
            f.leftDoor = true
        }
        if (f.seenDoor) r?.update(x, f.alpha, model.v, handled = p.phoneState == 2)
        return step
    }

    /**
     * The transition's probabilities, between standing states and the rest, each weighed by
     * the rumble's AR(1) observation on the step (not the re-anchor's).
     */
    private fun arWeighed(obs: RumbleLive.Obs): Pair<DoubleArray, DoubleArray> {
        val af = DoubleArray(dmus.size) { rumble!!.factor(obs, dmus[it]) }
        return DoubleArray(sP.size) { sP[it] * af[sDmu[it]] } to DoubleArray(mP.size) { mP[it] * af[mDmu[it]] }
    }

    /**
     * One step: alpha through the transition (probabilities `sp`, `mp`), each speed change
     * weighed by `factor` (null: not weighed), with the re-anchor if a chime is `heard`;
     * times the emissions `b` (not normalised). Also: how much of it re-anchored from a
     * speed no train stops from (before the emissions).
     */
    private fun weighed(
        alpha: DoubleArray, b: DoubleArray, heard: Boolean, factor: DoubleArray?, sp: DoubleArray, mp: DoubleArray,
    ): Pair<DoubleArray, Double> {
        val a = DoubleArray(n)
        val stay = factor?.get(dv0) ?: 1.0
        for (e in sFrom.indices) a[sTo[e]] += stay * alpha[sFrom[e]] * sp[e]
        if (factor != null) {
            for (e in mFrom.indices) a[mTo[e]] += factor[mDv[e]] * alpha[mFrom[e]] * mp[e]
        } else {
            for (e in mFrom.indices) a[mTo[e]] += alpha[mFrom[e]] * mp[e]
        }
        var jumped = 0.0
        if (heard) {
            val pr = model.p_reanchor
            var into = 0.0
            for (s in 0 until n) {
                val x = alpha[s] * (factor?.get(reDv[s]) ?: 1.0)
                into += x
                if (jump[s]) jumped += x
            }
            for (j in 0 until n) a[j] *= 1 - pr
            a[model.open_chime_state] += pr * into
        }
        for (j in 0 until n) a[j] *= b[j]
        return a to jumped
    }

    /** Emission likelihoods from log emissions, scaled to a maximum of 1. */
    private fun likelihoods(lb: DoubleArray): DoubleArray {
        val top = lb.max()
        return DoubleArray(lb.size) { exp(lb[it] - top) }
    }

    private fun normalised(x: DoubleArray): DoubleArray {
        val total = x.sum()
        return if (total > 0) DoubleArray(x.size) { x[it] / total } else model.prior.copyOf()
    }

    /**
     * The distance a second at this belief adds to a leg: its mean speed, or none if the
     * train is more likely standing.
     */
    private fun travelled(alpha: DoubleArray): Double {
        var moving = 0.0
        var mean = 0.0
        for (k in nSt until n) { moving += alpha[k]; mean += alpha[k] * model.v[k] }
        return if (moving < 0.5) 0.0 else mean
    }

    private fun summarise(alpha: DoubleArray, second: Int): Belief {
        val b = Belief(second = second)
        var m2 = 0.0
        b.modeP = DoubleArray(6)
        b.regimeP = DoubleArray(nR)
        b.speedHist = FloatArray(ceil(model.v.max()).toInt() + 1)
        b.speedStep = model.dv
        b.speedP = DoubleArray(roundHalfAway(model.v.max() / model.dv).toInt() + 1)
        var mean = 0.0
        var moving = 0.0
        for (k in 0 until n) {
            mean += alpha[k] * model.v[k]
            m2 += alpha[k] * model.v[k] * model.v[k]
            b.modeP[model.mode[k]] += alpha[k]
            b.speedP[roundHalfAway(model.v[k] / model.dv).toInt()] += alpha[k]
            if (k >= nSt) {
                b.speedHist[model.v[k].toInt()] += alpha[k].toFloat()
                b.regimeP[(k - nSt) / nV] += alpha[k]
                moving += alpha[k] * model.v[k]
            }
        }
        b.speedMean = mean
        b.speedSd = kotlin.math.sqrt(max(m2 - mean * mean, 0.0))
        b.pStanding = 1 - b.modeP[0]
        b.speedMoving = moving
        if (b.modeP[0] > 0) {
            for (r in 0 until nR) b.regimeP[r] /= b.modeP[0]
            b.speedMoving /= b.modeP[0]
        }
        return b
    }

    /**
     * Which trip this is ([RideTimetable.trip]), from the stops in the most likely explanation
     * and when their doors closed, once the position is confident.
     */
    private fun trip(b: Belief): Pair<Belief.Trip, List<Belief.Scheduled>> {
        val timetable = timetable
        if (timetable == null || timetable.trips.isEmpty()) return Belief.Trip.Missing to emptyList()
        val place = b.place
        if (place == null || place.confidence <= 0.9) return Belief.Trip.NotYetKnown to emptyList()
        if (timetable.onlyUnknown(stationLayer.patternP)) return Belief.Trip.UnknownPattern to emptyList()
        val stations = model.track.stations
        val stops = b.stopLog.mapNotNull { s ->
            val name = s.station ?: return@mapNotNull null
            val i = stations.indexOf(name).takeIf { it >= 0 } ?: return@mapNotNull null
            val closed = s.closed ?: return@mapNotNull null
            RideTimetable.Closed(i, timetable.started + closed)
        }
        val trip = timetable.trip(stationLayer.patternP, stops) ?: return Belief.Trip.NoneFits to emptyList()
        return Belief.Trip.Named(trip.name) to trip.stops.indices.map { Belief.Scheduled(stations[trip.stops[it]], trip.departures[it]) }
    }

    /** The stops so far, with the door chimes heard around each and its station. */
    private fun stopLog(): List<Belief.Stop> {
        val names = stationLayer.pathNames()
        return stopTimes.indices.map { k ->
            val lo = stopStood[k] - 5
            val hi = if (k + 1 < stopTimes.size) stopStood[k + 1] - 5 else Int.MAX_VALUE
            val opened = openEdges.firstOrNull { it >= lo && it < hi }
            val closed = closeEdges.firstOrNull { it >= (opened ?: lo) && it < hi }
            Belief.Stop(stopTimes[k], stopStood[k], opened, closed, if (k < names.size) names[k] else null, stopLeft[k])
        }
    }

    /**
     * Adds log p(line spectrum | speed) - log p(no lines) to the moving states (every
     * regime alike), scaled so that it says which speed, never whether moving. Returns it
     * per speed.
     */
    private fun addComb(c: Model.Comb, spec: FloatArray, lb: DoubleArray): DoubleArray {
        val ll = DoubleArray(nV)
        /** The spectrum max-pooled over `extra` more bins each side (into `into`). */
        fun pooled(extra: Int, into: FloatArray): FloatArray {
            if (extra <= 0) return spec
            Filters.maximum(spec, 2 * extra + 1, into)
            return into
        }
        /** Which prominence bin `z` is in (numpy's digitize). */
        fun bin(z: Float, edges: DoubleArray): Int {
            var k = 0
            while (k < edges.size && z.toDouble() >= edges[k]) k += 1
            return k
        }
        val buffer = FloatArray(spec.size)
        for (p in c.partials) {
            val s = pooled(p.extra, buffer)
            for (v in 0 until nV) if (p.bin[v] >= 0) ll[v] += p.table[p.band[v]][bin(s[p.bin[v]], c.z_edges)]
        }
        val top = ll.max()
        var mean = 0.0
        for (v in 0 until nV) mean += exp(ll[v] - top)
        val norm = top + ln(mean / nV)
        for (v in 0 until nV) {
            ll[v] -= norm
            for (r in 0 until nR) lb[nSt + r * nV + v] += ll[v]
        }
        return ll
    }

    /** How well a line-spectrum likelihood (per speed) backs speed `v`: its best value within 1 m/s. */
    private fun evidence(rel: DoubleArray, v: Double): Double {
        val k = roundHalfAway(v / model.dv).toInt() - 1
        val r = (1 / model.dv).toInt()
        var best = Double.NEGATIVE_INFINITY
        for (i in max(k - r, 0)..min(max(k + r, 0), nV - 1)) best = max(best, rel[i])
        return best
    }

    private fun addLevel(q: Model.Level, x: Double, lb: DoubleArray) {
        for (k in 0 until n) {
            val z = (x - q.mu[k]) / q.sd
            lb[k] += q.weight * ln((1 - model.level_outlier) * exp(-0.5 * z * z) + model.level_outlier * model.level_floor)
        }
    }
}

/**
 * Takes the steady lines out of a line spectrum (features/comb.py, subtract_background):
 * per bin, the excess power over the floor less a percentile of it over a window of
 * earlier seconds, clipped at 0. Feed it every second's spectrum, in order.
 */
class SteadyLines {
    private val past = ArrayList<FloatArray>()  // excess power of the recent seconds, oldest first
    private var count = 0  // seconds seen

    fun removeSteady(spec: FloatArray, s: Model.Steady): FloatArray {
        val e = FloatArray(spec.size) { max(10f.pow(spec[it] / 10) - 1, 0f) }
        // the background of second t is seconds [hi - window, hi), hi = t - gap + 1
        val t = count
        val hi = max(t - s.gap + 1, 0)
        val lo = max(hi - s.window, 0)
        val out = spec.copyOf()
        if (hi > 0) {
            val rows = past.subList(past.size - (t - lo), past.size - (t - hi))
            val m = rows.size
            val col = FloatArray(m)
            for (k in e.indices) {
                for ((i, r) in rows.withIndex()) col[i] = r[k]
                col.sort()
                val pos = s.percentile / 100 * (m - 1).toDouble()
                val i = pos.toInt()
                val frac = (pos - i).toFloat()
                val bg = (if (i + 1 < m) col[i] + (col[i + 1] - col[i]) * frac else col[i]).toDouble()
                out[k] = (10 * log10(1 + max(e[k].toDouble() - bg, 0.0))).toFloat()
            }
        } else {
            for (k in e.indices) out[k] = (10 * log10(1 + e[k].toDouble())).toFloat()
        }
        past.add(e)
        if (past.size > s.window + s.gap) past.removeAt(0)
        count += 1
        return out
    }
}
