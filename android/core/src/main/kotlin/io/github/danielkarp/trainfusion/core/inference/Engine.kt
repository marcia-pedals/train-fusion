package io.github.danielkarp.trainfusion.core.inference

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
 * emissions (with sensor band-power gates and 0.5-1.5 Hz sway) -> one forward step of the
 * 4-stopped / 4-regime HMM over (mode, regime, speed), weighed by the along-track
 * acceleration and AR(1) rumble -> coupled 1 Hz Rao-Blackwellized particle filter
 * ([OnlinePF], Stations.kt) with 1-leg causal stop-time rewind. Only the past is used.
 * A port of ios/TrainRecorder/Inference/Engine.swift.
 */
class InferenceEngine(
    val model: Model,
    val options: Options = Options(),
    deviceMotion: Boolean = true,
    private val timetable: RideTimetable? = null,
) {
    data class Options(
        val accel: Boolean = true,
        val gyroYaw: Boolean = true,
        val heading: Boolean = true,
    ) {
        companion object {
            val causal = Options(gyroYaw = false)
            val exact = Options(accel = false, gyroYaw = false, heading = false)
        }
    }

    private class Filter(
        var alpha: DoubleArray,
        var tracker: AlongLive? = null,
        var from: Pending? = null,
        var rumble: RumbleLive?,
        var seenDoor: Boolean = false,
        var leftDoor: Boolean = false,
        var jumpedOpen: Double = 0.0,
        var jumpedClose: Double = 0.0,
    ) {
        fun copy() = Filter(
            alpha.copyOf(), tracker?.copy(), from, rumble?.copy(),
            seenDoor, leftDoor, jumpedOpen, jumpedClose,
        )
    }

    private class Step(
        var b: DoubleArray,
        var factor: FloatArray? = null,
        var known: Boolean = false,
        var axis: Vec3? = null,
        var isStop: Boolean = false,
        var yawCross: Double? = null,
        var across: Double? = null,
        var uFrame: Vec3? = null,
        var reading: Double? = null,
        var ar: RumbleLive.Obs? = null,
    )

    private class Pending(
        val frame: Frame,
        val lbPrompt: DoubleArray,
        val phoneState: Int,
        val swayDb: Double,
        val toneRel: DoubleArray,
        val toneSteady: FloatArray,
        val heard: Int,
        val heardSmooth: Int,
        val along: AlongSecond,
    )

    private class Kept(
        val alpha: FloatArray,
        val b: FloatArray,
        val lbBase: FloatArray,  // nSt + nV log emissions (no rumble/tone-gate)
        val toneRel: FloatArray,  // nV motor tone relative log-likelihood
        val rumbleDb: Double,
        val heard: Int,
        val heardOnline: Int,
        val factor: FloatArray?,
        val ar: RumbleLive.Obs?,
        val v: Double, val vSd: Double, val running: Double, val pStopped: Double,
    )

    private class Second(
        val along: AlongSecond,
        val heading: TravelHeading.Second,
        var yawCross: Double? = null,
        var axis: Vec3? = null,
        var isStop: Boolean = false,
    ) {
        constructor(p: Pending) : this(
            p.along,
            TravelHeading.Second(p.frame.liveQ, p.frame.attitude, p.frame.magAccuracy),
        )

        fun leftBy(step: Step) = Second(
            along,
            TravelHeading.Second(heading.liveQ, heading.attitude, heading.magAccuracy, step.uFrame),
            step.yawCross, step.axis, step.isStop,
        )
    }

    class AccelSpec(val second: Int, val spec: FloatArray, val steady: FloatArray)
    class Settled(val second: Int, val v: Double, val moving: Double)
    class Tracked(val second: Int, val u: Vec2, val known: Boolean, val yawCross: Double?)

    val features = FeatureExtractor(model, deviceMotion)
    private val along = AlongConstants(model.along)
    private val n = model.n
    private val nSt = model.n_stopped
    private val nV = model.n_v
    private val nR = model.n_r
    private val sFrom: IntArray
    private val sTo: IntArray
    private val sP: DoubleArray
    private val mFrom: IntArray
    private val mTo: IntArray
    private val mP: DoubleArray
    private val mDv: IntArray
    private val dvs: DoubleArray
    private val reDv: IntArray
    private val dv0: Int
    private val openStays: Int
    private val closeStays: Int
    private val door = intArrayOf(model.open_chime_state, model.open_state, model.close_chime_state)
    private val jump: BooleanArray
    private val stateToVGrid = IntArray(n) { k -> if (k < nSt) 0 else 1 + (k - nSt) % nV }
    private val rumble: RumbleLive?
    private val dmus: DoubleArray
    private val sDmu: IntArray
    private val mDmu: IntArray
    private var settled: Filter
    private val pending = ArrayList<Pending>()
    private var lastPrepared: Pending? = null
    private val toneRecent = ArrayList<Double>()
    private val wheelRecent = ArrayList<Double?>()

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

    private var lastWheel: Belief.Spectrum? = null
    var spectra: ((tone: FloatArray?, accel: FloatArray?) -> Unit)? = null

    private val toneHistory = SteadyLines()
    private val accelHistory = SteadyLines()

    private val chimeRun = doubleArrayOf(0.0, 0.0)
    private var firstHeard: Int? = null

    private val kept = ArrayList<Kept>()
    private val seconds = ArrayList<Second>()
    private val run = arrayListOf(0.0)
    private val wasStanding = ArrayList<Boolean>()
    private val distNow = arrayListOf(0.0)

    private val stopTimes = ArrayList<Int>()
    private val stopStood = ArrayList<Int>()
    private val stopLeft = ArrayList<Int?>()
    private val legs = ArrayList<Double>()
    private val openEdges = ArrayList<Int>()
    private val closeEdges = ArrayList<Int>()
    private var openArmed = true
    private var closeArmed = true
    private var since = 0.0

    private val pf: OnlinePF
    private class StopCkpt(val tChk: Int, val snap: OnlinePF.Snapshot)
    private class PendingRewind(val tDoor: Int, val tRw: Int)
    private var stopCkpt: StopCkpt? = null
    private var pendingRewind: PendingRewind? = null

    // The stops at 10 Hz (StopEvents.kt), and what this model believed a second ago, which is
    // all of it that they may use
    private class SecondAgo(val context: StopEventFilter.Context, val speed: Double, val served: Double, val liveOK: Boolean)
    private val stopEvents = StopEventFilter(model)
    val stopTimeline = StopTimeline(model)
    private var secondAgo = SecondAgo(StopEventFilter.Context(), 0.0, 0.0, false)

    companion object {
        private const val EVIDENCE_SPAN = 5
        private const val REANCHOR_OPEN = 1
        private const val REANCHOR_CLOSE = 2
        const val MAX_TRAJECTORY_SAMPLES = 10_000

        private fun ramp(x: Double, bounds: DoubleArray): Double {
            val w = (x - bounds[0]) / (bounds[1] - bounds[0])
            return if (w <= 0.0) 0.0 else if (w >= 1.0) 1.0 else w
        }
    }

    init {
        val dvIndex = HashMap<Double, Int>()
        val dvList = ArrayList<Double>()
        fun index(d: Double): Int {
            val key = if (d == 0.0) 0.0 else d
            dvIndex[key]?.let { return it }
            dvIndex[key] = dvList.size
            dvList.add(key)
            return dvList.size - 1
        }
        val sf = ArrayList<Int>(); val st = ArrayList<Int>(); val sp = ArrayList<Double>()
        val mf = ArrayList<Int>(); val mt = ArrayList<Int>(); val mp = ArrayList<Double>(); val md = ArrayList<Int>()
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
        closeStays = sf.indices.first { sf[it] == model.close_chime_state && st[it] == model.close_chime_state }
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
        val useYaw = options.accel || options.gyroYaw
        pf = OnlinePF(
            model, timetable?.patterns,
            useYaw = useYaw, useGyroYaw = options.gyroYaw, useHeading = options.heading,
            yawFeedback = options.accel && options.gyroYaw,
        )
    }

    fun process(): List<Belief> {
        val out = ArrayList<Belief>()
        while (true) {
            val b = processNext() ?: break
            out.lastOrNull()?.track = null
            out.add(b)
        }
        return out
    }

    fun processNext(): Belief? {
        if (!features.promptReady) return null
        val frame = features.makePromptFrame()
        val tWall = frame.second
        lastFrame = frame
        spectra?.invoke(frame.toneSpec, null)

        if (pf.tChime0 == null) {
            val s = model.stations
            val chMin = s.getValue("START_CHIME_MIN")
            val chS = s.getValue("START_CHIME_S")
            for ((k, x) in listOf(frame.openChime, frame.closeChime).withIndex()) {
                chimeRun[k] = if (x.toDouble() >= chMin) chimeRun[k] + x.toDouble() else 0.0
                if (chimeRun[k] >= chS) pf.tChime0 = tWall
            }
        }

        val prepared = prepare(frame)
        lastPrepared = prepared
        lastToneSteady = prepared.toneSteady
        pending.add(prepared)

        while (features.lateReady && pending.isNotEmpty()) {
            val spec = features.makeAccelSpec()
            settle(pending.removeAt(0), spec, features.accelRaw, tWall)
        }

        val sNow = kept.size - 1
        val rw = pendingRewind
        if (pf.active && rw != null && tWall >= rw.tRw) {
            pendingRewind = null
            val ckpt = stopCkpt
            if (ckpt != null && sNow > ckpt.tChk) {
                rewindLastLeg(ckpt.tChk, ckpt.snap, sNow, rw.tDoor, tWall)
                stopCkpt = StopCkpt(sNow, pf.snapshot())
            }
        }

        // Roll unsettled tail on a snapshot of settled + PF (no resampling, no stop recording)
        val pfSaved = pf.snapshot()
        val now = settled.copy()
        val runNow = ArrayList(run)
        var ahead = 0.0
        var reading: Double? = null
        val pendingSteps = ArrayList<Step>(pending.size)
        val tailSeconds = ArrayList<AlongSecond>(pending.size)

        for (p in pending) {
            val tCur = p.frame.second
            val step = if (tCur == 0) {
                advance(now, p.lbPrompt, p, null).also { pf.observeFrame0(now.alpha, recordStops = false) }
            } else {
                val prevAlong = tailSeconds.lastOrNull() ?: seconds[tCur - 1].along
                val prev2Along = if (tailSeconds.size >= 2) {
                    tailSeconds[tailSeconds.size - 2]
                } else if (tCur - 2 >= 0) {
                    if (tCur - 2 < seconds.size) seconds[tCur - 2].along else tailSeconds.firstOrNull()
                } else null
                val gy = pf.causalGyroYaw(prev2Along, prevAlong, p.along)
                advance(now, p.lbPrompt, p) { alPre, vPrev, known, across, uFrame ->
                    val hdg = if (options.heading && known && uFrame != null) {
                        TravelHeading.compass(uFrame, prevAlong.liveQ, frameAttitude(tCur - 1), frameMagAcc(tCur - 1), model)
                    } else null
                    val res = pf.advance(
                        tCur - 1, vPrev, alPre, p.phoneState == 2, gy,
                        if (known) across else null, hdg, doResample = false, recordStops = false,
                    )
                    res.alpha to res.yawFactorV
                }.also { pf.maybeActivate(tCur, now.alpha, recordStops = false) }
            }
            tailSeconds.add(p.along)
            reading = step.reading
            pendingSteps.add(step)
            val ran = travelled(now.alpha)
            runNow.add(runNow.last() + ran)
            val lastStop = stopTimes.lastOrNull()
            if (lastStop != null && tCur > lastStop) ahead += ran
        }
        val pfSum = pf.summary(5)
        val trackPos = pf.positions(stopTimes, runNow.toDoubleArray())
        pf.restore(pfSaved, restoreRng = true)

        val b = summarise(now.alpha, tWall)
        val stand = b.modeP[0] < 0.5
        wasStanding.add(stand)
        distNow.add(distNow.last() + b.speedMean)

        if (stopTimes.isNotEmpty()) {
            val lastIdx = stopTimes.size - 1
            if (tWall > stopTimes[lastIdx] && !stand && stopLeft[lastIdx] == null) {
                stopLeft[lastIdx] = tWall
            }
        }
        val pOpen = now.alpha[model.open_chime_state]
        val pClose = now.alpha[model.close_chime_state]
        if (openArmed && pOpen > 0.5) { openArmed = false; openEdges.add(tWall) } else if (pOpen < 0.1) openArmed = true
        if (closeArmed && pClose > 0.5) { closeArmed = false; closeEdges.add(tWall) } else if (pClose < 0.1) closeArmed = true

        followStop(frame, now, b, pfSum)

        b.phoneState = prepared.phoneState
        b.accelInUse = pendingSteps.lastOrNull()?.known ?: false
        b.accelReading = if (b.accelInUse) reading else null
        b.accelDial = now.tracker?.dial(frame.liveQ, tWall + 0.5)
        b.stops = stopTimes.size
        b.legs = legs.toList()
        b.distanceSinceStop = since + ahead
        b.stations = pfSum.stations
        b.patterns = pf.patterns.zip(pfSum.patternP.toList()).map { (pat, p) ->
            Belief.Pattern(pat.name, pat.route, pat.direction == 0, pat.isUnknown, p)
        }
        b.pReal = pfSum.pReal
        b.place = pfSum.place
        b.stopLog = stopLog(pfSum.pathNames, tWall)
        b.standing = standing(b)
        b.track = Track(
            1.0, trackPos?.asList(),
            pfSum.pathDirection?.let { model.track.stationM(southbound = it == 0) } ?: emptyList(),
            model.track.stations, b.place?.confidence ?: 0.0,
        )
        b.trainPositionP = pfSum.deltaHist
        b.trainPositionMean = pfSum.deltaMean
        b.trainPositionSd = pfSum.deltaSd
        b.trainPositionMaxM = model.pf.DELTA_MAX_M
        b.trackPositionM = pfSum.sMean
        val (trip, schedule) = trip(b, pfSum.patternP)
        b.trip = trip
        b.schedule = schedule
        (pending.lastOrNull() ?: lastPrepared)?.let { p ->
            toneRecent.add(evidence(p.toneRel, b.speedMean))
            if (toneRecent.size > EVIDENCE_SPAN) toneRecent.removeAt(0)
        }
        b.toneEvidence = if (toneRecent.isEmpty()) null else toneRecent.sum() / toneRecent.size
        val wheel = wheelRecent.filterNotNull()
        b.wheelEvidence = if (wheelRecent.lastOrNull() == null || wheel.isEmpty()) null else wheel.sum() / wheel.size
        b.levels = levels(frame, prepared.swayDb, now.alpha, if (now.seenDoor) now.rumble?.delta else null, prepared.phoneState)
        b.tone = Belief.Spectrum(
            tWall, prepared.toneSteady, frame.toneRaw, model.dsp.fs.toDouble() / model.dsp.tone.nfft,
            combLines(model.tone, b.speedMoving).map { it * model.dsp.fs / model.dsp.tone.nfft }, b.speedMoving, b.modeP[0], true,
        )
        b.wheel = lastWheel
        return b
    }

    /**
     * Take the second's ten ticks into the stop events and instances, and tell those where the
     * train is. now: the filter after this second; b: its belief.
     */
    private fun followStop(frame: Frame, now: Filter, b: Belief, where: OnlinePF.Summary) {
        var c = secondAgo.context
        // gravity and the heading as the step out of the second before left them
        val k = now.tracker
        if (k != null && secondAgo.liveOK) c = c.copy(gravity = k.gHat, gravityVar = k.P, forward = if (k.locked) k.uFrame else null)
        for (tick in frame.ticks) {
            val tail = stopEvents.step(tick, c)
            stopTimeline.step(stopEvents.tick, tail, secondAgo.speed, secondAgo.served)
        }
        val known = pf.active && (where.sSd ?: Double.POSITIVE_INFINITY) < 200
        stopTimeline.locate(where.served, if (known) where.near else null, where.nearest)

        val q = model.stop_events.constants
        var fast = 0.0
        var chimeFast = 0.0
        var stopped = 0.0
        for (s in 0 until n) {
            if (model.v[s] >= q.V_FAST) fast += now.alpha[s]
            if (model.v[s] >= q.V_CHIME_FAST) chimeFast += now.alpha[s]
            if (s < nSt) stopped += now.alpha[s]
        }
        val next = StopEventFilter.Context(pFast = fast, pChimeFast = chimeFast, pStopped = stopped,
            rumbleOffset = if (now.seenDoor) now.rumble?.delta else null)
        secondAgo = SecondAgo(next, b.speedMean, where.served, frame.liveOK)
    }

    /** The stop the train is standing at or has just left, named as the stop log has it if it is in there yet. */
    private fun standing(b: Belief): Belief.Standing? {
        val s = stopTimeline.shown((b.second + 1).toDouble()) ?: return null
        val i = b.stopLog.indexOfLast { it.instance?.id == s.instance.id }
        val station = b.stopLog.getOrNull(i)?.station
        val place = b.place
        if (station != null && place != null && place.last == station) {
            return Belief.Standing(s.instance, station, place.confidence, i + 1)
        }
        return Belief.Standing(s.instance, s.place?.station, s.place?.p ?: 0.0, if (i >= 0) i + 1 else b.stopLog.size + 1)
    }

    private fun frameAttitude(t: Int): Quat? {
        if (t < seconds.size) return seconds[t].heading.attitude
        val idx = t - seconds.size
        return if (idx in pending.indices) pending[idx].frame.attitude else null
    }

    private fun frameMagAcc(t: Int): Int? {
        if (t < seconds.size) return seconds[t].heading.magAccuracy
        val idx = t - seconds.size
        return if (idx in pending.indices) pending[idx].frame.magAccuracy else null
    }

    private fun syncStops() {
        while (stopTimes.size < pf.tStops.size) {
            val tStop = pf.tStops[stopTimes.size]
            var stood = tStop
            if (tStop < wasStanding.size && wasStanding[tStop]) {
                while (stood > 0 && wasStanding[stood - 1]) stood -= 1
            }
            stopTimes.lastOrNull()?.let { prev ->
                val dPrev = if (prev < distNow.size) distNow[prev] else distNow.last()
                val dCur = if (tStop < distNow.size) distNow[tStop] else distNow.last()
                legs.add(max(dCur - dPrev, 0.0))
            }
            stopTimes.add(tStop)
            stopStood.add(stood)
            stopLeft.add(null)
            since = 0.0
        }
    }

    private fun levels(f: Frame, swayDb: Double, alpha: DoubleArray, rumble: Double?, phoneState: Int): List<Belief.Level> {
        fun level(name: String, key: String, x: Double, offset: Double?, used: Boolean): Belief.Level? {
            val q = model.level[key] ?: return null
            val lo = q.mu.min()
            val hi = q.mu.max()
            if (offset == null) return Belief.Level(name, x, null, q.sd, false, (x - 12)..(x + 12))
            var e = 0.0
            for (k in 0 until n) e += alpha[k] * q.mu[k]
            return Belief.Level(name, x, e + offset, q.sd, used, (lo + offset - 8)..(hi + offset + 8))
        }
        val swayKey = if (phoneState == 0) "sway" else if (model.level["sway_held"] != null) "sway_held" else "sway"
        return listOfNotNull(
            level("Vib", "vib", f.vibDb.toDouble(), 0.0, phoneState == 0),
            level("Sway", swayKey, swayDb, 0.0, phoneState < 2),
            level("Rumble", "rumble", f.rumbleDb.toDouble(), rumble, rumble != null),
        )
    }

    private fun combLines(c: Model.Comb, speed: Double): List<Double> {
        val v = min(max(roundHalfAway(speed / model.dv).toInt() - 1, 0), nV - 1)
        return c.partials.map { it.bin[v] }.filter { it >= 0 }.map { it.toDouble() }
    }

    private fun toneRumbleGate(rumbleDb: Double, offset: Double): Double =
        if (!rumbleDb.isFinite()) 1.0 else ramp(rumbleDb - offset, model.power_gates.tone_rumble_db)

    private fun prepare(f: Frame): Pending {
        val g = f.gyroRms.toDouble()
        val state = if (g < model.phone.resting_max) 0 else if (g < model.phone.held_max) 1 else 2
        val swayDb = AlongPrefix.swayDb(f.swayCov)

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
        val toneRel = addComb(model.tone, toneSteady, lb, 1.0)
        if (state == 0) {
            model.level["vib"]?.let { addLevel(it, f.vibDb.toDouble(), lb) }
            model.level["sway"]?.let { addLevel(it, swayDb, lb) }
        } else if (state == 1) {
            model.level["sway_held"]?.let { addLevel(it, swayDb, lb) }
        }
        var heard = 0
        if (f.openChime.toDouble() >= model.chime_edges[0]) heard = heard or REANCHOR_OPEN
        if (f.closeChime.toDouble() >= model.chime_edges[0]) heard = heard or REANCHOR_CLOSE
        if (heard != 0 && f.second > 0 && firstHeard == null) firstHeard = f.second
        val heardSmooth = if (heard != 0 && f.second > 0 && f.second <= firstHeard!! + 20) heard else 0

        val before = lastPrepared
        val strong = model.along.getValue("CHIME_STRONG")
        val open = f.openChime.toDouble()
        val close = f.closeChime.toDouble()
        val along = AlongSecond(
            acc = f.accLive, liveQ = f.liveQ, liveOK = f.liveOK, sway = f.swayCov, turning = 10.0.pow(g),
            phone = state, phoneBefore = before?.phoneState ?: state,
            turnedBy = before?.let { f.liveQ * it.frame.liveQ.conjugate },
            opening = open >= strong && (before?.frame?.openChime ?: 0f).toDouble() >= strong,
            closing = close >= strong && (before?.frame?.closeChime ?: 0f).toDouble() >= strong,
        )
        return Pending(f, lb, state, swayDb, toneRel, toneSteady, heard, heardSmooth, along)
    }

    private fun settle(p: Pending, accelSpec: FloatArray, raw: FloatArray, tWall: Int) {
        val t = p.frame.second
        spectra?.invoke(null, accelSpec)
        val steady = accelHistory.removeSteady(accelSpec, model.steady.getValue("accel"))
        lastAccelSpec = AccelSpec(t, accelSpec, steady)
        val lb = p.lbPrompt.copyOf()
        var wheelRel: DoubleArray? = null
        val comb = if (p.phoneState < 2) model.wheel else null
        if (comb != null) {
            val gate = if (p.phoneState == 0) {
                ramp(p.frame.vibDb.toDouble(), model.power_gates.wheel_vib_db)
            } else {
                ramp(p.swayDb, model.power_gates.wheel_sway_db)
            }
            wheelRel = addComb(comb, steady, lb, gate)
        }
        val step = if (t == 0) {
            advance(settled, lb, p, null).also {
                if (pf.observeFrame0(settled.alpha, recordStops = true)) {
                    stopCkpt = StopCkpt(0, pf.snapshot())
                    syncStops()
                }
            }
        } else {
            val gy = pf.causalGyroYaw(if (t >= 2) seconds[t - 2].along else null, seconds[t - 1].along, p.along)
            advance(settled, lb, p) { alPre, vPrev, known, across, uFrame ->
                val hdg = if (options.heading && known && uFrame != null) {
                    TravelHeading.compass(
                        uFrame, seconds[t - 1].heading.liveQ, seconds[t - 1].heading.attitude,
                        seconds[t - 1].heading.magAccuracy, model,
                    )
                } else null
                val res = pf.advance(
                    t - 1, vPrev, alPre, p.phoneState == 2, gy,
                    if (known) across else null, hdg, doResample = true, recordStops = true,
                )
                if (res.hadMovedDoor) {
                    pendingRewind = PendingRewind(t, max(t + model.pf.REWIND_DELAY_S.toInt(), tWall))
                }
                syncStops()
                res.alpha to res.yawFactorV
            }.also {
                if (pf.maybeActivate(t, settled.alpha, recordStops = true)) {
                    stopCkpt = StopCkpt(t, pf.snapshot())
                    syncStops()
                }
            }
        }
        val b = summarise(settled.alpha, t)
        val hzPerBin = 100.0 / model.dsp.accel.nfft
        lastWheel = Belief.Spectrum(
            t, steady, raw, hzPerBin,
            model.wheel?.let { c -> combLines(c, b.speedMoving).map { it * hzPerBin } } ?: emptyList(),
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
        kept.add(keep(settled.alpha, step, p, lb))
        val lastStop = stopTimes.lastOrNull()
        val ran = travelled(settled.alpha)
        run.add(run.last() + ran)
        if (lastStop != null && t > lastStop) since += ran
    }

    private fun keep(alpha: DoubleArray, step: Step, p: Pending, lbBase: DoubleArray): Kept {
        var v = 0.0; var v2 = 0.0; var running = 0.0; var pStop = 0.0
        for (k in 0 until n) {
            v += alpha[k] * model.v[k]
            v2 += alpha[k] * model.v[k] * model.v[k]
            if (model.v[k] >= 3) running += alpha[k]
            if (k < nSt) pStop += alpha[k]
        }
        val nEmit = nSt + nV
        return Kept(
            FloatArray(n) { alpha[it].toFloat() }, FloatArray(n) { step.b[it].toFloat() },
            FloatArray(nEmit) { lbBase[it].toFloat() },
            FloatArray(nV) { p.toneRel[it].toFloat() },
            p.frame.rumbleDb.toDouble(),
            p.heardSmooth, p.heard, step.factor, step.ar, v, sqrt(max(v2 - v * v, 0.0)), running, pStop,
        )
    }

    private fun rewindLastLeg(tChk: Int, snapChk: OnlinePF.Snapshot, sNow: Int, tDoorRw: Int, tRw: Int) {
        val pfSaved = pf.snapshot()
        val now = settled.copy()
        val tailKept = ArrayList<Kept>(pending.size)
        val tailSeconds = ArrayList<Second>(pending.size)
        val tailSteps = ArrayList<Step>(pending.size)
        val tailAlongs = ArrayList<AlongSecond>(pending.size)

        for (p in pending) {
            val tCur = p.frame.second
            val prevAlong = tailAlongs.lastOrNull() ?: seconds[tCur - 1].along
            val prev2Along = if (tailAlongs.size >= 2) {
                tailAlongs[tailAlongs.size - 2]
            } else if (tCur - 2 >= 0) {
                if (tCur - 2 < seconds.size) seconds[tCur - 2].along else tailAlongs.firstOrNull()
            } else null
            val gy = pf.causalGyroYaw(prev2Along, prevAlong, p.along)
            val step = advance(now, p.lbPrompt, p) { alPre, vPrev, known, across, uFrame ->
                val hdg = if (options.heading && known && uFrame != null) {
                    TravelHeading.compass(uFrame, prevAlong.liveQ, frameAttitude(tCur - 1), frameMagAcc(tCur - 1), model)
                } else null
                val res = pf.advance(
                    tCur - 1, vPrev, alPre, p.phoneState == 2, gy,
                    if (known) across else null, hdg, doResample = false, recordStops = false,
                )
                res.alpha to res.yawFactorV
            }
            pf.maybeActivate(tCur, now.alpha, recordStops = false)
            tailAlongs.add(p.along)
            tailSteps.add(step)
            tailSeconds.add(Second(p))
            tailKept.add(keep(now.alpha, step, p, p.lbPrompt))
        }
        val rTailOff = if (now.seenDoor) now.rumble?.delta else null
        val rTailVar = now.rumble?.offsetVar ?: 0.0
        pf.restore(pfSaved, restoreRng = true)

        val allSeconds = ArrayList<Second>(seconds.size + tailSeconds.size)
        allSeconds.addAll(seconds)
        for ((idx, sec) in tailSeconds.withIndex()) {
            val tCur = seconds.size + idx
            if (tCur > 0) allSeconds[tCur - 1] = allSeconds[tCur - 1].leftBy(tailSteps[idx])
            allSeconds.add(sec)
        }
        val allKept = ArrayList<Kept>(kept.size + tailKept.size).apply { addAll(kept); addAll(tailKept) }
        if (allKept.size <= tChk + 1) return

        val reproj = reprojectPrefix(allKept, allSeconds, rTailOff, rTailVar)
        val useKept = reproj?.kept ?: allKept
        val gammaLeg = smoothRange(useKept, tChk, sNow - tChk + 1)

        val liveInDoor = pf.inDoorCycle
        val liveStand = pf.standSCnt
        val liveHadDoor = pf.hadDoorThisStand
        pf.restore(snapChk, restoreRng = false)
        var vSmPrev = 0.0
        for (s in 0 until n) vSmPrev += gammaLeg[0][s] * model.v[s]
        var rStand = 0
        var rHadDoor = true
        for (tau in tChk until sNow) {
            val gNext = gammaLeg[tau - tChk + 1]
            var pMov = 0.0
            for (s in nSt until n) pMov += gNext[s]
            if (pMov < 0.5) rStand += 1 else { rStand = 0; rHadDoor = false }
            var pDoor = 0.0
            for (s in door) pDoor += gNext[s]
            if (pDoor > 0.5) rHadDoor = true
            val doSilR = (rStand == model.pf.SILENT_STOP_MIN_S.toInt()) && !rHadDoor && (tau + 1 < tDoorRw - 5)
            val ycR = if (reproj != null && tau < reproj.across.size && seconds[tau].along.liveOK) reproj.across[tau] else null
            val u3R = if (reproj != null && tau < reproj.u3.size) reproj.u3[tau] else null
            val hdgR = if (options.heading && u3R != null) {
                TravelHeading.compass(
                    u3R, seconds[tau].heading.liveQ, seconds[tau].heading.attitude,
                    seconds[tau].heading.magAccuracy, model,
                )
            } else null
            val gyR = pf.causalGyroYaw(if (tau >= 1) seconds[tau - 1].along else null, seconds[tau].along, seconds[tau + 1].along)
            pf.stepCloud(
                vSmPrev, gNext, seconds[tau + 1].along.phone == 2, gyR, ycR, hdgR,
                doDoorSnap = tau + 1 == tDoorRw, doSilentSnap = doSilR,
                doYawFb = false, doResample = true, appendPath = tau + 1 == tDoorRw,
            )
            var vNext = 0.0
            for (s in 0 until n) vNext += gNext[s] * model.v[s]
            vSmPrev = vNext
        }
        pf.inDoorCycle = liveInDoor
        pf.standSCnt = liveStand
        pf.hadDoorThisStand = liveHadDoor
    }

    private class ReprojOut(val kept: List<Kept>, val u3: List<Vec3>, val across: DoubleArray)

    private fun reprojectPrefix(
        keptIn: List<Kept>, seconds: List<Second>, rOff: Double?, rVar: Double,
    ): ReprojOut? {
        val steps = keptIn.size - 1
        if (!options.accel || steps < model.reproject_min_t) return null
        val signed = List(steps) { seconds[it].heading.uFrame }
        val isSigned = signed.any { it != null }
        val s = seconds.map { it.along }
        val u = AlongPrefix.fill(if (isSigned) signed else List(steps) { seconds[it].axis }, s) ?: return null
        val isStop = BooleanArray(seconds.size) { seconds[it].isStop }
        isStop[steps] = isStop[steps - 1]
        val vArr = DoubleArray(keptIn.size) { keptIn[it].v }
        val vSdArr = DoubleArray(keptIn.size) { keptIn[it].vSd }
        val stillHold = AlongPrefix.stillHoldMask(along, s, isStop, DoubleArray(keptIn.size) { keptIn[it].pStopped }, vArr, vSdArr)
        val read = AlongPrefix.smooth(
            along, s, isStop, stillHold, u, vArr, vSdArr,
            DoubleArray(keptIn.size) { keptIn[it].running }, flipBelow = if (isSigned) -2.0 else 0.0,
        )

        val bAll = ArrayList<DoubleArray>(keptIn.size)
        val arAll = arrayOfNulls<RumbleLive.Obs>(steps)
        val r = rumble
        if (rOff != null && r != null) {
            for (t in keptIn.indices) {
                val k = keptIn[t]
                val lb = DoubleArray(n)
                for (j in 0 until nSt) lb[j] = k.lbBase[j].toDouble()
                for (rIdx in 0 until nR) {
                    val off = nSt + rIdx * nV
                    for (j in 0 until nV) lb[off + j] = k.lbBase[nSt + j].toDouble()
                }
                val wG = toneRumbleGate(k.rumbleDb, rOff)
                if (wG < 1.0) {
                    val dm = wG - 1.0
                    for (rIdx in 0 until nR) {
                        val off = nSt + rIdx * nV
                        for (j in 0 until nV) lb[off + j] += dm * k.toneRel[j].toDouble()
                    }
                }
                if (r.usesAR) {
                    if (t == 0) r.emit(k.rumbleDb, rOff, rVar)?.let { ll -> for (j in 0 until n) lb[j] += ll[j] }
                } else {
                    r.emit(k.rumbleDb, rOff, rVar)?.let { ll -> for (j in 0 until n) lb[j] += ll[j] }
                }
                bAll.add(likelihoods(lb))
            }
            if (r.usesAR) {
                for (st in 0 until steps) arAll[st] = r.arObs(keptIn[st].rumbleDb, keptIn[st + 1].rumbleDb, rOff, rVar)
            }
        } else {
            for (t in keptIn.indices) bAll.add(DoubleArray(n) { keptIn[t].b[it].toDouble() })
            for (st in 0 until steps) arAll[st] = keptIn[st + 1].ar
        }

        val eps = model.accel.outlier
        val sdOut = model.accel.sd_outlier
        val out = ArrayList<Kept>(keptIn.size)
        var alpha = model.prior
        for (t in keptIn.indices) {
            val k = keptIn[t]
            val b = bAll[t]
            var factor: DoubleArray? = null
            var arObs: RumbleLive.Obs? = null
            if (t == 0) {
                alpha = normalised(DoubleArray(n) { model.prior[it] * b[it] })
            } else {
                val i = t - 1
                val usable = s[i].liveOK && s[t].liveOK
                if (usable) {
                    val a = read.a[i]
                    val sd = read.sd[i]
                    val nudge = eps * exp(-0.5 * (a / sdOut) * (a / sdOut)) / sdOut
                    factor = DoubleArray(dvs.size) {
                        val z = (a - dvs[it]) / sd
                        (1 - eps) * exp(-0.5 * z * z) / sd + nudge
                    }
                }
                arObs = arAll[i]
                val (sp, mp) = arObs?.let { arWeighed(it) } ?: (sP to mP)
                alpha = normalised(weighed(alpha, b, k.heard, factor, sp, mp).first)
            }
            val belief = alpha
            out.add(
                Kept(
                    FloatArray(n) { belief[it].toFloat() }, FloatArray(n) { b[it].toFloat() },
                    k.lbBase, k.toneRel, k.rumbleDb, k.heard, k.heardOnline,
                    factor?.let { f -> FloatArray(f.size) { f[it].toFloat() } }, arObs,
                    k.v, k.vSd, k.running, k.pStopped,
                ),
            )
        }
        return ReprojOut(out, read.u, read.across)
    }

    private fun smoothRange(kept: List<Kept>, base: Int, count: Int): Array<DoubleArray> {
        val end = kept.size - 1
        val out = Array(count) { DoubleArray(0) }
        val beta = DoubleArray(n) { 1.0 }
        val next = DoubleArray(n)
        val gamma = DoubleArray(n)
        val pr = model.p_reanchor
        val openSt = model.open_chime_state
        val closeSt = model.close_chime_state
        for (t in end downTo base) {
            if (t < end) {
                val k = kept[t + 1]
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
                if (k.heard != 0) {
                    val ho = (k.heard and REANCHOR_OPEN) != 0
                    val hc = (k.heard and REANCHOR_CLOSE) != 0
                    val nT = (if (ho) 1 else 0) + (if (hc) 1 else 0)
                    val ys = (if (ho) next[openSt] else 0.0) + (if (hc) next[closeSt] else 0.0)
                    val into = pr * ys
                    val sc = 1.0 - nT * pr
                    for (s in 0 until n) beta[s] = sc * beta[s] + into * (f?.get(reDv[s])?.toDouble() ?: 1.0)
                }
                val top = beta.max()
                if (top > 0) for (s in 0 until n) beta[s] /= top
            }
            if (t - base < count) {
                var total = 0.0
                val a = kept[t].alpha
                for (s in 0 until n) { gamma[s] = a[s].toDouble() * beta[s]; total += gamma[s] }
                out[t - base] = if (total > 0) DoubleArray(n) { gamma[it] / total } else DoubleArray(n) { a[it].toDouble() }
            }
        }
        return out
    }

    private class Smoothed(val v: DoubleArray, val stand: BooleanArray, val dist: DoubleArray)

    private fun smooth(kept: List<Kept>, base: Int): Smoothed {
        if (base >= kept.size) return Smoothed(DoubleArray(0), BooleanArray(0), DoubleArray(0))
        val m = kept.size - base
        val gammas = smoothRange(kept, base, m)
        val v = DoubleArray(m)
        val stand = BooleanArray(m)
        for (i in 0 until m) {
            val g = gammas[i]
            var mean = 0.0
            var moving = 0.0
            for (s in 0 until n) {
                mean += g[s] * model.v[s]
                if (s >= nSt) moving += g[s]
            }
            v[i] = mean
            stand[i] = moving < 0.5
        }
        val dist = DoubleArray(m)
        for (i in 1 until max(m, 1)) dist[i] = dist[i - 1] + if (stand[i - 1]) 0.0 else v[i - 1]
        return Smoothed(v, stand, dist)
    }

    class Trajectory(val stepS: Double, val speedMps: List<Double>, val positionM: List<Double>?)

    class SufficientStats(
        val nStopped: Int,
        val nV: Int,
        val nR: Int,
        val dvs: DoubleArray,
        val realDvIdx: IntArray,
        val steps: List<Step>,
    ) {
        class Step(
            val flags: Int,
            val emit: FloatArray,
            val factor: FloatArray?,
            val arY: Float?,
            val arSd: Float?,
        )
    }

    fun smoothedTrajectory(step: Int = 2): Trajectory? {
        if (step <= 0 || kept.isEmpty()) return null
        val sm = smooth(kept, 0)
        val v = sm.v
        val every = max(step, (v.size + MAX_TRAJECTORY_SAMPLES - 1) / MAX_TRAJECTORY_SAMPLES)
        val pos = pf.positions(stopTimes, sm.dist)
        val speeds = ArrayList<Double>()
        val positions = if (pos != null) ArrayList<Double>() else null
        for (t in 0 until v.size step every) {
            speeds.add(roundHalfAway(v[t] * 100) / 100)
            if (pos != null) positions!!.add(roundHalfAway(pos[t] * 10) / 10)
        }
        return Trajectory(every.toDouble(), speeds, positions)
    }

    fun sufficientStats(): SufficientStats? {
        if (kept.isEmpty()) return null
        val realDvIdx = dvs.indices.filter { dvs[it] >= -along.maxBrakeDv && dvs[it] <= along.maxDv }.toIntArray()
        val nEmit = nSt + nV
        val steps = kept.map { k ->
            var flags = 0
            if ((k.heard and REANCHOR_OPEN) != 0) flags = flags or 0x01
            if ((k.heard and REANCHOR_CLOSE) != 0) flags = flags or 0x20
            if ((k.heardOnline and REANCHOR_OPEN) != 0) flags = flags or 0x08
            if ((k.heardOnline and REANCHOR_CLOSE) != 0) flags = flags or 0x40
            var fac: FloatArray? = null
            val f = k.factor
            if (f != null) {
                flags = flags or 0x02
                if (k.heard != 0 || k.heardOnline != 0) {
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

    private fun advance(
        f: Filter,
        lbIn: DoubleArray,
        p: Pending,
        pfCallback: ((DoubleArray, Double, Boolean, Double?, Vec3?) -> Pair<DoubleArray, DoubleArray?>)?,
    ): Step {
        val lb = lbIn.copyOf()
        val bBase = likelihoods(lb)
        val step = Step(bBase)
        val x = p.frame.rumbleDb.toDouble()
        val from = f.from
        if (from == null) {
            f.alpha = normalised(DoubleArray(n) { f.alpha[it] * bBase[it] })
            f.seenDoor = door.sumOf { f.alpha[it] } > 0.8
            if (f.seenDoor) f.rumble?.update(x, f.alpha, model.v, p.phoneState == 2)
            f.from = p
            return step
        }

        var sp = sP
        var mp = mP
        val r = f.rumble
        val delta = r?.delta
        if (r != null && f.seenDoor && delta != null) {
            val wTone = toneRumbleGate(x, delta)
            var lbChanged = false
            if (wTone < 1.0) {
                val dm = wTone - 1.0
                for (rIdx in 0 until nR) {
                    val off = nSt + rIdx * nV
                    for (j in 0 until nV) lb[off + j] += dm * p.toneRel[j]
                }
                lbChanged = true
            }
            if (r.usesAR) {
                r.arObs(from.frame.rumbleDb.toDouble(), x)?.let { obs ->
                    step.ar = obs
                    val w = arWeighed(obs)
                    sp = w.first; mp = w.second
                }
            } else {
                r.emit(x)?.let { ll ->
                    for (j in 0 until n) lb[j] += ll[j]
                    lbChanged = true
                }
            }
            if (lbChanged) step.b = likelihoods(lb)
        }
        val b = step.b
        val pr = model.p_reanchor
        val openSt = model.open_chime_state
        val closeSt = model.close_chime_state

        var factor: DoubleArray? = null
        val turning = max(from.along.turning, p.along.turning)
        var vPrev = 0.0
        var moving = 0.0
        for (s in nSt until n) { vPrev += f.alpha[s] * model.v[s]; moving += f.alpha[s] }
        if (options.accel && from.along.liveOK) {
            val trk = f.tracker ?: AlongLive(along, model.accel.outlier, model.accel.sd_outlier, dvs, from.along.acc).also { f.tracker = it }
            val read = trk.step(from.frame.second, from.along, p.along, f.seenDoor, vPrev, moving, p.heard != 0)
            factor = read.factor
            step.factor = FloatArray(read.factor.size) { read.factor[it].toFloat() }
            step.known = trk.locked
            step.isStop = trk.isStop
            step.uFrame = trk.uFrame
            step.axis = trk.axisFrame
            step.across = read.across
            if (step.known) {
                step.reading = trk.reading
                if (vPrev > along.crossMinV) step.yawCross = read.across?.let { it / vPrev }
            }
        }

        var plain: DoubleArray? = null
        if (step.known && !step.isStop && turning < along.calmTurning) {
            var fast = 0.0
            for (s in nSt until n) if (model.v[s] >= along.fastV) fast += f.alpha[s]
            if (fast >= 0.9) plain = normalised(weighed(f.alpha, b, p.heard, null, sp, mp).first)
        }

        val (a, jumped) = weighed(f.alpha, b, p.heard, factor, sp, mp)
        val before = f.alpha
        val cN = a.sum()
        val ho = (p.heard and REANCHOR_OPEN) != 0
        val hc = (p.heard and REANCHOR_CLOSE) != 0
        val nT = (if (ho) 1 else 0) + (if (hc) 1 else 0)
        val scale = 1.0 - nT * pr
        val f0 = factor?.get(dv0) ?: 1.0
        val jmass = if (p.heard != 0) pr * jumped else 0.0
        f.jumpedOpen = (f.jumpedOpen * sp[openStays] * f0 * scale + if (ho) jmass else 0.0) * b[openSt] / cN
        f.jumpedClose = (f.jumpedClose * sp[closeStays] * f0 * scale + if (hc) jmass else 0.0) * b[closeSt] / cN
        f.alpha = normalised(a)
        if (!f.jumpedOpen.isFinite()) f.jumpedOpen = 0.0
        if (!f.jumpedClose.isFinite()) f.jumpedClose = 0.0
        if (f.jumpedOpen + f.jumpedClose > 0.5) {
            f.tracker?.let { if (it.chimeStops <= 1) it.resetForBoarding() }
            if (!f.leftDoor) f.rumble?.forget()
            f.jumpedOpen = 0.0; f.jumpedClose = 0.0
        }
        if (plain != null) f.tracker!!.cruise(before, plain, b, turning, model.v, nSt)

        if (pfCallback != null) {
            val (alPost, facV) = pfCallback(f.alpha, vPrev, step.known, step.across, step.uFrame)
            f.alpha = alPost
            if (facV != null) {
                val bMod = DoubleArray(n)
                var bMax = 0.0
                for (j in 0 until n) {
                    val v = step.b[j] * facV[stateToVGrid[j]]
                    bMod[j] = v
                    if (v > bMax) bMax = v
                }
                if (bMax > 0.0) {
                    val inv = 1.0 / bMax
                    for (j in 0 until n) bMod[j] *= inv
                    step.b = bMod
                }
            }
        }

        val pDoor = door.sumOf { f.alpha[it] }
        if (!f.seenDoor) {
            f.seenDoor = pDoor > 0.8
        } else if (!f.leftDoor && pDoor < 0.2) {
            f.leftDoor = true
        }
        if (f.seenDoor) f.rumble?.update(x, f.alpha, model.v, p.phoneState == 2)
        f.from = p
        return step
    }

    private fun arWeighed(obs: RumbleLive.Obs): Pair<DoubleArray, DoubleArray> {
        val af = DoubleArray(dmus.size) { rumble!!.factor(obs, dmus[it]) }
        return DoubleArray(sP.size) { sP[it] * af[sDmu[it]] } to DoubleArray(mP.size) { mP[it] * af[mDmu[it]] }
    }

    private fun weighed(
        alpha: DoubleArray, b: DoubleArray, heard: Int, factor: DoubleArray?, sp: DoubleArray, mp: DoubleArray,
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
        if (heard != 0) {
            val ho = (heard and REANCHOR_OPEN) != 0
            val hc = (heard and REANCHOR_CLOSE) != 0
            val nT = (if (ho) 1 else 0) + (if (hc) 1 else 0)
            val pr = model.p_reanchor
            var into = 0.0
            for (s in 0 until n) {
                val x = alpha[s] * (factor?.get(reDv[s]) ?: 1.0)
                into += x
                if (jump[s]) jumped += x
            }
            val sc = 1.0 - nT * pr
            for (j in 0 until n) a[j] *= sc
            if (ho) a[model.open_chime_state] += pr * into
            if (hc) a[model.close_chime_state] += pr * into
        }
        for (j in 0 until n) a[j] *= b[j]
        return a to jumped
    }

    private fun likelihoods(lb: DoubleArray): DoubleArray {
        val top = lb.max()
        return DoubleArray(lb.size) { exp(lb[it] - top) }
    }

    private fun normalised(x: DoubleArray): DoubleArray {
        val total = x.sum()
        return if (total > 0) DoubleArray(x.size) { x[it] / total } else model.prior.copyOf()
    }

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
        val vmax = model.v.max()
        b.speedHist = FloatArray(ceil(vmax).toInt() + 1)
        b.speedStep = model.dv
        b.speedP = DoubleArray(roundHalfAway(vmax / model.dv).toInt() + 1)
        for (k in 0 until n) {
            b.speedMean += alpha[k] * model.v[k]
            m2 += alpha[k] * model.v[k] * model.v[k]
            b.modeP[model.mode[k]] += alpha[k]
            b.speedP[roundHalfAway(model.v[k] / model.dv).toInt()] += alpha[k]
            if (k >= nSt) {
                b.speedHist[model.v[k].toInt()] += alpha[k].toFloat()
                b.regimeP[(k - nSt) / nV] += alpha[k]
                b.speedMoving += alpha[k] * model.v[k]
            }
        }
        b.speedSd = sqrt(max(m2 - b.speedMean * b.speedMean, 0.0))
        b.pStanding = 1 - b.modeP[0]
        if (b.modeP[0] > 0) {
            for (r in 0 until nR) b.regimeP[r] /= b.modeP[0]
            b.speedMoving /= b.modeP[0]
        }
        return b
    }

    private fun trip(b: Belief, patternP: DoubleArray): Pair<Belief.Trip, List<Belief.Scheduled>> {
        val tt = timetable
        if (tt == null || tt.trips.isEmpty()) return Belief.Trip.Missing to emptyList()
        val place = b.place
        if (place == null || place.confidence <= 0.9) return Belief.Trip.NotYetKnown to emptyList()
        if (tt.onlyUnknown(patternP)) return Belief.Trip.UnknownPattern to emptyList()
        val stations = model.track.stations
        val stops = b.stopLog.mapNotNull { s ->
            val name = s.station ?: return@mapNotNull null
            val i = stations.indexOf(name)
            val closed = s.closed ?: return@mapNotNull null
            if (i < 0) null else RideTimetable.Closed(i, tt.started + closed)
        }
        val trip = tt.trip(patternP, stops) ?: return Belief.Trip.NoneFits to emptyList()
        return Belief.Trip.Named(trip.name) to trip.stops.indices.map { Belief.Scheduled(stations[trip.stops[it]], trip.departures[it]) }
    }

    private fun stopLog(pathNames: List<String?>, second: Int): List<Belief.Stop> {
        val instances = stopTimeline.finished + listOfNotNull(stopTimeline.current).filter { it.isVisible }
        return stopTimes.indices.map { k ->
            val lo = stopStood[k] - 5
            val hi = if (k + 1 < stopTimes.size) stopStood[k + 1] - 5 else Int.MAX_VALUE
            val opened = openEdges.firstOrNull { it in lo until hi }
            val closed = closeEdges.firstOrNull { it in (opened ?: lo) until hi }
            val station = if (k < pathNames.size) pathNames[k] else null
            // the instance at a station that it has most in common with
            fun shared(i: StopInstance) = min(i.end ?: Double.POSITIVE_INFINITY, min(hi, second + 1).toDouble()) - max(i.start, lo.toDouble())
            val instance = instances.filter { (it.isStation || station != null) && shared(it.instance) > 0 }
                .maxByOrNull { shared(it.instance) }?.instance
            Belief.Stop(stopTimes[k], stopStood[k], opened, closed, station, stopLeft[k], instance)
        }
    }

    private fun addComb(c: Model.Comb, spec: FloatArray, lb: DoubleArray, weight: Double): DoubleArray {
        val ll = DoubleArray(nV)
        val buffer = FloatArray(spec.size)
        fun pooled(extra: Int): FloatArray {
            if (extra <= 0) return spec
            Filters.maximum(spec, 2 * extra + 1, buffer)
            return buffer
        }
        fun bin(z: Float, edges: DoubleArray): Int {
            var k = 0
            while (k < edges.size && z.toDouble() >= edges[k]) k += 1
            return k
        }
        for (p in c.partials) {
            val s = pooled(p.extra)
            for (v in 0 until nV) if (p.bin[v] >= 0) ll[v] += p.table[p.band[v]][bin(s[p.bin[v]], c.z_edges)]
        }
        val top = ll.max()
        var mean = 0.0
        for (v in 0 until nV) mean += exp(ll[v] - top)
        val norm = top + ln(mean / nV)
        for (v in 0 until nV) {
            ll[v] -= norm
            val wv = weight * ll[v]
            for (r in 0 until nR) lb[nSt + r * nV + v] += wv
        }
        return ll
    }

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

class SteadyLines {
    private val past = ArrayDeque<FloatArray>()
    private var count = 0

    fun removeSteady(spec: FloatArray, s: Model.Steady): FloatArray {
        val e = FloatArray(spec.size) { max(10f.pow(spec[it] / 10f) - 1f, 0f) }
        val t = count
        val hi = max(t - s.gap + 1, 0)
        val lo = max(hi - s.window, 0)
        val out = FloatArray(spec.size)
        if (hi > 0) {
            val from = past.size - (t - lo)
            val m = hi - lo
            val col = FloatArray(m)
            for (k in e.indices) {
                for (i in 0 until m) col[i] = past[from + i][k]
                col.sort()
                val pos = s.percentile / 100 * (m - 1)
                val i = pos.toInt()
                val frac = (pos - i).toFloat()
                val bg = (if (i + 1 < m) col[i] + (col[i + 1] - col[i]) * frac else col[i]).toDouble()
                out[k] = (10 * log10(1 + max(e[k] - bg, 0.0))).toFloat()
            }
        } else {
            for (k in e.indices) out[k] = (10 * log10(1 + e[k].toDouble())).toFloat()
        }
        past.addLast(e)
        if (past.size > s.window + s.gap) past.removeFirst()
        count += 1
        return out
    }
}
