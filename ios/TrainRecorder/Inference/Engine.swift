import Foundation
import simd

/// The online version of phone-sensor-fusion's model: per second, phone state ->
/// emissions -> one forward step of the HMM over (mode, regime, speed), weighed by the
/// along-track acceleration -> stops -> at each stop, the station layer. Only the past is
/// used. Not thread-safe: use from one queue.
///
/// Two beliefs are kept, because one measurement (the accelerometer's line spectrum, for
/// the wheel-rotation lines) arrives about 3 s after the second it describes:
///  - the *settled* belief, 3 s behind, which has every measurement of its second;
///  - the *current* belief: the settled one stepped forward through the seconds since,
///    using everything already in for them (all but those lines). It is exactly the belief
///    about now given all that has arrived, and is what gets shown. It is recomputed each
///    second (three extra forward steps), so nothing in it is ever double-counted.
/// Stops and the station layer advance with the current belief (smoothing the settled
/// history plus the pending seconds).
///
/// The along-track acceleration is model/infer.py's online filter: the reading in the
/// gyro frame, in any phone state, along a direction and about a zero that a tracker
/// (`AlongLive`) keeps a belief about. A second filter runs alongside without the
/// acceleration (`blind`); the tracker learns from the speed changes the two agree on.
///
/// The rumble is weighed by the gain offset `RumbleLive` learns as it goes from the
/// filter's own belief, on each step (its AR(1) residual).
///
/// The phone's state is read off each second's gyro level against two thresholds.
///
/// Stops and the station layer are model/stations.py's, run causally (`localise(causal=True)`):
///  - the first stop is when a door chime, opening or closing, has been heard for 1 s;
///    after it, each time the current filter has had the train standing for 5 s after
///    moving for 20 s;
///  - at each stop the filter's beliefs since the first stop are smoothed given
///    everything up to then (a backward pass, in which only the first door-open chime
///    may re-anchor), and the station layer is run again over
///    all the stops so far on those speeds, with the yaw rate along each leg (the gyro's
///    where the phone rests, else the one the sideways acceleration implies) and the
///    compass heading of travel. Any stop may be false (not at a station).
///
/// One thing can't be as the pipeline has it: the gyro's yaw rate is taken per resting
/// stretch, about the stretch's mean vertical and less its median; the pipeline takes
/// those over the whole stretch, this over the stretch as far as it has got at each stop.
/// With `Options.causal` (no gyro yaw) the beliefs should match the pipeline's run the
/// same way throughout; with `Options.exact` (no acceleration, yaw or heading) likewise
/// (app/compare.py).
final class InferenceEngine {
    struct Options: Sendable {
        var accel = true  // the along-track acceleration, and with it the yaw rate from the sideways one
        var gyroYaw = true  // the gyro's yaw rate, phone resting
        var heading = true
        static let causal = Options(gyroYaw: false)
        static let exact = Options(accel: false, gyroYaw: false, heading: false)
    }

    /// What a step out of a second needs of that second.
    private struct From {
        let accLive: SIMD3<Double>
        let liveQ: Quat
        let turning: Double  // rad/s rms
        let resting: Bool
        let liveOK: Bool
        let rumbleDb: Double
    }

    /// The hidden-state belief and what rides along with it.
    private struct Filter {
        var alpha: [Double]
        var blind: [Double]  // the same filter without the acceleration
        var tracker: AlongLive?  // (not before the gyro frame can be used)
        var from: From?  // the second this belief is about; nil before the first
        // the rumble's gain offset (nil: no rumble in the model), learnt from the first
        // door chime heard on
        var rumble: RumbleLive?
        var seenChime = false
    }

    /// What a step did, beyond the belief.
    private struct Step {
        var factor: [Float]?  // the acceleration's weight on each speed change (nil: none)
        var yawCross: Double?  // the yaw rate the sideways acceleration implied in the second stepped from
        var uFrame: SIMD3<Double>?  // the direction of travel the tracker believes after the step, gyro frame (nil: not known)
        var reading: Double?  // m/s^2 along the track, where the direction is known
        var b: [Double]  // the emission likelihoods used, scaled to a maximum of 1 (the rumble's included)
        var ar: (y: Double, sd: Double)?  // the rumble's AR(1) observation on the step, if it weighed it
    }

    /// A second whose prompt measurements are in but whose accelerometer spectrum isn't.
    private struct Pending {
        let frame: Frame
        var lb: [Double]  // log emissions from everything prompt
        let phoneState: Int  // resting, held, handled
        let toneRel: [Double]  // the motor tone's relative log-likelihood per speed
        let toneSteady: [Float]  // the audio line spectrum with its steady lines out
        let heard: Bool  // a door-open chime is heard: the step into this second may re-anchor
        let heardSmooth: Bool  // for smoothing: only the first door-open chime cluster may re-anchor
        let anyChime: Bool  // a door chime, opening or closing, is heard
        var from: From {
            From(accLive: frame.accLive, liveQ: frame.liveQ, turning: pow(10, Double(frame.gyroRms)),
                 resting: phoneState == 0, liveOK: frame.liveOK, rumbleDb: Double(frame.rumbleDb))
        }
    }

    /// A settled second: what smoothing and exact Layer 1 posterior reconstruction need.
    private struct Kept {
        let alpha: [Float]  // the filter's belief
        let b: [Float]  // the emission likelihoods, scaled to a maximum of 1
        let heard: Bool  // for the step into this second, as the smoothing has it (the first door-open chime only)
        let heardOnline: Bool  // for the step into this second, as the online filter has it
        let factor: [Float]?  // the acceleration's weight on the step into this second
        let ar: (y: Double, sd: Double)?  // the rumble's AR(1) observation on the step into this second
    }

    /// A settled second, from the start: what the station layer's measurements are made from.
    private struct Second {
        let accMean: SIMD3<Double>, gyroMean: SIMD3<Double>
        let resting: Bool
        var heading: TravelHeading.Second  // (its direction known once the next second is settled)
        var yawCross: Double?  // known once the next second is settled
    }

    let model: Model
    let options: Options
    let features: FeatureExtractor
    private let n: Int, nSt: Int, nV: Int, nR: Int
    // the transition matrix's nonzeros (without the re-anchor), and the speed change of
    // each as an index into dvs: those between two standing states, and the rest
    private let sFrom: [Int], sTo: [Int], sP: [Double]
    private let mFrom: [Int], mTo: [Int], mP: [Double], mDv: [Int]
    private let dvs: [Double]  // the distinct speed changes of a step, the re-anchor's included
    private let reDv: [Int]  // per state: the speed change of its re-anchor (to a stand), in dvs
    private let dv0: Int  // no speed change, in dvs
    private let jump: [Bool]  // per state: a re-anchor from it is a speed change no train makes
    // the rumble's AR(1) residual: the distinct expected innovations (mu[to] - phi mu[from])
    // of the transitions, and each transition's, as an index into them
    private let rumble: RumbleLive?
    private let dmus: [Double], sDmu: [Int], mDmu: [Int]
    private var settled: Filter
    private var pending: [Pending] = []
    private var lastPrepared: Pending?
    private var toneRecent: [Double] = []  // evidence over the last few seconds, for the status display
    private var wheelRecent: [Double?] = []
    private static let evidenceSpan = 5
    /// For checking the port: the latest prompt frame (and its audio line spectrum with the
    /// steady lines out), the latest accelerometer spectrum before and after (and which
    /// second it belongs to), the settled belief, and what the acceleration's tracker
    /// believed after the latest settled step (out of second `second`).
    private(set) var lastFrame: Frame?
    private(set) var lastToneSteady: [Float]?
    private(set) var lastAccelSpec: (second: Int, spec: [Float], steady: [Float])?
    private(set) var lastSettled: (second: Int, v: Double, moving: Double)?  // what the pipeline calls v_filt
    private(set) var lastTracked: (second: Int, u: SIMD2<Double>, known: Bool, yawCross: Double?)?
    /// The latest accelerometer spectrum as the wheel comb weighed it, for the Sensors tab.
    private var lastWheel: Belief.Spectrum?
    /// Also for checking the port: given every second's line spectra as they are made, the
    /// audio's with its prompt frame (`tone`), the accelerometer's when it arrives.
    var spectra: ((_ tone: [Float]?, _ accel: [Float]?) -> Void)?

    // the line spectra of the recent past, as excess power over the floor (for taking out steady lines)
    private var toneHistory = SteadyLines()
    private var accelHistory = SteadyLines()

    // stops (current): model/stations.py's stops(causal=True)
    private var chimeRun = [0.0, 0.0]  // door-open / door-close chime heard so far in a row
    private var movingRun = 0, standingRun = 0, standStart = 0
    private var leg = false  // has moved long enough since the last stop for a stand to count
    private var stopTimes: [Int] = []
    private var stopStood: [Int] = []
    private var stopLeft: [Int?] = []  // the first second moving after each stop; nil while still there
    private var legs: [Double] = []
    private var openEdges: [Int] = [], closeEdges: [Int] = []  // leading edges of the door chimes (current)
    private var openArmed = true, closeArmed = true
    private var firstHeard: Int?  // the first second a door-open chime was heard in (prompt)
    private var kept: [Kept] = []  // every settled second (indexed by second t)
    private var seconds: [Second] = []  // every settled second
    private var since = 0.0  // m since the latest stop, from settled seconds strictly after it
    private let stationLayer: StationLayer
    private let timetable: RideTimetable?

    /// deviceMotion: whether iOS's device motion will be fed (FeatureExtractor).
    /// `timetable`: the stop patterns the station layer weighs and the trips running
    /// (Schedule.timetable); nil, only the all-stations fallback and no trips.
    init(model: Model, options: Options = Options(), deviceMotion: Bool = true, timetable: RideTimetable? = nil) {
        self.timetable = timetable
        self.model = model
        self.options = options
        features = FeatureExtractor(model: model, deviceMotion: deviceMotion)
        (n, nSt, nV, nR) = (model.n, model.n_stopped, model.n_v, model.n_r)
        var dvIndex: [Double: Int] = [:]
        var dvs: [Double] = []
        func index(_ d: Double) -> Int {
            if let k = dvIndex[d] { return k }
            dvIndex[d] = dvs.count
            dvs.append(d)
            return dvs.count - 1
        }
        var (sf, st, sp) = ([Int](), [Int](), [Double]())
        var (mf, mt, mp, md) = ([Int](), [Int](), [Double](), [Int]())
        for t in model.transitions {
            let (i, j) = (Int(t[0]), Int(t[1]))
            if i < model.n_stopped, j < model.n_stopped {
                sf.append(i); st.append(j); sp.append(t[2])
            } else {
                mf.append(i); mt.append(j); mp.append(t[2]); md.append(index(model.v[j] - model.v[i]))
            }
        }
        dv0 = index(0)
        reDv = model.v.map { index(-$0) }
        jump = model.v.map { $0 > model.along["MAX_DV"]! }
        (sFrom, sTo, sP, mFrom, mTo, mP, mDv, self.dvs) = (sf, st, sp, mf, mt, mp, md, dvs)
        rumble = (model.level["rumble"] ?? nil).map { RumbleLive($0, model: model) }
        if let r = rumble, r.usesAR, let mu = model.level["rumble"]??.mu {
            var at: [Double: Int] = [:], dmus: [Double] = []
            func index(_ i: Int, _ j: Int) -> Int {
                let d = mu[j] - r.phi * mu[i]
                if let k = at[d] { return k }
                at[d] = dmus.count
                dmus.append(d)
                return dmus.count - 1
            }
            sDmu = zip(sf, st).map(index)
            mDmu = zip(mf, mt).map(index)
            self.dmus = dmus
        } else {
            (dmus, sDmu, mDmu) = ([], [], [])
        }
        settled = Filter(alpha: model.prior, blind: model.prior, rumble: rumble)
        stationLayer = StationLayer(model: model, patterns: timetable?.patterns)
    }

    /// The belief about every second that has become available since the last call.
    func process() -> [Belief] {
        var out: [Belief] = []
        while let b = processNext() { out.append(b) }
        return out
    }

    /// The current belief about the next second whose prompt measurements are in, if any.
    func processNext() -> Belief? {
        guard features.promptReady else { return nil }
        let frame = features.makePromptFrame()
        lastFrame = frame
        spectra?(frame.toneSpec, nil)
        let prepared = prepare(frame)
        lastPrepared = prepared
        lastToneSteady = prepared.toneSteady
        pending.append(prepared)
        // settle every second whose accelerometer spectrum has now arrived
        while features.lateReady, !pending.isEmpty {
            let spec = features.makeAccelSpec()
            settle(pending.removeFirst(), spec, raw: features.accelRaw)
        }
        // the current belief: the settled one carried through what is still pending
        var now = settled
        var ahead = 0.0  // m beyond the settled belief (from pending seconds strictly after the latest stop)
        var reading: Double?
        var pendingKept: [Kept] = []
        var pendingSteps: [Step] = []
        pendingKept.reserveCapacity(pending.count)
        pendingSteps.reserveCapacity(pending.count)
        for p in pending {
            let step = advance(&now, p.lb, p)
            reading = step.reading
            pendingSteps.append(step)
            pendingKept.append(Kept(alpha: now.alpha.map { Float($0) }, b: step.b.map { Float($0) },
                                    heard: p.heardSmooth, heardOnline: p.heard, factor: step.factor, ar: step.ar))
            if let lastStop = stopTimes.last, p.frame.second > lastStop {
                ahead += travelled(now.alpha)
            }
        }
        var b = summarise(now.alpha, second: frame.second)

        // stops (model/stations.py: start, stops_from, on the current belief)
        let t = frame.second
        let stand = b.modeP[0] < 0.5
        if stand {
            if standingRun == 0 { standStart = t }
            (movingRun, standingRun) = (0, standingRun + 1)
        } else {
            (movingRun, standingRun) = (movingRun + 1, 0)
        }
        var stop = false
        if stopTimes.isEmpty {
            let s = model.stations
            for (k, x) in [frame.openChime, frame.closeChime].enumerated() {
                chimeRun[k] = Double(x) >= s["START_CHIME_MIN"]! ? chimeRun[k] + Double(x) : 0
                if chimeRun[k] >= s["START_CHIME_S"]! { stop = true }
            }
            if stop { (movingRun, standingRun) = (0, 0) }  // (the rule counts from the second after)
        } else {
            leg = leg || movingRun >= Int(model.stations["STAND_AFTER_MOVING_S"]!)
            let standMin = Int(model.stations["STAND_MIN_LIVE_S"] ?? model.stations["STAND_MIN_S"]!)
            if leg, standingRun >= standMin {
                stop = true
                leg = false
            }
        }
        if stop {
            stopStood.append(stand ? standStart : t)  // (the start of this stand: the counters are reset, not standStart)
            stopTimes.append(t)
            stopLeft.append(nil)
            localise(pendingKept: pendingKept, pendingSteps: pendingSteps)
            since = 0
            ahead = 0
        } else if !stopTimes.isEmpty {
            if !stand, stopLeft[stopLeft.count - 1] == nil { stopLeft[stopLeft.count - 1] = t }
        }
        // the leading edges of the door chimes, for the log of stops
        let pOpen = now.alpha[model.open_chime_state], pClose = now.alpha[model.close_chime_state]
        if openArmed, pOpen > 0.5 { openArmed = false; openEdges.append(t) } else if pOpen < 0.1 { openArmed = true }
        if closeArmed, pClose > 0.5 { closeArmed = false; closeEdges.append(t) } else if pClose < 0.1 { closeArmed = true }

        b.phoneState = prepared.phoneState
        b.accelInUse = now.tracker?.u.known ?? false
        b.accelReading = b.accelInUse ? reading : nil
        b.accelDial = now.tracker?.dial(attitude: frame.liveQ, time: Double(frame.second) + 0.5)  // (liveQ: at the second's middle)
        b.stops = stopTimes.count
        b.legs = legs
        b.distanceSinceStop = since + ahead
        b.stations = stationLayer.top(5)
        b.patterns = zip(stationLayer.patterns, stationLayer.patternP).map {
            Belief.Pattern(name: $0.name, route: $0.route, southbound: $0.direction == 0, isUnknown: $0.isUnknown, p: $1)
        }
        b.pReal = stationLayer.pReal
        b.place = stationLayer.place(metresSinceStop: since + ahead)
        b.stopLog = stopLog()
        (b.trip, b.schedule) = trip(b)
        if let p = pending.last ?? lastPrepared {
            toneRecent.append(evidence(p.toneRel, at: b.speedMean))
            if toneRecent.count > Self.evidenceSpan { toneRecent.removeFirst() }
        }
        b.toneEvidence = toneRecent.isEmpty ? nil : toneRecent.reduce(0, +) / Double(toneRecent.count)
        let wheel = wheelRecent.compactMap { $0 }
        b.wheelEvidence = wheelRecent.last.flatMap { $0 } == nil || wheel.isEmpty ? nil : wheel.reduce(0, +) / Double(wheel.count)
        let latest = prepared  // (the second this belief is about)
        b.levels = levels(frame, alpha: now.alpha, rumble: now.seenChime ? now.rumble?.delta : nil, resting: latest.phoneState == 0)
        b.tone = Belief.Spectrum(second: frame.second, db: latest.toneSteady, raw: frame.toneRaw, hzPerBin: Double(model.dsp.fs) / Double(model.dsp.tone.nfft),
                                 lines: combLines(model.tone, speed: b.speedMoving).map { $0 * Double(model.dsp.fs) / Double(model.dsp.tone.nfft) }, speed: b.speedMoving, moving: b.modeP[0], used: true)
        b.tone?.own(model.tone, latest.toneRel, self)
        b.wheel = lastWheel
        return b
    }

    /// The speed (m/s) a comb's likelihood per speed (`addComb`'s) backs most, and that
    /// likelihood there (log, over its average across speeds).
    fileprivate func best(_ rel: [Double]) -> (speed: Double, strength: Double)? {
        guard let i = rel.indices.max(by: { rel[$0] < rel[$1] }) else { return nil }
        return (model.v[nSt + i], rel[i])
    }

    /// The vibration level and the rumble of second `f`, and what the belief `alpha`
    /// expects of each. `rumble`: the rumble's gain offset, if it is being weighed.
    private func levels(_ f: Frame, alpha: [Double], rumble: Double?, resting: Bool) -> [Belief.Level] {
        func level(_ name: String, _ key: String, _ x: Double, offset: Double?, used: Bool) -> Belief.Level? {
            guard let q = model.level[key] ?? nil else { return nil }
            let lo = q.mu.min()!, hi = q.mu.max()!
            guard let offset else {
                return Belief.Level(name: name, x: x, expected: nil, sd: q.sd, used: false, range: (x - 12)...(x + 12))
            }
            var e = 0.0
            for k in 0..<n { e += alpha[k] * q.mu[k] }
            return Belief.Level(name: name, x: x, expected: e + offset, sd: q.sd, used: used,
                                range: (lo + offset - 8)...(hi + offset + 8))
        }
        return [
            level("Vibration", "vib", Double(f.vibDb), offset: 0, used: resting),
            level("Rumble", "rumble", Double(f.rumbleDb), offset: rumble, used: rumble != nil),
        ].compactMap { $0 }
    }

    /// The spectrum bins where a comb expects its lines at `speed` (m/s, moving).
    fileprivate func combLines(_ c: Model.Comb, speed: Double) -> [Double] {
        let v = min(max(Int((speed / model.dv).rounded()) - 1, 0), nV - 1)
        return c.partials.map { $0.bin[v] }.filter { $0 >= 0 }.map(Double.init)
    }

    /// Everything about a second that doesn't wait for the accelerometer spectrum.
    private func prepare(_ f: Frame) -> Pending {
        // phone state (features/phone_state.py): the gyro level against two thresholds
        let g = Double(f.gyroRms)
        let state = g < model.phone.resting_max ? 0 : g < model.phone.held_max ? 1 : 2

        // emissions from the prompt measurements
        var lb = [Double](repeating: 0, count: n)
        for (name, x, st) in [("open", f.openChime, model.open_chime_state), ("close", f.closeChime, model.close_chime_state)] {
            let cat = (Double(x) >= model.chime_edges[0] ? 1 : 0) + (Double(x) >= model.chime_edges[1] ? 1 : 0)
            let c = model.chime[name]!
            for k in 0..<n { lb[k] += c.log_out[cat] }
            lb[st] += c.log_in[cat] - c.log_out[cat]
        }
        let toneSteady = toneHistory.removeSteady(f.toneSpec, model.steady["tone"]!)
        let toneRel = addComb(model.tone, toneSteady, &lb)
        // (the rumble is weighed in each step, by the gain offset learnt so far: advance)
        if state == 0, let v = model.level["vib"] ?? nil { addLevel(v, Double(f.vibDb), &lb) }  // a resting phone only
        let heard = Double(f.openChime) >= model.chime_edges[0]
        // the smoothing re-anchors only at the first door-open chime (within 20 s of the
        // first second one is heard in: model/infer.py, _first_chime_only)
        // (a chime in the very first second has no step into it)
        if heard, f.second > 0, firstHeard == nil { firstHeard = f.second }
        let heardSmooth = heard && f.second > 0 && f.second <= firstHeard! + 20
        return Pending(frame: f, lb: lb, phoneState: state, toneRel: toneRel, toneSteady: toneSteady,
                       heard: heard, heardSmooth: heardSmooth,
                       anyChime: heard || Double(f.closeChime) >= model.chime_edges[0])
    }

    /// A second's accelerometer spectrum has arrived: finish its emissions and make it
    /// part of the settled belief.
    /// `raw`: the accelerometer's power spectrum behind `accelSpec`, for display.
    private func settle(_ p: Pending, _ accelSpec: [Float], raw: [Float]) {
        let t = p.frame.second
        spectra?(nil, accelSpec)
        let steady = accelHistory.removeSteady(accelSpec, model.steady["accel"]!)
        lastAccelSpec = (t, accelSpec, steady)
        var lb = p.lb
        var wheelRel: [Double]?
        let comb = p.phoneState < 2 ? model.wheel[p.phoneState == 0 ? "resting" : "held"] ?? nil : nil
        if let comb { wheelRel = addComb(comb, steady, &lb) }
        let step = advance(&settled, lb, p)
        let b = summarise(settled.alpha, second: t)
        // the lines where the comb expects them at the speed believed for this very second
        // (the spectrum is ~3 s behind the current belief)
        let hzPerBin = 100 / Double(model.dsp.accel.nfft)  // (the IMU at 100 Hz)
        lastWheel = Belief.Spectrum(second: t, db: steady, raw: raw, hzPerBin: hzPerBin,
                                    lines: (comb ?? (model.wheel["resting"] ?? nil)).map { combLines($0, speed: b.speedMoving).map { $0 * hzPerBin } } ?? [],
                                    speed: b.speedMoving, moving: b.modeP[0], used: comb != nil)
        if let comb, let wheelRel { lastWheel!.own(comb, wheelRel, self) }
        lastSettled = (t, b.speedMean, b.modeP[0])
        if t > 0 {
            seconds[t - 1].yawCross = step.yawCross
            seconds[t - 1].heading.uFrame = step.uFrame
            if let u = settled.tracker?.u { lastTracked = (t - 1, u.u, u.known, step.yawCross) }
        }
        wheelRecent.append(wheelRel.map { evidence($0, at: b.speedMean) })
        if wheelRecent.count > Self.evidenceSpan { wheelRecent.removeFirst() }
        let f = p.frame
        seconds.append(Second(accMean: f.accMean, gyroMean: f.gyroMean, resting: p.phoneState == 0,
                              heading: .init(liveQ: f.liveQ, attitude: f.attitude, magAccuracy: f.magAccuracy)))
        kept.append(Kept(alpha: settled.alpha.map { Float($0) }, b: step.b.map { Float($0) },
                         heard: p.heardSmooth, heardOnline: p.heard, factor: step.factor, ar: step.ar))
        if let lastStop = stopTimes.last, t > lastStop {
            since += travelled(settled.alpha)
        }
    }

    /// Backward smoother from `base` through `kept` plus any unsettled `extra` seconds,
    /// returning per-second mean speed, standing flag, and cumulative distance since `base`.
    private func smooth(from base: Int, extra: [Kept] = []) -> (v: [Double], stand: [Bool], dist: [Double]) {
        let totalCount = kept.count + extra.count
        guard base < totalCount else { return ([], [], []) }
        func keptAt(_ idx: Int) -> Kept { idx < kept.count ? kept[idx] : extra[idx - kept.count] }
        let m = totalCount - base
        let pr = model.p_reanchor, chime = model.open_chime_state
        var v = [Double](repeating: 0, count: m), stand = [Bool](repeating: false, count: m)
        var beta = [Double](repeating: 1, count: n)
        var next = [Double](repeating: 0, count: n)
        var gamma = [Double](repeating: 0, count: n)
        for i in stride(from: m - 1, through: 0, by: -1) {
            if i < m - 1 {
                // beta_i = A_(i -> i+1) (b_(i+1) * beta_(i+1)), rescaled
                let k = keptAt(base + i + 1)
                for s in 0..<n { next[s] = Double(k.b[s]) * beta[s] }
                for s in 0..<n { beta[s] = 0 }
                let f = k.factor
                let (sp, mp) = k.ar.map(arWeighed) ?? (sP, mP)
                next.withUnsafeBufferPointer { nx in beta.withUnsafeMutableBufferPointer { be in
                    let stay = f.map { Double($0[dv0]) } ?? 1
                    for e in 0..<sFrom.count { be[sFrom[e]] += sp[e] * stay * nx[sTo[e]] }
                    mFrom.withUnsafeBufferPointer { from in mTo.withUnsafeBufferPointer { to in mp.withUnsafeBufferPointer { p in
                        if let f {
                            f.withUnsafeBufferPointer { fp in mDv.withUnsafeBufferPointer { dv in
                                for e in 0..<from.count { be[from[e]] += p[e] * Double(fp[dv[e]]) * nx[to[e]] }
                            } }
                        } else {
                            for e in 0..<from.count { be[from[e]] += p[e] * nx[to[e]] }
                        }
                    } } }
                    if k.heard {
                        let into = pr * nx[chime]
                        for s in 0..<n { be[s] = (1 - pr) * be[s] + into * (f.map { Double($0[reDv[s]]) } ?? 1) }
                    }
                } }
                let top = beta.max()!
                if top > 0 { for s in 0..<n { beta[s] /= top } }
            }
            var total = 0.0
            let a = keptAt(base + i).alpha
            for s in 0..<n { gamma[s] = Double(a[s]) * beta[s]; total += gamma[s] }
            var mean = 0.0, moving = 0.0
            for s in 0..<n {
                let g = gamma[s] / total
                mean += g * model.v[s]
                if s >= nSt { moving += g }
            }
            v[i] = mean
            stand[i] = moving < 0.5
        }
        // odometry since `base`: no distance while standing
        var dist = [Double](repeating: 0, count: m)
        for i in 1..<max(m, 1) { dist[i] = dist[i - 1] + (stand[i - 1] ? 0 : v[i - 1]) }
        return (v, stand, dist)
    }

    /// Subsampled smoothed trajectory (0.1 Hz = every 10 s), in recording seconds starting at 0.
    struct Trajectory: Sendable {
        let stepS: Double
        let speedMps: [Double]
        let positionM: [Double]?
    }

    /// Exact float32 Layer 1 sufficient statistics to reconstruct the full joint posterior
    /// p(z_0...z_{T-1} | y_{0...T-1}) together with model.json.
    struct SufficientStats: Sendable {
        struct Step: Sendable {
            let flags: UInt8
            let emit: [Float]  // nStopped + nV scaled emission likelihoods
            let factor: [Float]?  // nil, realDvIdx.count (normal), or dvs.count (chime)
            let arY: Float?
            let arSd: Float?
        }

        let nStopped: Int
        let nV: Int
        let nR: Int
        let dvs: [Double]
        let realDvIdx: [Int]
        let steps: [Step]
    }

    /// Final smoothed trajectory at `step` seconds (0.1 Hz = 10 s) from second 0 to the end.
    func smoothedTrajectory(step: Int = 10) -> Trajectory? {
        guard step > 0, !kept.isEmpty else { return nil }
        let (v, _, dist) = smooth(from: 0)
        let pos = stationLayer.positions(stopTimes: stopTimes, dist: dist)
        var speeds: [Double] = []
        var positions: [Double]? = pos != nil ? [] : nil
        for t in stride(from: 0, to: v.count, by: step) {
            speeds.append((v[t] * 100).rounded() / 100)
            if let pos { positions?.append((pos[t] * 10).rounded() / 10) }
        }
        return Trajectory(stepS: Double(step), speedMps: speeds, positionM: positions)
    }

    /// Exact float32 Layer 1 sufficient statistics from second 0 to the end.
    func sufficientStats() -> SufficientStats? {
        guard !kept.isEmpty else { return nil }
        let maxDv = model.along["MAX_DV"]!
        let realDvIdx = dvs.indices.filter { abs(dvs[$0]) <= maxDv }
        let nEmit = nSt + nV
        let steps = kept.map { k -> SufficientStats.Step in
            var flags: UInt8 = 0
            if k.heard { flags |= 0x01 }
            if k.heardOnline { flags |= 0x08 }
            var fac: [Float]? = nil
            if let f = k.factor {
                flags |= 0x02
                if k.heard || k.heardOnline {
                    flags |= 0x04
                    fac = f
                } else {
                    fac = realDvIdx.map { f[$0] }
                }
            }
            var arY: Float? = nil, arSd: Float? = nil
            if let ar = k.ar {
                flags |= 0x10
                arY = Float(ar.y)
                arSd = Float(ar.sd)
            }
            return SufficientStats.Step(
                flags: flags,
                emit: Array(k.b.prefix(nEmit)),
                factor: fac,
                arY: arY,
                arSd: arSd
            )
        }
        return SufficientStats(
            nStopped: nSt, nV: nV, nR: nR, dvs: dvs, realDvIdx: realDvIdx, steps: steps
        )
    }

    /// The station layer at the stop just found: smooth the filter's beliefs since the first
    /// stop given everything up to now (settled history plus unsettled pending seconds), and
    /// run the layer over every stop so far on the speeds that gives (model/stations.py,
    /// localise(causal=True)).
    private func localise(pendingKept: [Kept], pendingSteps: [Step]) {
        let base = stopTimes[0]
        let (v, _, dist) = smooth(from: base, extra: pendingKept)
        let m = v.count

        var allSeconds = seconds
        allSeconds.reserveCapacity(seconds.count + pending.count)
        for (idx, p) in pending.enumerated() {
            let t = p.frame.second
            let step = pendingSteps[idx]
            if t > 0 {
                allSeconds[t - 1].yawCross = step.yawCross
                allSeconds[t - 1].heading.uFrame = step.uFrame
            }
            let f = p.frame
            allSeconds.append(Second(accMean: f.accMean, gyroMean: f.gyroMean, resting: p.phoneState == 0,
                                     heading: .init(liveQ: f.liveQ, attitude: f.attitude, magAccuracy: f.magAccuracy)))
        }

        // the yaw rate: the gyro's where the phone rests; elsewhere the one the train's
        // sideways acceleration implies
        var yaw = [Double?](repeating: nil, count: m)
        var yawSd = [Double](repeating: model.stations["YAW_SD"]!, count: m)
        let gyro = options.gyroYaw ? gyroYaw(allSeconds) : nil
        for i in 0..<m {
            if let y = gyro?[base + i] {
                yaw[i] = y
            } else if options.accel, let y = allSeconds[base + i].yawCross {
                (yaw[i], yawSd[i]) = (y, model.stations["YAW_CROSS_SD"]!)
            }
        }
        let heading = options.heading ? TravelHeading.measure(allSeconds[base...].map(\.heading)[...], model: model) : nil
        stationLayer.run(stops: stopTimes.map { $0 - base },
                         .init(dist: dist, v: v, yaw: yaw, yawSd: yawSd, heading: heading))
        if let leg = stationLayer.lastLeg { legs.append(leg) }
    }

    /// The gyro's rotation rate about the vertical in every second in `secs` (rad/s, positive
    /// = turning left), per stretch of resting phone so far: about the stretch's mean
    /// vertical, less its median (the gyro's bias; most track is straight). nil outside
    /// such stretches (features/motion.py, yaw_rate, on the seconds so far).
    private func gyroYaw(_ secs: [Second]) -> [Double?] {
        let T = secs.count
        let edge = Int(model.motion["EDGE_S"]!), least = Int(model.motion["MIN_STRETCH_S"]!)
        var out = [Double?](repeating: nil, count: T)
        var t = 0
        while t < T {
            guard secs[t].resting else { t += 1; continue }
            var end = t
            while end < T, secs[end].resting { end += 1 }
            let (a, b) = (t + edge, end - edge)
            t = end
            guard b - a >= least else { continue }
            var g = SIMD3<Double>()
            for k in a..<b { g += secs[k].accMean }
            g /= Double(b - a)
            let up = -g / simd_length(g)  // iOS reports -1 g on the axis pointing up
            let y = (a..<b).map { simd_dot(secs[$0].gyroMean, up) }
            let s = y.sorted(), c = s.count
            let median = c % 2 == 1 ? s[c / 2] : (s[c / 2 - 1] + s[c / 2]) / 2
            for k in a..<b { out[k] = y[k - a] - median }
        }
        return out
    }

    /// One forward step of the HMM into the second `p` with log emissions `lb` (all but the
    /// rumble's) (model/infer.py's online filter), the transition weighed by the
    /// acceleration read over the step and by the rumble.
    @discardableResult
    private func advance(_ f: inout Filter, _ lb: [Double], _ p: Pending) -> Step {
        let bBase = likelihoods(lb)
        var step = Step(b: bBase)
        defer { f.from = p.from }
        let x = Double(p.frame.rumbleDb)
        guard let from = f.from else {  // the first second: the prior times its emissions
            f.alpha = normalised(zip(f.alpha, bBase).map { $0 * $1 })
            f.blind = f.alpha
            f.seenChime = p.anyChime
            if f.seenChime { f.rumble?.update(x, post: f.alpha, v: model.v) }
            return step
        }
        // the rumble, about the gain offset learnt so far: on the step (AR(1) residual) or
        // on this second; nothing before the first door chime (the platform's audio is
        // forgotten then) or before the offset has locked on
        var sp = sP, mp = mP
        if let r = f.rumble {
            if p.anyChime, !f.seenChime {
                f.seenChime = true
                f.rumble!.forget(1)
            }
            if f.seenChime, f.rumble!.delta != nil {
                if r.usesAR {
                    if let obs = f.rumble!.arObs(from.rumbleDb, x) {
                        step.ar = obs
                        (sp, mp) = arWeighed(obs)
                    }
                } else if let ll = f.rumble!.emit(x) {
                    step.b = likelihoods(zip(lb, ll).map { $0 + $1 })
                }
            }
        }
        let b = step.b
        let pr = model.p_reanchor, chime = model.open_chime_state
        guard options.accel, from.liveOK else {
            let (a, jumped) = weighed(f.alpha, b, heard: p.heard, sp: sp, mp: mp)
            let total = a.reduce(0, +)
            f.alpha = normalised(a)
            if options.accel { f.blind = normalised(weighed(f.blind, b, heard: p.heard, sp: sp, mp: mp).a) }
            learnRumble(&f, jumped: pr * jumped * b[chime] / total, p)
            return step
        }
        let to = p.from
        if f.tracker == nil {
            f.tracker = AlongLive(constants: model.along, outlier: model.accel.outlier, sdOutlier: model.accel.sd_outlier,
                                  dv: dvs, first: from.accLive)
        }
        let D = dvs.count
        // how likely each speed change is, by this filter and by the blind one, and the
        // blind one's step
        var wm = [Double](repeating: 0, count: D), wb = wm
        var blindPre = [Double](repeating: 0, count: n)
        var uSt = [Double](repeating: 0, count: nSt), vSt = uSt
        for e in 0..<sFrom.count {
            uSt[sTo[e]] += f.alpha[sFrom[e]] * sp[e]
            vSt[sTo[e]] += f.blind[sFrom[e]] * sp[e]
        }
        mFrom.withUnsafeBufferPointer { fr in mTo.withUnsafeBufferPointer { tt in mp.withUnsafeBufferPointer { pp in mDv.withUnsafeBufferPointer { dv in
            f.alpha.withUnsafeBufferPointer { al in f.blind.withUnsafeBufferPointer { bl in b.withUnsafeBufferPointer { bb in
                for e in 0..<fr.count {
                    let j = tt[e]
                    let xb = bl[fr[e]] * pp[e]
                    wm[dv[e]] += al[fr[e]] * pp[e] * bb[j]
                    wb[dv[e]] += xb * bb[j]
                    blindPre[j] += xb
                }
            } } }
        } } } }
        for j in 0..<nSt { blindPre[j] += vSt[j] }
        var wmSt = (0..<nSt).map { uSt[$0] * b[$0] }, wbSt = (0..<nSt).map { vSt[$0] * b[$0] }
        if p.heard {
            let bc = b[chime]
            for d in 0..<D { wm[d] *= 1 - pr; wb[d] *= 1 - pr }
            var standM = 0.0, standB = 0.0, allB = 0.0
            for s in 0..<n {
                allB += f.blind[s]
                if s < nSt {
                    standM += f.alpha[s]; standB += f.blind[s]
                } else {
                    wm[reDv[s]] += pr * bc * f.alpha[s]
                    wb[reDv[s]] += pr * bc * f.blind[s]
                }
            }
            for j in 0..<nSt { wmSt[j] *= 1 - pr; wbSt[j] *= 1 - pr }
            wmSt[chime] += pr * standM * bc
            wbSt[chime] += pr * standB * bc
            for j in 0..<n { blindPre[j] *= 1 - pr }
            blindPre[chime] += pr * allB
        }
        let sM = wm.reduce(0, +) + wmSt.reduce(0, +), sB = wb.reduce(0, +) + wbSt.reduce(0, +)
        f.blind = (0..<n).map { blindPre[$0] * b[$0] / sB }
        // The tracker learns from the speed changes on which the two filters agree: each
        // counts by the product of what the two give it, and what is left over counts as
        // nothing known. The train stands, for the zero's purposes: while a door chime
        // sounds, on the blind filter's word alone; between the chimes, where the blind
        // one believes the doors open and this one that the train stands.
        var agree = [Double](repeating: 0, count: D), agreed = 0.0
        for d in 0..<D { agree[d] = (wm[d] / sM) * (wb[d] / sB); agreed += agree[d] }
        let still = (wbSt[chime] + wbSt[model.close_chime_state] + wbSt[model.open_state] * (wmSt.reduce(0, +) / sM)) / sB
        var v = 0.0
        for s in nSt..<n { v += f.alpha[s] * model.v[s] }
        let before = f.tracker!.u
        let factor = f.tracker!.step(
            acc: (from.accLive + to.accLive) * 0.5, turning: max(from.turning, to.turning),
            turn: turnBetween(from.liveQ, to.liveQ), v: v, w: agree, wStill: still, wNone: max(1 - agreed - still, 0),
            dq: from.resting && to.resting ? quatMul(to.liveQ, quatConj(from.liveQ)) : nil, allDv: p.heard)
        let y = f.tracker!.y
        if before.known {
            step.reading = -simd_dot(y, before.u)
            if v > model.along["CROSS_MIN_V"]! { step.yawCross = -(y.x * before.u.y - y.y * before.u.x) / v }
        }
        step.factor = factor.map { Float($0) }
        step.uFrame = f.tracker!.uFrame

        // this filter's step, weighed
        let (a, jumped) = weighed(f.alpha, b, heard: p.heard, factor: factor, sp: sp, mp: mp)
        let total = a.reduce(0, +)
        f.alpha = a.map { $0 / total }
        // the belief jumped: it wasn't following the train, and so neither was the direction
        if p.heard { f.tracker!.forget(pr * jumped * b[chime] / total) }
        learnRumble(&f, jumped: pr * jumped * b[chime] / total, p)
        return step
    }

    /// The rumble's offset forgets as much as the belief jumped (by a re-anchor from a
    /// speed no train stops from), then learns from where the belief now stands.
    private func learnRumble(_ f: inout Filter, jumped: Double, _ p: Pending) {
        guard f.rumble != nil else { return }
        if p.heard, jumped.isFinite { f.rumble!.forget(jumped) }
        if f.seenChime { f.rumble!.update(Double(p.frame.rumbleDb), post: f.alpha, v: model.v) }
    }

    /// The transition's probabilities, between standing states and the rest, each weighed
    /// by the rumble's AR(1) observation on the step (not the re-anchor's).
    private func arWeighed(_ obs: (y: Double, sd: Double)) -> (s: [Double], m: [Double]) {
        let af = dmus.map { rumble!.factor(obs, dmu: $0) }
        return ((0..<sP.count).map { sP[$0] * af[sDmu[$0]] }, (0..<mP.count).map { mP[$0] * af[mDmu[$0]] })
    }

    /// One step: alpha through the transition (probabilities `sp`, `mp`), each speed change
    /// weighed by `factor` (nil: not weighed), with the re-anchor if a chime is `heard`;
    /// times the emissions `b` (not normalised). Also: how much of it re-anchored from a
    /// speed no train stops from (before the emissions).
    private func weighed(_ alpha: [Double], _ b: [Double], heard: Bool, factor: [Double]? = nil,
                         sp: [Double], mp: [Double]) -> (a: [Double], jumped: Double) {
        var a = [Double](repeating: 0, count: n)
        let stay = factor?[dv0] ?? 1
        for e in 0..<sFrom.count { a[sTo[e]] += stay * alpha[sFrom[e]] * sp[e] }
        mFrom.withUnsafeBufferPointer { fr in mTo.withUnsafeBufferPointer { tt in mp.withUnsafeBufferPointer { pp in
            alpha.withUnsafeBufferPointer { al in a.withUnsafeMutableBufferPointer { out in
                if let factor {
                    factor.withUnsafeBufferPointer { fa in mDv.withUnsafeBufferPointer { dv in
                        for e in 0..<fr.count { out[tt[e]] += fa[dv[e]] * al[fr[e]] * pp[e] }
                    } }
                } else {
                    for e in 0..<fr.count { out[tt[e]] += al[fr[e]] * pp[e] }
                }
            } }
        } } }
        var jumped = 0.0
        if heard {
            let pr = model.p_reanchor
            var into = 0.0
            for s in 0..<n {
                let x = alpha[s] * (factor?[reDv[s]] ?? 1)
                into += x
                if jump[s] { jumped += x }
            }
            for j in 0..<n { a[j] *= 1 - pr }
            a[model.open_chime_state] += pr * into
        }
        for j in 0..<n { a[j] *= b[j] }
        return (a, jumped)
    }

    /// Emission likelihoods from log emissions, scaled to a maximum of 1.
    private func likelihoods(_ lb: [Double]) -> [Double] {
        let top = lb.max()!
        return lb.map { exp($0 - top) }
    }

    private func normalised(_ x: [Double]) -> [Double] {
        let total = x.reduce(0, +)
        return total > 0 ? x.map { $0 / total } : model.prior
    }

    /// The distance a second at this belief adds to a leg: its mean speed, or none if the
    /// train is more likely standing.
    private func travelled(_ alpha: [Double]) -> Double {
        var moving = 0.0, mean = 0.0
        for k in nSt..<n { moving += alpha[k]; mean += alpha[k] * model.v[k] }
        return moving < 0.5 ? 0 : mean
    }

    private func summarise(_ alpha: [Double], second: Int) -> Belief {
        var b = Belief(second: second)
        var m2 = 0.0
        b.modeP = [Double](repeating: 0, count: 6)
        b.regimeP = [Double](repeating: 0, count: nR)
        b.speedHist = [Float](repeating: 0, count: Int((model.v.max()!).rounded(.up)) + 1)
        b.speedStep = model.dv
        b.speedP = [Double](repeating: 0, count: Int((model.v.max()! / model.dv).rounded()) + 1)
        for k in 0..<n {
            b.speedMean += alpha[k] * model.v[k]
            m2 += alpha[k] * model.v[k] * model.v[k]
            b.modeP[model.mode[k]] += alpha[k]
            b.speedP[Int((model.v[k] / model.dv).rounded())] += alpha[k]
            if k >= nSt {
                b.speedHist[Int(model.v[k])] += Float(alpha[k])
                b.regimeP[(k - nSt) / nV] += alpha[k]
                b.speedMoving += alpha[k] * model.v[k]
            }
        }
        b.speedSd = (max(m2 - b.speedMean * b.speedMean, 0)).squareRoot()
        b.pStanding = 1 - b.modeP[0]
        if b.modeP[0] > 0 { b.regimeP = b.regimeP.map { $0 / b.modeP[0] }; b.speedMoving /= b.modeP[0] }
        return b
    }

    /// The stops so far, with the door chimes heard around each and its station.
    /// Which trip this is (RideTimetable.trip), from the stops in the most likely explanation
    /// and when their doors closed, once the position is confident.
    private func trip(_ b: Belief) -> (Belief.Trip, [(station: String, time: Double)]) {
        guard let timetable, !timetable.trips.isEmpty else { return (.missing, []) }
        guard let place = b.place, place.confidence > 0.9 else { return (.notYetKnown, []) }
        if timetable.onlyUnknown(patternP: stationLayer.patternP) { return (.unknownPattern, []) }
        let stations = model.track.stations
        let stops = b.stopLog.compactMap { s -> (station: Int, closed: Double)? in
            guard let name = s.station, let i = stations.firstIndex(of: name), let closed = s.closed else { return nil }
            return (i, timetable.started + Double(closed))
        }
        guard let trip = timetable.trip(patternP: stationLayer.patternP, stops: stops) else { return (.noneFits, []) }
        return (.trip(trip.name), zip(trip.stops, trip.departures).map { (stations[$0], $1) })
    }

    private func stopLog() -> [Belief.Stop] {
        let names = stationLayer.pathNames()
        return stopTimes.indices.map { k in
            let lo = stopStood[k] - 5, hi = k + 1 < stopTimes.count ? stopStood[k + 1] - 5 : Int.max
            let opened = openEdges.first { $0 >= lo && $0 < hi }
            let closed = closeEdges.first { $0 >= (opened ?? lo) && $0 < hi }
            return Belief.Stop(at: stopTimes[k], stood: stopStood[k], opened: opened, closed: closed,
                               station: k < names.count ? names[k] : nil, left: stopLeft[k])
        }
    }

    /// Adds log p(line spectrum | speed) - log p(no lines) to the moving states (every
    /// regime alike), scaled so that it says which speed, never whether moving. Returns it
    /// per speed.
    @discardableResult
    private func addComb(_ c: Model.Comb, _ spec: [Float], _ lb: inout [Double]) -> [Double] {
        var ll = [Double](repeating: 0, count: nV)
        var buffer = spec
        /// The spectrum max-pooled over `extra` more bins each side.
        func pooled(_ extra: Int) -> [Float] {
            guard extra > 0 else { return spec }
            Filters.maximum(spec, size: 2 * extra + 1, into: &buffer)
            return buffer
        }
        /// Which prominence bin `z` is in (numpy's digitize).
        func bin(_ z: Float, _ edges: [Double]) -> Int {
            var k = 0
            while k < edges.count, Double(z) >= edges[k] { k += 1 }
            return k
        }
        for p in c.partials {
            let s = pooled(p.extra)
            for v in 0..<nV where p.bin[v] >= 0 { ll[v] += p.table[p.band[v]][bin(s[p.bin[v]], c.z_edges)] }
        }
        let top = ll.max()!
        var mean = 0.0
        for v in 0..<nV { mean += exp(ll[v] - top) }
        let norm = top + log(mean / Double(nV))
        for v in 0..<nV {
            ll[v] -= norm
            for r in 0..<nR { lb[nSt + r * nV + v] += ll[v] }
        }
        return ll
    }

    /// How well a line-spectrum likelihood (per speed) backs speed `v`: its best value within 1 m/s.
    private func evidence(_ rel: [Double], at v: Double) -> Double {
        let k = Int((v / model.dv).rounded()) - 1, r = Int(1 / model.dv)
        var best = -Double.infinity
        for i in max(k - r, 0)...min(max(k + r, 0), nV - 1) { best = max(best, rel[i]) }
        return best
    }

    private func addLevel(_ q: Model.Level, _ x: Double, _ lb: inout [Double]) {
        for k in 0..<n {
            let z = (x - q.mu[k]) / q.sd
            lb[k] += q.weight * log((1 - model.level_outlier) * exp(-0.5 * z * z) + model.level_outlier * model.level_floor)
        }
    }
}

/// Takes the steady lines out of a line spectrum (features/comb.py, subtract_background):
/// per bin, the excess power over the floor less its mean or a percentile over a window of
/// earlier seconds, clipped at 0. Feed it every second's spectrum, in order.
struct SteadyLines {
    private var past: [[Float]] = []  // excess power of the recent seconds, oldest first
    private var count = 0  // seconds seen

    mutating func removeSteady(_ spec: [Float], _ s: Model.Steady) -> [Float] {
        let e = spec.map { max(powf(10, $0 / 10) - 1, 0) }
        // the background of second t is seconds [hi - window, hi), hi = t - gap + 1
        let t = count
        let hi = max(t - s.gap + 1, 0), lo = max(hi - s.window, 0)
        var out = spec
        if hi > 0 {
            let rows = past[(past.count - (t - lo))..<(past.count - (t - hi))]
            let m = rows.count
            var col = [Float](repeating: 0, count: m)
            for k in 0..<e.count {
                let bg: Double
                if let q = s.percentile {
                    for (i, r) in rows.enumerated() { col[i] = r[k] }
                    col.sort()
                    let pos = q / 100 * Double(m - 1)
                    let i = Int(pos), frac = Float(pos - Double(i))
                    bg = Double(i + 1 < m ? col[i] + (col[i + 1] - col[i]) * frac : col[i])
                } else {
                    var sum = 0.0
                    for r in rows { sum += Double(r[k]) }
                    bg = sum / Double(m)
                }
                out[k] = Float(10 * log10(1 + max(Double(e[k]) - bg, 0)))
            }
        } else {
            for k in 0..<e.count { out[k] = Float(10 * log10(1 + Double(e[k]))) }
        }
        past.append(e)
        if past.count > s.window + s.gap { past.removeFirst() }
        count += 1
        return out
    }
}

extension Belief.Spectrum {
    /// Fills in the lines at the speed comb `c`'s likelihood `rel` backs most.
    fileprivate mutating func own(_ c: Model.Comb, _ rel: [Double], _ engine: InferenceEngine) {
        guard let best = engine.best(rel) else { return }
        ownLines = engine.combLines(c, speed: best.speed).map { $0 * hzPerBin }
        ownStrength = best.strength
    }
}
