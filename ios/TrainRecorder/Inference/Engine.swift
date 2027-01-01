import Foundation
import simd

/// The online version of phone-sensor-fusion's model: per second, phone state ->
/// emissions (with sensor band-power gates and 0.5-1.5 Hz sway) -> one forward step of the
/// 4-stopped / 4-regime HMM over (mode, regime, speed), weighed by the along-track
/// acceleration and AR(1) rumble -> coupled 1 Hz Rao-Blackwellized particle filter
/// (`OnlinePF`, Stations.swift) with 1-leg causal stop-time rewind. Only the past is used.
/// Not thread-safe: use from one queue.
final class InferenceEngine {
    struct Options: Sendable {
        var accel = true  // the along-track acceleration, and with it the yaw rate from the sideways one
        var gyroYaw = true  // the gyro's strictly causal yaw rate, phone resting (and yaw->speed feedback)
        var heading = true
        static let causal = Options(gyroYaw: false)
        static let exact = Options(accel: false, gyroYaw: false, heading: false)
    }

    private static let reanchorOpen: UInt8 = 1
    private static let reanchorClose: UInt8 = 2

    /// The hidden-state belief and what rides along with it.
    private struct Filter {
        var alpha: [Double]
        var tracker: AlongLive?  // (not before the gyro frame can be used)
        var from: Pending?  // the second this belief is about; nil before the first
        var rumble: RumbleLive?
        var seenDoor = false  // the belief has been sure of a door cycle
        var leftDoor = false  // ... and then of having left it
        var jumpedOpen = 0.0  // P(at OPEN_CHIME by a re-anchor jump)
        var jumpedClose = 0.0  // P(at CLOSE_CHIME by a re-anchor jump)
    }

    /// What a step did, beyond the belief.
    private struct Step {
        var factor: [Float]?  // the acceleration's weight on each speed change (nil: none)
        var known = false  // whether the tracker knew the direction of travel, and gravity
        var axis: SIMD3<Double>?  // the track's axis from the sway alone, gyro frame (nil: not known)
        var isStop = false  // whether the tracker had the train standing at a door chime
        var yawCross: Double?  // the yaw rate the sideways acceleration implied in the second stepped from
        var across: Double?  // raw lateral acceleration (m/s^2) when locked and pLat < 0.25^2
        var uFrame: SIMD3<Double>?  // the direction of travel the tracker believes after the step, gyro frame
        var reading: Double?  // m/s^2 along the track, where the direction is known
        var b: [Double]  // the emission likelihoods used, scaled to a maximum of 1
        var ar: (y: Double, sd: Double)?  // the rumble's AR(1) observation on the step, if it weighed it
    }

    /// A second whose prompt measurements are in but whose accelerometer spectrum isn't.
    private struct Pending {
        let frame: Frame
        let lbPrompt: [Double]  // log emissions from prompt measurements (no wheel, no rumble, full tone)
        let phoneState: Int  // resting, held, handled
        let swayDb: Double  // 0.5-1.5 Hz sway power, dB
        let toneRel: [Double]  // the motor tone's relative log-likelihood per speed
        let toneSteady: [Float]  // the audio line spectrum with its steady lines out
        let heard: UInt8  // bitmask: reanchorOpen (1) | reanchorClose (2)
        let heardSmooth: UInt8  // for smoothing: only the first door-chime cluster may re-anchor
        let along: AlongSecond  // what the acceleration's tracker reads
    }

    /// A settled second: what smoothing, causal rewind, and exact Layer 1 stats need.
    private struct Kept {
        let alpha: [Float]  // the filter's belief
        let b: [Float]  // the emission likelihoods, scaled to a maximum of 1
        let lbBase: [Float]  // nSt + nV log emissions (with wheel for settled, without wheel for pending; no rumble/tone-gate)
        let toneRel: [Float]  // nV motor tone relative log-likelihood (for tone-gate refresh on rewind)
        let rumbleDb: Double
        let heard: UInt8  // for smoothing (first chime cluster only)
        let heardOnline: UInt8  // for online filter
        let factor: [Float]?  // the acceleration's weight on the step into this second
        let ar: (y: Double, sd: Double)?  // the rumble's AR(1) observation on the step into this second
        let v: Double, vSd: Double, running: Double, pStopped: Double
    }

    /// A settled second, from the start: what rewind and PF measurements need.
    private struct Second {
        let along: AlongSecond
        var heading: TravelHeading.Second
        var yawCross: Double?, axis: SIMD3<Double>?, isStop = false

        init(_ p: Pending) {
            let f = p.frame
            along = p.along
            heading = .init(liveQ: f.liveQ, attitude: f.attitude, magAccuracy: f.magAccuracy)
        }

        mutating func left(by step: Step) {
            (yawCross, heading.uFrame, axis, isStop) = (step.yawCross, step.uFrame, step.axis, step.isStop)
        }
    }

    let model: Model
    let options: Options
    let features: FeatureExtractor
    private let along: AlongConstants
    private let n: Int, nSt: Int, nV: Int, nR: Int
    private let sFrom: [Int], sTo: [Int], sP: [Double]
    private let mFrom: [Int], mTo: [Int], mP: [Double], mDv: [Int]
    private let dvs: [Double]
    private let reDv: [Int]
    private let dv0: Int
    private let openStays: Int
    private let closeStays: Int
    private let door: [Int]
    private let jump: [Bool]
    private let stateToVGrid: [Int]
    private let rumble: RumbleLive?
    private let dmus: [Double], sDmu: [Int], mDmu: [Int]
    private var settled: Filter
    private var pending: [Pending] = []
    private var lastPrepared: Pending?
    private var toneRecent: [Double] = []
    private var wheelRecent: [Double?] = []
    private static let evidenceSpan = 5

    private(set) var lastFrame: Frame?
    private(set) var lastToneSteady: [Float]?
    private(set) var lastAccelSpec: (second: Int, spec: [Float], steady: [Float])?
    private(set) var lastSettled: (second: Int, v: Double, moving: Double)?
    private(set) var lastTracked: (second: Int, u: SIMD2<Double>, known: Bool, yawCross: Double?)?
    private var lastWheel: Belief.Spectrum?
    var spectra: ((_ tone: [Float]?, _ accel: [Float]?) -> Void)?

    private var toneHistory = SteadyLines()
    private var accelHistory = SteadyLines()

    // Boarding chime detector (model/stations.py, start())
    private var chimeRun = [0.0, 0.0]
    private var firstHeard: Int?  // first second (> 0) with any heard chime (for _first_chime_only)

    // Settled history
    private var kept: [Kept] = []
    private var seconds: [Second] = []
    private var run = [0.0]  // cumulative settled distance (0 while standing)
    private var wasStanding: [Bool] = []  // per current second t, whether modeP[0] < 0.5
    private var distNow = [0.0]  // cumulative current distance by start of second t

    // Stop log metadata synced with OnlinePF.tStops
    private var stopTimes: [Int] = []
    private var stopStood: [Int] = []
    private var stopLeft: [Int?] = []
    private var legs: [Double] = []
    private var openEdges: [Int] = [], closeEdges: [Int] = []
    private var openArmed = true, closeArmed = true
    private var since = 0.0

    // 1 Hz Rao-Blackwellized particle filter + 1-leg causal rewind state
    private let pf: OnlinePF
    private var stopCkpt: (tChk: Int, snap: OnlinePF.Snapshot)?
    private var pendingRewind: (tDoor: Int, tRw: Int)?
    private let timetable: RideTimetable?

    // The stops at 10 Hz (StopEvents.swift), and what this model believed a second ago, which
    // is all of it that they may use
    private var stopEvents: StopEventFilter
    private(set) var stopTimeline: StopTimeline
    private var secondAgo = (context: StopEventFilter.Context(), speed: 0.0, served: 0.0, liveOK: false)

    init(model: Model, options: Options = Options(), deviceMotion: Bool = true, timetable: RideTimetable? = nil) {
        self.timetable = timetable
        self.model = model
        self.options = options
        features = FeatureExtractor(model: model, deviceMotion: deviceMotion)
        (stopEvents, stopTimeline) = (StopEventFilter(model: model), StopTimeline(model: model))
        along = AlongConstants(model.along)
        (n, nSt, nV, nR) = (model.n, model.n_stopped, model.n_v, model.n_r)
        var dvIndex: [Double: Int] = [:]
        var dvs: [Double] = []
        func index(_ d: Double) -> Int {
            let key = d == 0 ? 0.0 : d
            if let k = dvIndex[key] { return k }
            dvIndex[key] = dvs.count
            dvs.append(key)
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
        openStays = zip(sf, st).enumerated().first { $1.0 == model.open_chime_state && $1.1 == model.open_chime_state }!.offset
        closeStays = zip(sf, st).enumerated().first { $1.0 == model.close_chime_state && $1.1 == model.close_chime_state }!.offset
        door = [model.open_chime_state, model.open_state, model.close_chime_state]
        reDv = model.v.map { index(-$0) }
        jump = model.v.map { $0 > model.along["MAX_DV"]! }
        var s2v = [Int](repeating: 0, count: n)
        for r in 0..<nR { for j in 0..<nV { s2v[nSt + r * nV + j] = 1 + j } }
        stateToVGrid = s2v
        (sFrom, sTo, sP, mFrom, mTo, mP, mDv, self.dvs) = (sf, st, sp, mf, mt, mp, md, dvs)
        rumble = (model.level["rumble"] ?? nil).map { RumbleLive($0, model: model) }
        if let r = rumble, r.usesAR, let mu = model.level["rumble"]??.mu {
            var at: [Double: Int] = [:], dmus: [Double] = []
            func index2(_ i: Int, _ j: Int) -> Int {
                let d = mu[j] - r.phi * mu[i]
                let key = d == 0 ? 0.0 : d
                if let k = at[key] { return k }
                at[key] = dmus.count
                dmus.append(key)
                return dmus.count - 1
            }
            sDmu = zip(sf, st).map(index2)
            mDmu = zip(mf, mt).map(index2)
            self.dmus = dmus
        } else {
            (dmus, sDmu, mDmu) = ([], [], [])
        }
        settled = Filter(alpha: model.prior, rumble: rumble)
        let useYaw = options.accel || options.gyroYaw
        pf = OnlinePF(
            model: model, patterns: timetable?.patterns,
            useYaw: useYaw, useGyroYaw: options.gyroYaw, useHeading: options.heading,
            yawFeedback: options.accel && options.gyroYaw
        )
    }

    func process() -> [Belief] {
        var out: [Belief] = []
        while let b = processNext() {
            if !out.isEmpty { out[out.count - 1].track = nil }
            out.append(b)
        }
        return out
    }

    func processNext() -> Belief? {
        guard features.promptReady else { return nil }
        let frame = features.makePromptFrame()
        let tWall = frame.second
        lastFrame = frame
        spectra?(frame.toneSpec, nil)

        // Causal boarding chime detector (model/stations.py, start())
        if pf.tChime0 == nil {
            let s = model.stations
            let chMin = s["START_CHIME_MIN"]!, chS = s["START_CHIME_S"]!
            for (k, x) in [frame.openChime, frame.closeChime].enumerated() {
                chimeRun[k] = Double(x) >= chMin ? chimeRun[k] + Double(x) : 0
                if chimeRun[k] >= chS { pf.tChime0 = tWall }
            }
        }

        let prepared = prepare(frame)
        lastPrepared = prepared
        lastToneSteady = prepared.toneSteady
        pending.append(prepared)

        // Settle every second whose accelerometer spectrum has now arrived
        while features.lateReady, !pending.isEmpty {
            let spec = features.makeAccelSpec()
            settle(pending.removeFirst(), spec, raw: features.accelRaw, tWall: tWall)
        }

        // 1-leg causal stop-time rewind when delay after arriving door chime completes
        let sNow = kept.count - 1
        if pf.active, let rw = pendingRewind, tWall >= rw.tRw {
            pendingRewind = nil
            if let ckpt = stopCkpt, sNow > ckpt.tChk {
                rewindLastLeg(tChk: ckpt.tChk, snapChk: ckpt.snap, sNow: sNow, tDoorRw: rw.tDoor, tRw: tWall)
                stopCkpt = (sNow, pf.snapshot())
            }
        }

        // Roll unsettled tail on a snapshot of settled + PF (no resampling, no stop recording)
        let pfSaved = pf.snapshot()
        var now = settled
        var runNow = run
        var ahead = 0.0
        var reading: Double?
        var pendingSteps: [Step] = []
        pendingSteps.reserveCapacity(pending.count)
        var tailSeconds: [AlongSecond] = []
        tailSeconds.reserveCapacity(pending.count)

        for p in pending {
            let tCur = p.frame.second
            let step: Step
            if tCur == 0 {
                step = advance(&now, p.lbPrompt, p, pfCallback: nil)
                _ = pf.observeFrame0(now.alpha, recordStops: false)
            } else {
                let prevAlong = tailSeconds.last ?? seconds[tCur - 1].along
                let prev2Along: AlongSecond? = tailSeconds.count >= 2
                    ? tailSeconds[tailSeconds.count - 2]
                    : (tCur - 2 >= 0 ? (tCur - 2 < seconds.count ? seconds[tCur - 2].along : tailSeconds.first) : nil)
                let gy = pf.causalGyroYaw(prev2: prev2Along, prev: prevAlong, cur: p.along)
                step = advance(&now, p.lbPrompt, p) { alPre, vPrev, known, across, uFrame in
                    let hdg: Double? = (self.options.heading && known)
                        ? uFrame.flatMap { TravelHeading.compass($0, liveQ: prevAlong.liveQ, attitude: self.frameAttitude(tCur - 1), magAccuracy: self.frameMagAcc(tCur - 1), model: self.model) }
                        : nil
                    let res = self.pf.advance(
                        tStep: tCur - 1, vPrev: vPrev, alStep: alPre,
                        handledNext: p.phoneState == 2, gyroYawNext: gy,
                        ycObsNum: known ? across : nil, headingDeg: hdg,
                        doResample: false, recordStops: false
                    )
                    return (res.alpha, res.yawFactorV)
                }
                _ = pf.maybeActivate(tCur, now.alpha, recordStops: false)
            }
            tailSeconds.append(p.along)
            reading = step.reading
            pendingSteps.append(step)
            let ran = travelled(now.alpha)
            runNow.append(runNow.last! + ran)
            if let lastStop = stopTimes.last, tCur > lastStop { ahead += ran }
        }
        let pfSum = pf.summary(topK: 5)
        let trackPos = pf.positions(stopTimes: stopTimes, dist: runNow)
        pf.restore(pfSaved, restoreRng: true)

        var b = summarise(now.alpha, second: tWall)
        let stand = b.modeP[0] < 0.5
        wasStanding.append(stand)
        distNow.append(distNow.last! + b.speedMean)

        // Track when the train leaves the latest stop
        if !stopTimes.isEmpty {
            let lastIdx = stopTimes.count - 1
            if tWall > stopTimes[lastIdx], !stand, stopLeft[lastIdx] == nil {
                stopLeft[lastIdx] = tWall
            }
        }
        // Leading edges of door chimes for the stop log
        let pOpen = now.alpha[model.open_chime_state], pClose = now.alpha[model.close_chime_state]
        if openArmed, pOpen > 0.5 { openArmed = false; openEdges.append(tWall) } else if pOpen < 0.1 { openArmed = true }
        if closeArmed, pClose > 0.5 { closeArmed = false; closeEdges.append(tWall) } else if pClose < 0.1 { closeArmed = true }

        followStop(frame, now, b, pfSum)

        b.phoneState = prepared.phoneState
        b.accelInUse = pendingSteps.last?.known ?? false
        b.accelReading = b.accelInUse ? reading : nil
        b.accelDial = now.tracker?.dial(attitude: frame.liveQ, time: Double(tWall) + 0.5)
        b.stops = stopTimes.count
        b.legs = legs
        b.distanceSinceStop = since + ahead
        b.stations = pfSum.stations
        b.patterns = zip(pf.patterns, pfSum.patternP).map {
            Belief.Pattern(name: $0.name, route: $0.route, southbound: $0.direction == 0, isUnknown: $0.isUnknown, p: $1)
        }
        b.pReal = pfSum.pReal
        b.place = pfSum.place
        b.stopLog = stopLog(pathNames: pfSum.pathNames, second: tWall)
        b.standing = standing(b)
        b.track = Track(stepS: 1, positionM: trackPos,
                        stationM: pfSum.pathDirection.map { model.track.stationM(southbound: $0 == 0) } ?? [],
                        stations: model.track.stations, confidence: b.place?.confidence ?? 0)
        b.trainPositionP = pfSum.deltaHist
        b.trainPositionMean = pfSum.deltaMean
        b.trainPositionSd = pfSum.deltaSd
        b.trainPositionMaxM = model.pf.DELTA_MAX_M
        b.trackPositionM = pfSum.sMean
        (b.trip, b.schedule) = trip(b, patternP: pfSum.patternP)
        if let p = pending.last ?? lastPrepared {
            toneRecent.append(evidence(p.toneRel, at: b.speedMean))
            if toneRecent.count > Self.evidenceSpan { toneRecent.removeFirst() }
        }
        b.toneEvidence = toneRecent.isEmpty ? nil : toneRecent.reduce(0, +) / Double(toneRecent.count)
        let wheel = wheelRecent.compactMap { $0 }
        b.wheelEvidence = wheelRecent.last.flatMap { $0 } == nil || wheel.isEmpty ? nil : wheel.reduce(0, +) / Double(wheel.count)
        b.levels = levels(frame, swayDb: prepared.swayDb, alpha: now.alpha,
                          rumble: now.seenDoor ? now.rumble?.delta : nil, phoneState: prepared.phoneState)
        b.tone = Belief.Spectrum(second: tWall, db: prepared.toneSteady, raw: frame.toneRaw,
                                 hzPerBin: Double(model.dsp.fs) / Double(model.dsp.tone.nfft),
                                 lines: combLines(model.tone, speed: b.speedMoving).map { $0 * Double(model.dsp.fs) / Double(model.dsp.tone.nfft) },
                                 speed: b.speedMoving, moving: b.modeP[0], used: true)
        b.wheel = lastWheel
        return b
    }

    /// Take the second's ten ticks into the stop events and instances, and tell those where the
    /// train is. now: the filter after this second; b: its belief.
    private func followStop(_ frame: Frame, _ now: Filter, _ b: Belief, _ where_: OnlinePF.Summary) {
        var c = secondAgo.context
        // gravity and the heading as the step out of the second before left them
        if let k = now.tracker, secondAgo.liveOK { (c.gravity, c.gravityVar, c.forward) = (k.gHat, k.P, k.locked ? k.uFrame : nil) }
        for tick in frame.ticks {
            let tail = stopEvents.step(tick, c)
            stopTimeline.step(stopEvents.tick, tail: tail, speed: secondAgo.speed, served: secondAgo.served)
        }
        let known = pf.active && (where_.sSd ?? .infinity) < 200
        stopTimeline.locate(served: where_.served, near: known ? where_.near : nil, place: where_.nearest)

        let k = model.stop_events.constants
        var next = StopEventFilter.Context()
        for s in 0..<n {
            if model.v[s] >= k.V_FAST { next.pFast += now.alpha[s] }
            if model.v[s] >= k.V_CHIME_FAST { next.pChimeFast += now.alpha[s] }
            if s < nSt { next.pStopped += now.alpha[s] }
        }
        next.rumbleOffset = now.seenDoor ? now.rumble?.delta : nil
        secondAgo = (next, b.speedMean, where_.served, frame.liveOK)
    }

    /// The stop the train is standing at or has just left, named as the stop log has it if it is in there yet.
    private func standing(_ b: Belief) -> Belief.Standing? {
        guard let s = stopTimeline.shown(at: Double(b.second + 1)) else { return nil }
        if let i = b.stopLog.lastIndex(where: { $0.instance?.id == s.instance.id }) {
            if let station = b.stopLog[i].station, let place = b.place, place.last == station {
                return .init(instance: s.instance, station: station, confidence: place.confidence, number: i + 1)
            }
            return .init(instance: s.instance, station: s.place?.station, confidence: s.place?.p ?? 0, number: i + 1)
        }
        return .init(instance: s.instance, station: s.place?.station, confidence: s.place?.p ?? 0, number: b.stopLog.count + 1)
    }

    private func frameAttitude(_ t: Int) -> Quat? {
        if t < seconds.count { return seconds[t].heading.attitude }
        let idx = t - seconds.count
        return idx >= 0 && idx < pending.count ? pending[idx].frame.attitude : nil
    }

    private func frameMagAcc(_ t: Int) -> Int? {
        if t < seconds.count { return seconds[t].heading.magAccuracy }
        let idx = t - seconds.count
        return idx >= 0 && idx < pending.count ? pending[idx].frame.magAccuracy : nil
    }

    /// Sync UI stop metadata (`stopTimes`, `stopStood`, `stopLeft`, `legs`) with `pf.tStops`.
    private func syncStops() {
        while stopTimes.count < pf.tStops.count {
            let tStop = pf.tStops[stopTimes.count]
            var stood = tStop
            if tStop < wasStanding.count, wasStanding[tStop] {
                while stood > 0 && wasStanding[stood - 1] { stood -= 1 }
            }
            if let prev = stopTimes.last {
                let dPrev = prev < distNow.count ? distNow[prev] : (distNow.last ?? 0)
                let dCur = tStop < distNow.count ? distNow[tStop] : (distNow.last ?? 0)
                legs.append(max(dCur - dPrev, 0))
            }
            stopTimes.append(tStop)
            stopStood.append(stood)
            stopLeft.append(nil)
            since = 0
        }
    }

    /// The vibration, sway, and rumble levels of second `f`, and what `alpha` expects of each.
    private func levels(_ f: Frame, swayDb: Double, alpha: [Double], rumble: Double?, phoneState: Int) -> [Belief.Level] {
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
        let swayKey = phoneState == 0 ? "sway" : (model.level["sway_held"] ?? nil != nil ? "sway_held" : "sway")
        return [
            level("Vib", "vib", Double(f.vibDb), offset: 0, used: phoneState == 0),
            level("Sway", swayKey, swayDb, offset: 0, used: phoneState < 2),
            level("Rumble", "rumble", Double(f.rumbleDb), offset: rumble, used: rumble != nil),
        ].compactMap { $0 }
    }

    private func combLines(_ c: Model.Comb, speed: Double) -> [Double] {
        let v = min(max(Int((speed / model.dv).rounded()) - 1, 0), nV - 1)
        return c.partials.map { $0.bin[v] }.filter { $0 >= 0 }.map(Double.init)
    }

    private static func ramp(_ x: Double, _ bounds: [Double]) -> Double {
        let lo = bounds[0], hi = bounds[1]
        let w = (x - lo) / (hi - lo)
        return w <= 0 ? 0 : (w >= 1 ? 1 : w)
    }

    private func toneRumbleGate(_ rumbleDb: Double, offset: Double) -> Double {
        guard rumbleDb.isFinite else { return 1.0 }
        return Self.ramp(rumbleDb - offset, model.power_gates.tone_rumble_db)
    }

    /// Everything about a second that doesn't wait for the accelerometer spectrum.
    private func prepare(_ f: Frame) -> Pending {
        let g = Double(f.gyroRms)
        let state = g < model.phone.resting_max ? 0 : g < model.phone.held_max ? 1 : 2
        let swayDb = AlongPrefix.swayDb(f.swayCov)

        var lb = [Double](repeating: 0, count: n)
        for (name, x, st) in [("open", f.openChime, model.open_chime_state), ("close", f.closeChime, model.close_chime_state)] {
            let cat = (Double(x) >= model.chime_edges[0] ? 1 : 0) + (Double(x) >= model.chime_edges[1] ? 1 : 0)
            let c = model.chime[name]!
            for k in 0..<n { lb[k] += c.log_out[cat] }
            lb[st] += c.log_in[cat] - c.log_out[cat]
        }
        let toneSteady = toneHistory.removeSteady(f.toneSpec, model.steady["tone"]!)
        let toneRel = addComb(model.tone, toneSteady, &lb, weight: 1.0)
        if state == 0 {
            if let v = model.level["vib"] ?? nil { addLevel(v, Double(f.vibDb), &lb) }
            if let s = model.level["sway"] ?? nil { addLevel(s, swayDb, &lb) }
        } else if state == 1 {
            if let s = model.level["sway_held"] ?? nil { addLevel(s, swayDb, &lb) }
        }
        var heard: UInt8 = 0
        if Double(f.openChime) >= model.chime_edges[0] { heard |= Self.reanchorOpen }
        if Double(f.closeChime) >= model.chime_edges[0] { heard |= Self.reanchorClose }
        if heard != 0, f.second > 0, firstHeard == nil { firstHeard = f.second }
        let heardSmooth: UInt8 = (heard != 0 && f.second > 0 && f.second <= firstHeard! + 20) ? heard : 0

        let before = lastPrepared, strong = model.along["CHIME_STRONG"]!
        let (open, close) = (Double(f.openChime), Double(f.closeChime))
        let along = AlongSecond(
            acc: f.accLive, liveQ: f.liveQ, liveOK: f.liveOK, sway: f.swayCov, turning: pow(10, g),
            phone: state, phoneBefore: before?.phoneState ?? state,
            turnedBy: before.map { quatMul(f.liveQ, quatConj($0.frame.liveQ)) },
            opening: open >= strong && Double(before?.frame.openChime ?? 0) >= strong,
            closing: close >= strong && Double(before?.frame.closeChime ?? 0) >= strong)
        return Pending(frame: f, lbPrompt: lb, phoneState: state, swayDb: swayDb,
                       toneRel: toneRel, toneSteady: toneSteady,
                       heard: heard, heardSmooth: heardSmooth, along: along)
    }

    /// A second's accelerometer spectrum has arrived: settle Layer 1 and coupled PF.
    private func settle(_ p: Pending, _ accelSpec: [Float], raw: [Float], tWall: Int) {
        let t = p.frame.second
        spectra?(nil, accelSpec)
        let steady = accelHistory.removeSteady(accelSpec, model.steady["accel"]!)
        lastAccelSpec = (t, accelSpec, steady)
        var lb = p.lbPrompt
        var wheelRel: [Double]?
        let comb = p.phoneState < 2 ? model.wheel : nil
        if let comb {
            let gate = p.phoneState == 0
                ? Self.ramp(Double(p.frame.vibDb), model.power_gates.wheel_vib_db)
                : Self.ramp(p.swayDb, model.power_gates.wheel_sway_db)
            wheelRel = addComb(comb, steady, &lb, weight: gate)
        }
        let step: Step
        if t == 0 {
            step = advance(&settled, lb, p, pfCallback: nil)
            if pf.observeFrame0(settled.alpha, recordStops: true) {
                stopCkpt = (0, pf.snapshot())
                syncStops()
            }
        } else {
            let gy = pf.causalGyroYaw(prev2: t >= 2 ? seconds[t - 2].along : nil, prev: seconds[t - 1].along, cur: p.along)
            step = advance(&settled, lb, p) { alPre, vPrev, known, across, uFrame in
                let hdg: Double? = (self.options.heading && known)
                    ? uFrame.flatMap { TravelHeading.compass($0, liveQ: self.seconds[t - 1].heading.liveQ,
                                                             attitude: self.seconds[t - 1].heading.attitude,
                                                             magAccuracy: self.seconds[t - 1].heading.magAccuracy, model: self.model) }
                    : nil
                let res = self.pf.advance(
                    tStep: t - 1, vPrev: vPrev, alStep: alPre,
                    handledNext: p.phoneState == 2, gyroYawNext: gy,
                    ycObsNum: known ? across : nil, headingDeg: hdg,
                    doResample: true, recordStops: true
                )
                if res.hadMovedDoor {
                    self.pendingRewind = (tDoor: t, tRw: max(t + Int(self.model.pf.REWIND_DELAY_S), tWall))
                }
                self.syncStops()
                return (res.alpha, res.yawFactorV)
            }
            if pf.maybeActivate(t, settled.alpha, recordStops: true) {
                stopCkpt = (t, pf.snapshot())
                syncStops()
            }
        }
        let b = summarise(settled.alpha, second: t)
        let hzPerBin = 100 / Double(model.dsp.accel.nfft)
        lastWheel = Belief.Spectrum(second: t, db: steady, raw: raw, hzPerBin: hzPerBin,
                                    lines: model.wheel.map { combLines($0, speed: b.speedMoving).map { $0 * hzPerBin } } ?? [],
                                    speed: b.speedMoving, moving: b.modeP[0], used: comb != nil)
        lastSettled = (t, b.speedMean, b.modeP[0])
        if t > 0 {
            seconds[t - 1].left(by: step)
            if let u = settled.tracker?.u { lastTracked = (t - 1, u, step.known, step.yawCross) }
        }
        wheelRecent.append(wheelRel.map { evidence($0, at: b.speedMean) })
        if wheelRecent.count > Self.evidenceSpan { wheelRecent.removeFirst() }
        seconds.append(Second(p))
        kept.append(keep(settled.alpha, step, p, lbBase: lb))
        let ran = travelled(settled.alpha)
        run.append(run.last! + ran)
        if let lastStop = stopTimes.last, t > lastStop { since += ran }
    }

    private func keep(_ alpha: [Double], _ step: Step, _ p: Pending, lbBase: [Double]) -> Kept {
        var (v, v2, running, pStop) = (0.0, 0.0, 0.0, 0.0)
        for k in 0..<n {
            v += alpha[k] * model.v[k]
            v2 += alpha[k] * model.v[k] * model.v[k]
            if model.v[k] >= 3 { running += alpha[k] }
            if k < nSt { pStop += alpha[k] }
        }
        let nEmit = nSt + nV
        return Kept(
            alpha: alpha.map { Float($0) }, b: step.b.map { Float($0) },
            lbBase: lbBase.prefix(nEmit).map { Float($0) },
            toneRel: p.toneRel.map { Float($0) },
            rumbleDb: Double(p.frame.rumbleDb),
            heard: p.heardSmooth, heardOnline: p.heard,
            factor: step.factor, ar: step.ar,
            v: v, vSd: max(v2 - v * v, 0).squareRoot(), running: running, pStopped: pStop
        )
    }

    /// 1-leg causal stop-time rewind (model/infer.py, `_causal_smooth_leg_pf` + rewind loop).
    private func rewindLastLeg(tChk: Int, snapChk: OnlinePF.Snapshot, sNow: Int, tDoorRw: Int, tRw: Int) {
        // 1. Roll unsettled tail on a snapshot to collect tail kept/seconds and rumble offset
        let pfSaved = pf.snapshot()
        var now = settled
        var tailKept: [Kept] = []
        var tailSeconds: [Second] = []
        var tailSteps: [Step] = []
        var tailAlongs: [AlongSecond] = []
        for p in pending {
            let tCur = p.frame.second
            let prevAlong = tailAlongs.last ?? seconds[tCur - 1].along
            let prev2Along: AlongSecond? = tailAlongs.count >= 2
                ? tailAlongs[tailAlongs.count - 2]
                : (tCur - 2 >= 0 ? (tCur - 2 < seconds.count ? seconds[tCur - 2].along : tailAlongs.first) : nil)
            let gy = pf.causalGyroYaw(prev2: prev2Along, prev: prevAlong, cur: p.along)
            let step = advance(&now, p.lbPrompt, p) { alPre, vPrev, known, across, uFrame in
                let hdg: Double? = (self.options.heading && known)
                    ? uFrame.flatMap { TravelHeading.compass($0, liveQ: prevAlong.liveQ, attitude: self.frameAttitude(tCur - 1), magAccuracy: self.frameMagAcc(tCur - 1), model: self.model) }
                    : nil
                let res = self.pf.advance(
                    tStep: tCur - 1, vPrev: vPrev, alStep: alPre,
                    handledNext: p.phoneState == 2, gyroYawNext: gy,
                    ycObsNum: known ? across : nil, headingDeg: hdg,
                    doResample: false, recordStops: false
                )
                return (res.alpha, res.yawFactorV)
            }
            _ = pf.maybeActivate(tCur, now.alpha, recordStops: false)
            tailAlongs.append(p.along)
            tailSteps.append(step)
            tailSeconds.append(Second(p))
            tailKept.append(keep(now.alpha, step, p, lbBase: p.lbPrompt))
        }
        let rTailOff: Double? = now.seenDoor ? now.rumble?.delta : nil
        let rTailVar: Double = now.rumble?.offsetVar ?? 0
        pf.restore(pfSaved, restoreRng: true)

        // 2. Assemble prefix [0...tRw]
        var allSeconds = seconds
        allSeconds.reserveCapacity(seconds.count + tailSeconds.count)
        for (idx, sec) in tailSeconds.enumerated() {
            let tCur = seconds.count + idx
            if tCur > 0 { allSeconds[tCur - 1].left(by: tailSteps[idx]) }
            allSeconds.append(sec)
        }
        let allKept = kept + tailKept
        let LAll = allKept.count
        guard LAll > tChk + 1 else { return }

        // 3. Re-project prefix causally (with rumble refresh + sway-gated hold anchor)
        let reproj = reprojectPrefix(allKept, &allSeconds, rOff: rTailOff, rVar: rTailVar)
        let useKept = reproj?.kept ?? allKept

        // 4. Backward smooth over [tChk ... tRw] -> gammaLeg[0...(sNow - tChk)]
        let gammaLeg = smoothRange(useKept, from: tChk, count: sNow - tChk + 1)

        // 5. Preserve live stop-trigger state, rewind only particle cloud to checkpoint, replay [tChk ..< sNow]
        let liveTrig = (pf.inDoorCycle, pf.standSCnt, pf.hadDoorThisStand)
        pf.restore(snapChk, restoreRng: false)
        var vSmPrev = 0.0
        for s in 0..<n { vSmPrev += gammaLeg[0][s] * model.v[s] }
        var rStand = 0, rHadDoor = true
        for tau in tChk..<sNow {
            let gNext = gammaLeg[tau - tChk + 1]
            var pMov = 0.0
            for s in nSt..<n { pMov += gNext[s] }
            if pMov < 0.5 { rStand += 1 } else { rStand = 0; rHadDoor = false }
            if door.reduce(0.0, { $0 + gNext[$1] }) > 0.5 { rHadDoor = true }
            let doSilR = (rStand == Int(model.pf.SILENT_STOP_MIN_S)) && !rHadDoor && (tau + 1 < tDoorRw - 5)
            let ycR: Double? = (reproj != nil && tau < reproj!.across.count && seconds[tau].along.liveOK) ? reproj!.across[tau] : nil
            let u3R: SIMD3<Double>? = (reproj != nil && tau < reproj!.u3.count) ? reproj!.u3[tau] : nil
            let hdgR: Double? = (options.heading && u3R != nil)
                ? TravelHeading.compass(u3R!, liveQ: seconds[tau].heading.liveQ,
                                        attitude: seconds[tau].heading.attitude,
                                        magAccuracy: seconds[tau].heading.magAccuracy, model: model)
                : nil
            let gyR = pf.causalGyroYaw(prev2: tau >= 1 ? seconds[tau - 1].along : nil,
                                       prev: seconds[tau].along, cur: seconds[tau + 1].along)
            _ = pf.stepCloud(
                vPrev: vSmPrev, alStep: gNext, handledNext: seconds[tau + 1].along.phone == 2,
                gyroYawNext: gyR, ycObsNum: ycR, headingDeg: hdgR,
                doDoorSnap: tau + 1 == tDoorRw, doSilentSnap: doSilR,
                doYawFb: false, doResample: true, appendPath: tau + 1 == tDoorRw
            )
            var vNext = 0.0
            for s in 0..<n { vNext += gNext[s] * model.v[s] }
            vSmPrev = vNext
        }
        (pf.inDoorCycle, pf.standSCnt, pf.hadDoorThisStand) = liveTrig
    }

    private struct ReprojOut {
        var kept: [Kept]
        var u3: [SIMD3<Double>]
        var across: [Double]
    }

    /// Causal prefix re-projection over `[0...t1]` with rumble + tone-gate refresh and
    /// sway-gated hold anchor (model/infer.py, `_reproject_prefix`).
    private func reprojectPrefix(_ keptIn: [Kept], _ seconds: inout [Second],
                                 rOff: Double?, rVar: Double) -> ReprojOut? {
        let steps = keptIn.count - 1
        guard options.accel, steps >= model.reproject_min_t else { return nil }
        let signed = seconds[..<steps].map(\.heading.uFrame), isSigned = signed.contains { $0 != nil }
        let s = seconds.map(\.along)
        guard let u = AlongPrefix.fill(isSigned ? signed : seconds[..<steps].map(\.axis), s) else { return nil }
        var isStop = seconds.map(\.isStop)
        isStop[steps] = isStop[steps - 1]
        let vArr = keptIn.map(\.v), vSdArr = keptIn.map(\.vSd)
        let stillHold = AlongPrefix.stillHoldMask(along, s, isStop: isStop, pStopped: keptIn.map(\.pStopped), v: vArr, vSd: vSdArr)
        let read = AlongPrefix.smooth(along, s, isStop: isStop, stillHold: stillHold, u: u, v: vArr, vSd: vSdArr,
                                      pMoving: keptIn.map(\.running), flipBelow: isSigned ? -2 : 0)

        // Refresh emissions with current causal rumble offset when available (_build_causal_emissions)
        var bAll = [[Double]]()
        var arAll = [(y: Double, sd: Double)?](repeating: nil, count: steps)
        bAll.reserveCapacity(keptIn.count)
        if let rOff, let r = rumble {
            for t in 0..<keptIn.count {
                let k = keptIn[t]
                var lb = [Double](repeating: 0, count: n)
                for j in 0..<nSt { lb[j] = Double(k.lbBase[j]) }
                for rIdx in 0..<nR {
                    let off = nSt + rIdx * nV
                    for j in 0..<nV { lb[off + j] = Double(k.lbBase[nSt + j]) }
                }
                let wG = toneRumbleGate(k.rumbleDb, offset: rOff)
                if wG < 1.0 {
                    let dm = wG - 1.0
                    for rIdx in 0..<nR {
                        let off = nSt + rIdx * nV
                        for j in 0..<nV { lb[off + j] += dm * Double(k.toneRel[j]) }
                    }
                }
                if r.usesAR {
                    if t == 0, let ll = r.emit(k.rumbleDb, offset: rOff, offsetVar: rVar) {
                        for j in 0..<n { lb[j] += ll[j] }
                    }
                } else if let ll = r.emit(k.rumbleDb, offset: rOff, offsetVar: rVar) {
                    for j in 0..<n { lb[j] += ll[j] }
                }
                bAll.append(likelihoods(lb))
            }
            if r.usesAR {
                for st in 0..<steps {
                    arAll[st] = r.arObs(keptIn[st].rumbleDb, keptIn[st + 1].rumbleDb, offset: rOff, offsetVar: rVar)
                }
            }
        } else {
            for t in 0..<keptIn.count { bAll.append(keptIn[t].b.map(Double.init)) }
            for st in 0..<steps { arAll[st] = keptIn[st + 1].ar }
        }

        let (eps, sdOut) = (model.accel.outlier, model.accel.sd_outlier)
        var out: [Kept] = []
        out.reserveCapacity(keptIn.count)
        var alpha = [Double]()
        for t in 0..<keptIn.count {
            let k = keptIn[t]
            let b = bAll[t]
            var factor: [Double]?
            var arObs: (y: Double, sd: Double)?
            if t == 0 {
                alpha = normalised(zip(model.prior, b).map { $0 * $1 })
            } else {
                let i = t - 1, usable = s[i].liveOK && s[t].liveOK
                if usable {
                    let (a, sd) = (read.a[i], read.sd[i])
                    let nudge = eps * exp(-0.5 * (a / sdOut) * (a / sdOut)) / sdOut
                    factor = dvs.map { (1 - eps) * exp(-0.5 * ((a - $0) / sd) * ((a - $0) / sd)) / sd + nudge }
                }
                arObs = arAll[i]
                let (sp, mp) = arObs.map(arWeighed) ?? (sP, mP)
                alpha = normalised(weighed(alpha, b, heard: k.heard, factor: factor, sp: sp, mp: mp).a)
            }
            out.append(Kept(
                alpha: alpha.map { Float($0) }, b: b.map { Float($0) },
                lbBase: k.lbBase, toneRel: k.toneRel, rumbleDb: k.rumbleDb,
                heard: k.heard, heardOnline: k.heardOnline,
                factor: factor?.map { Float($0) }, ar: arObs,
                v: k.v, vSd: k.vSd, running: k.running, pStopped: k.pStopped
            ))
        }
        return ReprojOut(kept: out, u3: read.u, across: read.across)
    }

    /// Backward smoother over `kept`, returning smoothed state posteriors `gamma[0..<count]`
    /// for frames `base ..< (base + count)` (using all observations through `kept.count - 1`).
    private func smoothRange(_ kept: [Kept], from base: Int, count: Int) -> [[Double]] {
        let end = kept.count - 1
        var out = [[Double]](repeating: [], count: count)
        var beta = [Double](repeating: 1, count: n)
        var next = [Double](repeating: 0, count: n)
        var gamma = [Double](repeating: 0, count: n)
        let pr = model.p_reanchor, openSt = model.open_chime_state, closeSt = model.close_chime_state
        for t in stride(from: end, through: base, by: -1) {
            if t < end {
                let k = kept[t + 1]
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
                    if k.heard != 0 {
                        let ho = (k.heard & Self.reanchorOpen) != 0
                        let hc = (k.heard & Self.reanchorClose) != 0
                        let nT = Double((ho ? 1 : 0) + (hc ? 1 : 0))
                        let ys = (ho ? nx[openSt] : 0) + (hc ? nx[closeSt] : 0)
                        let into = pr * ys
                        let sc = 1 - nT * pr
                        for s in 0..<n { be[s] = sc * be[s] + into * (f.map { Double($0[reDv[s]]) } ?? 1) }
                    }
                } }
                let top = beta.max()!
                if top > 0 { for s in 0..<n { beta[s] /= top } }
            }
            if t - base < count {
                var total = 0.0
                let a = kept[t].alpha
                for s in 0..<n { gamma[s] = Double(a[s]) * beta[s]; total += gamma[s] }
                if total > 0 {
                    out[t - base] = gamma.map { $0 / total }
                } else {
                    out[t - base] = a.map(Double.init)
                }
            }
        }
        return out
    }

    private func smooth(_ kept: [Kept], from base: Int) -> (v: [Double], stand: [Bool], dist: [Double]) {
        guard base < kept.count else { return ([], [], []) }
        let m = kept.count - base
        let gammas = smoothRange(kept, from: base, count: m)
        var v = [Double](repeating: 0, count: m), stand = [Bool](repeating: false, count: m)
        for i in 0..<m {
            let g = gammas[i]
            var mean = 0.0, moving = 0.0
            for s in 0..<n {
                mean += g[s] * model.v[s]
                if s >= nSt { moving += g[s] }
            }
            v[i] = mean
            stand[i] = moving < 0.5
        }
        var dist = [Double](repeating: 0, count: m)
        for i in 1..<max(m, 1) { dist[i] = dist[i - 1] + (stand[i - 1] ? 0 : v[i - 1]) }
        return (v, stand, dist)
    }

    struct Trajectory: Sendable {
        let stepS: Double
        let speedMps: [Double]
        let positionM: [Double]?
    }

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

    static let maxTrajectorySamples = 10_000

    func smoothedTrajectory(step: Int = 2) -> Trajectory? {
        guard step > 0, !kept.isEmpty else { return nil }
        let (v, _, dist) = smooth(kept, from: 0)
        let step = max(step, (v.count + Self.maxTrajectorySamples - 1) / Self.maxTrajectorySamples)
        let pos = pf.positions(stopTimes: stopTimes, dist: dist)
        var speeds: [Double] = []
        var positions: [Double]? = pos != nil ? [] : nil
        for t in stride(from: 0, to: v.count, by: step) {
            speeds.append((v[t] * 100).rounded() / 100)
            if let pos { positions?.append((pos[t] * 10).rounded() / 10) }
        }
        return Trajectory(stepS: Double(step), speedMps: speeds, positionM: positions)
    }

    func sufficientStats() -> SufficientStats? {
        guard !kept.isEmpty else { return nil }
        let realDvIdx = dvs.indices.filter { dvs[$0] >= -along.maxBrakeDv && dvs[$0] <= along.maxDv }
        let nEmit = nSt + nV
        let steps = kept.map { k -> SufficientStats.Step in
            var flags: UInt8 = 0
            if (k.heard & Self.reanchorOpen) != 0 { flags |= 0x01 }
            if (k.heard & Self.reanchorClose) != 0 { flags |= 0x20 }
            if (k.heardOnline & Self.reanchorOpen) != 0 { flags |= 0x08 }
            if (k.heardOnline & Self.reanchorClose) != 0 { flags |= 0x40 }
            var fac: [Float]? = nil
            if let f = k.factor {
                flags |= 0x02
                if k.heard != 0 || k.heardOnline != 0 {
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

    /// One forward step of the HMM into `p` with log emissions `lb` (all but rumble & tone-gate).
    /// `pfCallback`: called after Layer 1 + cruise update, returning `(alPost, yawFactorV)`.
    @discardableResult
    private func advance(
        _ f: inout Filter, _ lbIn: [Double], _ p: Pending,
        pfCallback: ((_ alPre: [Double], _ vPrev: Double, _ known: Bool, _ across: Double?, _ uFrame: SIMD3<Double>?) -> ([Double], [Double]?))?
    ) -> Step {
        var lb = lbIn
        let bBase = likelihoods(lb)
        var step = Step(b: bBase)
        defer { f.from = p }
        let x = Double(p.frame.rumbleDb)
        guard let from = f.from else {
            f.alpha = normalised(zip(f.alpha, bBase).map { $0 * $1 })
            f.seenDoor = door.reduce(0) { $0 + f.alpha[$1] } > 0.8
            if f.seenDoor { f.rumble?.update(x, post: f.alpha, v: model.v, handled: p.phoneState == 2) }
            return step
        }

        // Rumble & tone-rumble gate
        var sp = sP, mp = mP
        if let r = f.rumble, f.seenDoor, let delta = r.delta {
            let wTone = toneRumbleGate(x, offset: delta)
            var lbChanged = false
            if wTone < 1.0 {
                let dm = wTone - 1.0
                for rIdx in 0..<nR {
                    let off = nSt + rIdx * nV
                    for j in 0..<nV { lb[off + j] += dm * p.toneRel[j] }
                }
                lbChanged = true
            }
            if r.usesAR {
                if let obs = r.arObs(Double(from.frame.rumbleDb), x) {
                    step.ar = obs
                    (sp, mp) = arWeighed(obs)
                }
            } else if let ll = r.emit(x) {
                for j in 0..<n { lb[j] += ll[j] }
                lbChanged = true
            }
            if lbChanged { step.b = likelihoods(lb) }
        }
        let b = step.b
        let pr = model.p_reanchor, openSt = model.open_chime_state, closeSt = model.close_chime_state

        // Along-track acceleration
        var factor: [Double]?
        let turning = max(from.along.turning, p.along.turning)
        var vPrev = 0.0, moving = 0.0
        for s in nSt..<n { vPrev += f.alpha[s] * model.v[s]; moving += f.alpha[s] }
        if options.accel, from.along.liveOK {
            if f.tracker == nil {
                f.tracker = AlongLive(constants: along, outlier: model.accel.outlier, sdOutlier: model.accel.sd_outlier,
                                      dv: dvs, first: from.along.acc)
            }
            let read = f.tracker!.step(from.frame.second, from.along, p.along, seenDoor: f.seenDoor,
                                       v: vPrev, pMoving: moving, allDv: p.heard != 0)
            factor = read.factor
            step.factor = read.factor.map { Float($0) }
            (step.known, step.isStop) = (f.tracker!.locked, f.tracker!.isStop)
            (step.uFrame, step.axis) = (f.tracker!.uFrame, f.tracker!.axisFrame)
            step.across = read.across
            if step.known {
                step.reading = f.tracker!.reading
                if vPrev > along.crossMinV { step.yawCross = read.across.map { $0 / vPrev } }
            }
        }

        var plain: [Double]?
        if step.known, !step.isStop, turning < along.calmTurning {
            var fast = 0.0
            for s in nSt..<n where model.v[s] >= along.fastV { fast += f.alpha[s] }
            if fast >= 0.9 { plain = normalised(weighed(f.alpha, b, heard: p.heard, sp: sp, mp: mp).a) }
        }

        let (a, jumped) = weighed(f.alpha, b, heard: p.heard, factor: factor, sp: sp, mp: mp)
        let before = f.alpha
        let cN = a.reduce(0, +)
        let ho = (p.heard & Self.reanchorOpen) != 0
        let hc = (p.heard & Self.reanchorClose) != 0
        let nT = Double((ho ? 1 : 0) + (hc ? 1 : 0))
        let scale = 1 - nT * pr
        let f0 = factor?[dv0] ?? 1
        let jmass = p.heard != 0 ? pr * jumped : 0
        f.jumpedOpen = (f.jumpedOpen * sp[openStays] * f0 * scale + (ho ? jmass : 0)) * b[openSt] / cN
        f.jumpedClose = (f.jumpedClose * sp[closeStays] * f0 * scale + (hc ? jmass : 0)) * b[closeSt] / cN
        f.alpha = normalised(a)
        if !f.jumpedOpen.isFinite { f.jumpedOpen = 0 }
        if !f.jumpedClose.isFinite { f.jumpedClose = 0 }
        if f.jumpedOpen + f.jumpedClose > 0.5 {
            if let k = f.tracker, k.chimeStops <= 1 { f.tracker!.resetForBoarding() }
            if !f.leftDoor { f.rumble?.forget() }
            (f.jumpedOpen, f.jumpedClose) = (0, 0)
        }
        if let plain { f.tracker!.cruise(alpha: before, plain: plain, b: b, turning: turning, speeds: model.v, standing: nSt) }

        // Coupled 1 Hz PF step + locked-cluster yaw->speed feedback
        if let pfCallback {
            let (alPost, facV) = pfCallback(f.alpha, vPrev, step.known, step.across, step.uFrame)
            f.alpha = alPost
            if let facV {
                var bMod = [Double](repeating: 0, count: n)
                var bMax = 0.0
                for j in 0..<n {
                    let v = step.b[j] * facV[stateToVGrid[j]]
                    bMod[j] = v
                    if v > bMax { bMax = v }
                }
                if bMax > 0 {
                    let inv = 1.0 / bMax
                    for j in 0..<n { bMod[j] *= inv }
                    step.b = bMod
                }
            }
        }

        let pDoor = door.reduce(0) { $0 + f.alpha[$1] }
        if !f.seenDoor {
            f.seenDoor = pDoor > 0.8
        } else if !f.leftDoor, pDoor < 0.2 {
            f.leftDoor = true
        }
        if f.seenDoor { f.rumble?.update(x, post: f.alpha, v: model.v, handled: p.phoneState == 2) }
        return step
    }

    private func arWeighed(_ obs: (y: Double, sd: Double)) -> (s: [Double], m: [Double]) {
        let af = dmus.map { rumble!.factor(obs, dmu: $0) }
        return ((0..<sP.count).map { sP[$0] * af[sDmu[$0]] }, (0..<mP.count).map { mP[$0] * af[mDmu[$0]] })
    }

    private func weighed(_ alpha: [Double], _ b: [Double], heard: UInt8, factor: [Double]? = nil,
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
        if heard != 0 {
            let ho = (heard & Self.reanchorOpen) != 0
            let hc = (heard & Self.reanchorClose) != 0
            let nT = Double((ho ? 1 : 0) + (hc ? 1 : 0))
            let pr = model.p_reanchor
            var into = 0.0
            for s in 0..<n {
                let x = alpha[s] * (factor?[reDv[s]] ?? 1)
                into += x
                if jump[s] { jumped += x }
            }
            let sc = 1 - nT * pr
            for j in 0..<n { a[j] *= sc }
            if ho { a[model.open_chime_state] += pr * into }
            if hc { a[model.close_chime_state] += pr * into }
        }
        for j in 0..<n { a[j] *= b[j] }
        return (a, jumped)
    }

    private func likelihoods(_ lb: [Double]) -> [Double] {
        let top = lb.max()!
        return lb.map { exp($0 - top) }
    }

    private func normalised(_ x: [Double]) -> [Double] {
        let total = x.reduce(0, +)
        return total > 0 ? x.map { $0 / total } : model.prior
    }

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

    private func trip(_ b: Belief, patternP: [Double]) -> (Belief.Trip, [(station: String, time: Double)]) {
        guard let timetable, !timetable.trips.isEmpty else { return (.missing, []) }
        guard let place = b.place, place.confidence > 0.9 else { return (.notYetKnown, []) }
        if timetable.onlyUnknown(patternP: patternP) { return (.unknownPattern, []) }
        let stations = model.track.stations
        let stops = b.stopLog.compactMap { s -> (station: Int, closed: Double)? in
            guard let name = s.station, let i = stations.firstIndex(of: name), let closed = s.closed else { return nil }
            return (i, timetable.started + Double(closed))
        }
        guard let trip = timetable.trip(patternP: patternP, stops: stops) else { return (.noneFits, []) }
        return (.trip(trip.name), zip(trip.stops, trip.departures).map { (stations[$0], $1) })
    }

    private func stopLog(pathNames: [String?], second: Int) -> [Belief.Stop] {
        let instances = stopTimeline.finished + [stopTimeline.current].compactMap { $0 }.filter(\.isVisible)
        return stopTimes.indices.map { k in
            let lo = stopStood[k] - 5, hi = k + 1 < stopTimes.count ? stopStood[k + 1] - 5 : Int.max
            let opened = openEdges.first { $0 >= lo && $0 < hi }
            let closed = closeEdges.first { $0 >= (opened ?? lo) && $0 < hi }
            let station = k < pathNames.count ? pathNames[k] : nil
            // the instance at a station that it has most in common with
            func shared(_ i: StopInstance) -> Double {
                min(i.end ?? .infinity, Double(min(hi, second + 1))) - max(i.start, Double(lo))
            }
            let instance = instances.filter { ($0.isStation || station != nil) && shared($0.instance) > 0 }
                .max { shared($0.instance) < shared($1.instance) }?.instance
            return Belief.Stop(at: stopTimes[k], stood: stopStood[k], opened: opened, closed: closed,
                               station: station, left: stopLeft[k], instance: instance)
        }
    }

    @discardableResult
    private func addComb(_ c: Model.Comb, _ spec: [Float], _ lb: inout [Double], weight: Double) -> [Double] {
        var ll = [Double](repeating: 0, count: nV)
        var buffer = spec
        func pooled(_ extra: Int) -> [Float] {
            guard extra > 0 else { return spec }
            Filters.maximum(spec, size: 2 * extra + 1, into: &buffer)
            return buffer
        }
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
            let wv = weight * ll[v]
            for r in 0..<nR { lb[nSt + r * nV + v] += wv }
        }
        return ll
    }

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

/// Takes the steady lines out of a line spectrum (features/comb.py, subtract_background).
struct SteadyLines {
    private var past: [[Float]] = []
    private var count = 0

    mutating func removeSteady(_ spec: [Float], _ s: Model.Steady) -> [Float] {
        let e = spec.map { max(powf(10, $0 / 10) - 1, 0) }
        let t = count
        let hi = max(t - s.gap + 1, 0), lo = max(hi - s.window, 0)
        var out = spec
        if hi > 0 {
            let rows = past[(past.count - (t - lo))..<(past.count - (t - hi))]
            let m = rows.count
            var col = [Float](repeating: 0, count: m)
            for k in 0..<e.count {
                for (i, r) in rows.enumerated() { col[i] = r[k] }
                col.sort()
                let pos = s.percentile / 100 * Double(m - 1)
                let i = Int(pos), frac = Float(pos - Double(i))
                let bg = Double(i + 1 < m ? col[i] + (col[i + 1] - col[i]) * frac : col[i])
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
