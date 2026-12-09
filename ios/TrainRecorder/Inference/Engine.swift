import Foundation
import simd

/// The online version of phone-sensor-fusion's model: per second, phone state ->
/// along-track acceleration and yaw (while the phone rests) -> emissions -> one forward
/// step of the HMM over (mode, regime, speed) -> stops -> at each stop, the station layer.
/// Only the past is used. Not thread-safe: use from one queue.
///
/// Two beliefs are kept, because one measurement (the accelerometer's line spectrum, for
/// the wheel-rotation lines) arrives about 3 s after the second it describes:
///  - the *settled* belief, 3 s behind, which has every measurement of its second;
///  - the *current* belief: the settled one stepped forward through the seconds since,
///    using everything already in for them (all but those lines). It is exactly the belief
///    about now given all that has arrived, and is what gets shown. It is recomputed each
///    second (three extra forward steps), so nothing in it is ever double-counted.
/// Stops and the station layer advance with the settled belief.
///
/// Stops and the station layer are model/stations.py's, run causally (`localise(causal=True)`):
///  - the first stop is when a door chime, opening or closing, has been heard for 1 s;
///    after it, each time the filter has had the train standing for 10 s after moving for
///    20 s;
///  - at each stop the filter's beliefs since the first stop are smoothed given
///    everything up to then (a backward pass), and the station layer is run again over
///    all the stops so far on those speeds. Any stop may be false (not at a station).
///
/// Where the Python pipeline works on a whole recording at once, this has to make do:
///  - the along-track axis, its sign and offset are re-estimated every second from the
///    resting stretch so far, and only trusted once they can be told; yaw's bias is the
///    median of the stretch so far;
///  - the heading at a stop is taken from the 15 s up to it (the pipeline also looks 15 s
///    past it).
/// With `Options.exact` (no acceleration, no yaw, so no heading either) none of that is in
/// play, and the beliefs should match the pipeline's run without them (app/compare.py).
final class InferenceEngine {
    typealias Accel = (a: Double, sign: Double, offset: Double)

    struct Options: Sendable {
        var accel = true  // the along-track acceleration, and with its sign the travel heading
        var yaw = true
        static let exact = Options(accel: false, yaw: false)
    }

    /// The hidden-state belief and what rides along with it.
    private struct Filter {
        var alpha: [Double]
        var started = false
        var prevAccel: Accel?  // the acceleration measured in the second this belief is about
        var prevResting = false
    }

    /// A second whose prompt measurements are in but whose accelerometer spectrum isn't.
    private struct Pending {
        let frame: Frame
        var lb: [Double]  // log emissions from everything prompt
        let phone: [Double]
        let phoneState: Int
        let resting: Bool
        let stretch: Int?  // which resting stretch this second belongs to, if any
        let accel: Accel?
        let yaw: Double?
        let heading: Double?  // compass heading of travel
        let toneRel: [Double]  // the motor tone's relative log-likelihood per speed
        let toneSteady: [Float]  // the audio line spectrum with its steady lines out
        let heard: Bool  // a door-open chime is heard: the step into this second may re-anchor
    }

    /// A settled second from the first stop on: what smoothing up to a later stop needs.
    private struct Kept {
        let alpha: [Float]  // the filter's belief
        let b: [Float]  // the emission likelihoods, scaled to a maximum of 1
        let heard: Bool  // for the step into this second
        let accel: Accel?  // the acceleration that weighed the step into this second
    }

    let model: Model
    let options: Options
    let features: FeatureExtractor
    private let n: Int, nSt: Int, nV: Int, nR: Int
    // the transition matrix's nonzeros, and the speed change of each (as an index into dvs)
    private let tFrom: [Int], tTo: [Int], tP: [Double], tQuiet: [Double], tDv: [Int]
    private let dvs: [Double]
    private var settled: Filter
    private var pending: [Pending] = []
    private var phone = [1.0 / 3, 1.0 / 3, 1.0 / 3]
    private var settledSpeed = 0.0
    private var lastPrepared: Pending?
    private var toneRecent: [Double] = []  // evidence over the last few seconds, for the status display
    private var wheelRecent: [Double?] = []
    private static let evidenceSpan = 5
    /// For checking the port: the latest prompt frame (and its audio line spectrum with the
    /// steady lines out), the latest accelerometer spectrum before and after (and which
    /// second it belongs to), and how the acceleration is being read.
    private(set) var lastFrame: Frame?
    private(set) var lastToneSteady: [Float]?
    private(set) var lastAccelSpec: (second: Int, spec: [Float], steady: [Float])?
    private(set) var lastAccel: Accel?
    private(set) var lastSettled: (second: Int, v: Double, moving: Double)?  // what the pipeline calls v_filt
    /// Also for checking the port: given every second's line spectra as they are made, the
    /// audio's with its prompt frame (`tone`), the accelerometer's when it arrives.
    var spectra: ((_ tone: [Float]?, _ accel: [Float]?) -> Void)?

    // the line spectra of the recent past, as excess power over the floor (for taking out steady lines)
    private var toneHistory = SteadyLines()
    private var accelHistory = SteadyLines()

    // the current stretch of resting phone
    private var restRun = 0
    private var stretchID = 0
    private var sAcc: [SIMD3<Double>] = []
    private var sGyro: [SIMD3<Double>] = []
    // from settled beliefs, so these trail sAcc by the seconds still pending
    private var sDv: [Double] = []  // speed change into each second of the stretch
    private var sDoors: [Bool] = []  // whether the doors were (all but certainly) open or chiming that second
    private static let edge = 2, minStretch = 30
    private static let minAccelSd = 0.1, minCorrelation = 0.25
    private static let minEventAccel = 0.15  // m/s^2: mean braking / pulling-away acceleration that settles the sign

    // stops (settled): model/stations.py's stops()
    private var chimeRun = [0.0, 0.0]  // door-open / door-close chime heard so far in a row
    private var movingRun = 0, standingRun = 0, standStart = 0
    private var leg = false  // has moved long enough since the last stop for a stand to count
    private var stopTimes: [Int] = []
    private var stopStood: [Int] = []
    private var legs: [Double] = []
    private var openEdges: [Int] = [], closeEdges: [Int] = []  // leading edges of the door chimes (settled)
    private var openArmed = true, closeArmed = true
    private var kept: [Kept] = []  // from the first stop on
    private var meas: [StationLayer.Measured] = []  // every settled second
    private var since = 0.0  // m since the latest stop, by the settled belief
    private let stationLayer: StationLayer

    init(model: Model, options: Options = Options()) {
        self.model = model
        self.options = options
        features = FeatureExtractor(model: model)
        (n, nSt, nV, nR) = (model.n, model.n_stopped, model.n_v, model.n_r)
        var dvIndex: [Double: Int] = [:]
        var dvs: [Double] = []
        var (from, to, p, quiet, dv) = ([Int](), [Int](), [Double](), [Double](), [Int]())
        for t in model.transitions {
            let (i, j) = (Int(t[0]), Int(t[1]))
            let d = model.v[j] - model.v[i]
            if dvIndex[d] == nil { dvIndex[d] = dvs.count; dvs.append(d) }
            from.append(i); to.append(j); p.append(t[2]); quiet.append(t[3]); dv.append(dvIndex[d]!)
        }
        (tFrom, tTo, tP, tQuiet, tDv, self.dvs) = (from, to, p, quiet, dv, dvs)
        settled = Filter(alpha: model.prior)
        stationLayer = StationLayer(model: model)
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
            settle(pending.removeFirst(), spec)
        }
        // the current belief: the settled one carried through what is still pending
        var now = settled
        var ahead = 0.0  // m beyond the settled belief
        for p in pending {
            advance(&now, p.lb, p)
            ahead += travelled(now.alpha)
        }
        var b = summarise(now, second: frame.second)
        b.phoneP = phone
        b.accelInUse = pending.last?.accel != nil
        b.accelReading = pending.last?.accel.map { $0.sign * ($0.a - $0.offset) }
        b.stops = stopTimes.count
        b.legs = legs
        b.distanceSinceStop = since + ahead
        b.stations = stationLayer.top(4)
        b.pReal = stationLayer.pReal
        b.place = stationLayer.place(metresSinceStop: since + ahead)
        b.stopLog = stopLog()
        if let p = pending.last ?? lastPrepared {
            toneRecent.append(evidence(p.toneRel, at: b.speedMean))
            if toneRecent.count > Self.evidenceSpan { toneRecent.removeFirst() }
        }
        b.toneEvidence = toneRecent.isEmpty ? nil : toneRecent.reduce(0, +) / Double(toneRecent.count)
        let wheel = wheelRecent.compactMap { $0 }
        b.wheelEvidence = wheelRecent.last.flatMap { $0 } == nil || wheel.isEmpty ? nil : wheel.reduce(0, +) / Double(wheel.count)
        return b
    }

    /// Everything about a second that doesn't wait for the accelerometer spectrum.
    private func prepare(_ f: Frame) -> Pending {
        // phone state (forward filter on the gyro level)
        let ph = model.phone
        let q = ph.switch
        var pred = [0.0, 0.0, 0.0]
        for a in 0..<3 { for b in 0..<3 { pred[b] += phone[a] * (a == b ? 1 - 1.5 * q : q / 2) } }
        var best = -Double.infinity
        var ll = [0.0, 0.0, 0.0]
        for s in 0..<3 {
            let z = (Double(f.gyroRms) - ph.mean[s]) / ph.sd[s]
            ll[s] = -0.5 * z * z - log(ph.sd[s])
            best = max(best, ll[s])
        }
        var sum = 0.0
        for s in 0..<3 { phone[s] = pred[s] * exp(ll[s] - best); sum += phone[s] }
        for s in 0..<3 { phone[s] /= sum }
        let state = phone.indices.max { phone[$0] < phone[$1] }!
        let resting = phone[0] > 0.5

        // motion while resting
        var accel: Accel?
        var yaw: Double?, heading: Double?
        var stretch: Int?
        if resting {
            restRun += 1
            if restRun > Self.edge {
                sAcc.append(f.accMean); sGyro.append(f.gyroMean)
                stretch = stretchID
            }
            if sAcc.count >= Self.minStretch { (accel, yaw, heading) = motion(f) }
        } else if restRun > 0 {
            restRun = 0
            stretchID += 1
            sAcc.removeAll(keepingCapacity: true); sGyro.removeAll(keepingCapacity: true)
            sDv.removeAll(keepingCapacity: true); sDoors.removeAll(keepingCapacity: true)
        }
        if !options.accel { accel = nil }
        if !options.yaw { yaw = nil }
        lastAccel = accel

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
        if let r = model.level["rumble"] ?? nil { addLevel(r, Double(f.rumbleDb), &lb) }
        if state == 0 {  // vibration levels: a resting phone only
            for (b, name) in ["vib_low", "vib_high"].enumerated() {
                if let v = model.level["\(name)_resting"] ?? nil { addLevel(v, Double(f.vibDb[b]), &lb) }
            }
        }
        let travel = heading.flatMap { h in accel.map { (h + ($0.sign > 0 ? 180 : 0)).truncatingRemainder(dividingBy: 360) } }
        return Pending(frame: f, lb: lb, phone: phone, phoneState: state, resting: resting, stretch: stretch,
                       accel: accel, yaw: yaw, heading: travel, toneRel: toneRel, toneSteady: toneSteady,
                       heard: Double(f.openChime) >= model.chime_edges[0])
    }

    /// A second's accelerometer spectrum has arrived: finish its emissions and make it
    /// part of the settled belief; find stops and run the station layer at each.
    private func settle(_ p: Pending, _ accelSpec: [Float]) {
        let t = p.frame.second
        spectra?(nil, accelSpec)
        let steady = accelHistory.removeSteady(accelSpec, model.steady["accel"]!)
        lastAccelSpec = (t, accelSpec, steady)
        var lb = p.lb
        var wheelRel: [Double]?
        if p.phoneState < 2, let w = model.wheel[p.phoneState == 0 ? "resting" : "held"] ?? nil { wheelRel = addComb(w, steady, &lb) }
        let usedAccel = advance(&settled, lb, p)
        let b = summarise(settled, second: t)
        lastSettled = (t, b.speedMean, b.modeP[0])
        wheelRecent.append(wheelRel.map { evidence($0, at: b.speedMean) })
        if wheelRecent.count > Self.evidenceSpan { wheelRecent.removeFirst() }
        if p.stretch == stretchID {  // (a second of a stretch that has since ended teaches nothing)
            sDv.append(b.speedMean - settledSpeed)
            sDoors.append(b.modeP[2] + b.modeP[3] + b.modeP[4] > 0.9)
        }
        settledSpeed = b.speedMean
        meas.append(.init(yaw: p.yaw, heading: p.heading, baro: p.frame.baroAlt))

        // stops (model/stations.py: start, stops_from)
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
            for (k, x) in [p.frame.openChime, p.frame.closeChime].enumerated() {
                chimeRun[k] = Double(x) >= s["START_CHIME_MIN"]! ? chimeRun[k] + Double(x) : 0
                if chimeRun[k] >= s["START_CHIME_S"]! { stop = true }
            }
            if stop { (movingRun, standingRun) = (0, 0) }  // (the rule counts from the second after)
        } else {
            leg = leg || movingRun >= Int(model.stations["STAND_AFTER_MOVING_S"]!)
            if leg, standingRun >= Int(model.stations["STAND_MIN_S"]!) {
                stop = true
                leg = false
            }
        }
        if stop || !kept.isEmpty {
            var top = -Double.infinity
            for x in lb { top = max(top, x) }
            kept.append(Kept(alpha: settled.alpha.map { Float($0) }, b: lb.map { Float(exp($0 - top)) }, heard: p.heard, accel: usedAccel))
        }
        if stop {
            stopStood.append(stand ? standStart : t)  // (the start of this stand: the counters are reset, not standStart)
            stopTimes.append(t)
            localise()
            since = 0
        } else if !stopTimes.isEmpty {
            since += travelled(settled.alpha)
        }

        // the leading edges of the door chimes, for the log of stops
        let pOpen = settled.alpha[model.open_chime_state], pClose = settled.alpha[model.close_chime_state]
        if openArmed, pOpen > 0.5 { openArmed = false; openEdges.append(t) } else if pOpen < 0.1 { openArmed = true }
        if closeArmed, pClose > 0.5 { closeArmed = false; closeEdges.append(t) } else if pClose < 0.1 { closeArmed = true }
    }

    /// The station layer at the stop just found: smooth the filter's beliefs since the first
    /// stop given everything up to now, and run the layer over every stop so far on the
    /// speeds that gives (model/stations.py, localise(causal=True)).
    private func localise() {
        let base = stopTimes[0]
        let m = kept.count  // seconds base ... base + m - 1, the last one this stop
        var v = [Double](repeating: 0, count: m), stand = [Bool](repeating: false, count: m)
        var beta = [Double](repeating: 1, count: n)
        var next = [Double](repeating: 0, count: n)
        var gamma = [Double](repeating: 0, count: n)
        for i in stride(from: m - 1, through: 0, by: -1) {
            if i < m - 1 {
                // beta_i = A_(i -> i+1) (b_(i+1) * beta_(i+1)), rescaled
                let k = kept[i + 1]
                for s in 0..<n { next[s] = Double(k.b[s]) * beta[s] }
                for s in 0..<n { beta[s] = 0 }
                let f = k.accel.map(accelFactors)
                let probs = k.heard ? tP : tQuiet
                tFrom.withUnsafeBufferPointer { from in tTo.withUnsafeBufferPointer { to in probs.withUnsafeBufferPointer { pr in
                    next.withUnsafeBufferPointer { nx in beta.withUnsafeMutableBufferPointer { be in
                        if let f {
                            tDv.withUnsafeBufferPointer { dv in
                                for e in 0..<from.count { be[from[e]] += pr[e] * f[dv[e]] * nx[to[e]] }
                            }
                        } else {
                            for e in 0..<from.count { be[from[e]] += pr[e] * nx[to[e]] }
                        }
                    } }
                } } }
                let top = beta.max()!
                if top > 0 { for s in 0..<n { beta[s] /= top } }
            }
            var total = 0.0
            let a = kept[i].alpha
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
        // odometry since the first stop: no distance while standing
        var dist = [Double](repeating: 0, count: m)
        for i in 1..<max(m, 1) { dist[i] = dist[i - 1] + (stand[i - 1] ? 0 : v[i - 1]) }
        stationLayer.run(stops: stopTimes.map { $0 - base }, dist: dist, v: v, meas: Array(meas[base...]))
        if let leg = stationLayer.lastLeg { legs.append(leg) }
    }

    /// One forward step of the HMM into a second with log emissions `lb`, the transition
    /// weighed by the acceleration measured in the second before. Returns that acceleration.
    @discardableResult
    private func advance(_ f: inout Filter, _ lb: [Double], _ p: Pending) -> Accel? {
        var new = [Double](repeating: 0, count: n)
        var used: Accel?
        if !f.started {
            new = f.alpha
            f.started = true
        } else {
            used = (p.resting && f.prevResting) ? f.prevAccel : nil
            let factor = used.map(accelFactors)
            let probs = p.heard ? tP : tQuiet
            tFrom.withUnsafeBufferPointer { from in tTo.withUnsafeBufferPointer { to in probs.withUnsafeBufferPointer { pr in
                f.alpha.withUnsafeBufferPointer { al in new.withUnsafeMutableBufferPointer { nw in
                    if let factor {
                        tDv.withUnsafeBufferPointer { dv in
                            for e in 0..<from.count { nw[to[e]] += al[from[e]] * pr[e] * factor[dv[e]] }
                        }
                    } else {
                        for e in 0..<from.count { nw[to[e]] += al[from[e]] * pr[e] }
                    }
                } }
            } } }
        }
        let top = lb.max()!
        var total = 0.0
        for k in 0..<n {
            new[k] *= exp(lb[k] - top)
            total += new[k]
        }
        if total > 0 { for k in 0..<n { new[k] /= total } } else { new = model.prior }
        f.alpha = new
        f.prevAccel = p.accel
        f.prevResting = p.resting
        return used
    }

    /// p(measured along-track acceleration | the step's speed change) for every speed change
    /// in `dvs` (model/emissions.py, accel_factor).
    private func accelFactors(_ m: Accel) -> [Double] {
        let acc = model.accel
        let o = (m.a - m.offset) / acc.sd_outlier
        let out = acc.outlier * exp(-0.5 * o * o) / acc.sd_outlier
        return dvs.map { dv in
            let r = ((m.a - m.offset) - m.sign * dv) / acc.sd
            return (1 - acc.outlier) * exp(-0.5 * r * r) / acc.sd + out
        }
    }

    /// The distance a second at this belief adds to a leg: its mean speed, or none if the
    /// train is more likely standing.
    private func travelled(_ alpha: [Double]) -> Double {
        var moving = 0.0, mean = 0.0
        for k in nSt..<n { moving += alpha[k]; mean += alpha[k] * model.v[k] }
        return moving < 0.5 ? 0 : mean
    }

    private func summarise(_ f: Filter, second: Int) -> Belief {
        var b = Belief(second: second)
        var m2 = 0.0
        b.modeP = [Double](repeating: 0, count: 6)
        b.regimeP = [Double](repeating: 0, count: nR)
        b.speedHist = [Float](repeating: 0, count: Int((model.v.max()!).rounded(.up)) + 1)
        for k in 0..<n {
            b.speedMean += f.alpha[k] * model.v[k]
            m2 += f.alpha[k] * model.v[k] * model.v[k]
            b.modeP[model.mode[k]] += f.alpha[k]
            if k >= nSt {
                b.speedHist[Int(model.v[k])] += Float(f.alpha[k])
                b.regimeP[(k - nSt) / nV] += f.alpha[k]
            }
        }
        b.speedSd = (max(m2 - b.speedMean * b.speedMean, 0)).squareRoot()
        b.pStanding = 1 - b.modeP[0]
        if b.modeP[0] > 0 { b.regimeP = b.regimeP.map { $0 / b.modeP[0] } }
        return b
    }

    /// The stops so far, with the door chimes heard around each and its station.
    private func stopLog() -> [Belief.Stop] {
        let names = stationLayer.pathNames()
        return stopTimes.indices.map { k in
            let lo = stopStood[k] - 5, hi = k + 1 < stopTimes.count ? stopStood[k + 1] - 5 : Int.max
            let opened = openEdges.first { $0 >= lo && $0 < hi }
            let closed = closeEdges.first { $0 >= (opened ?? lo) && $0 < hi }
            return Belief.Stop(at: stopTimes[k], stood: stopStood[k], opened: opened, closed: closed,
                               station: k < names.count ? names[k] : nil)
        }
    }

    /// Along-track acceleration (with the sign and offset to read it by, once they can be
    /// told), yaw rate about the vertical, and the compass heading of the + axis, from the
    /// resting stretch so far.
    private func motion(_ f: Frame) -> (Accel?, Double?, Double?) {
        let count = Double(sAcc.count)
        let g = sAcc.reduce(SIMD3<Double>(), +) / count
        let up = -simd_normalize(g)
        var cov = simd_double3x3()
        var horiz: [SIMD3<Double>] = []
        horiz.reserveCapacity(sAcc.count)
        for a in sAcc {
            let d = a - g
            let h = d - simd_dot(d, up) * up
            horiz.append(h)
            cov += simd_double3x3(columns: (h * h.x, h * h.y, h * h.z))
        }
        // principal axis: power iteration, then a fixed sign so it doesn't flip from second to second
        var axis = SIMD3<Double>(1, 1, 1)
        for _ in 0..<60 {
            let nxt = cov * axis
            let len = simd_length(nxt)
            if len < 1e-18 { break }
            axis = nxt / len
        }
        axis -= simd_dot(axis, up) * up
        if simd_length(axis) < 1e-9 { return (nil, nil, nil) }
        axis = simd_normalize(axis)
        let big = [abs(axis.x), abs(axis.y), abs(axis.z)].enumerated().max { $0.element < $1.element }!.offset
        if axis[big] < 0 { axis = -axis }

        let gAcc = 9.80665

        // yaw about the vertical, less its median over the stretch (the gyro's bias)
        var yaws = sGyro.map { simd_dot($0, up) }
        let yawNow = yaws[yaws.count - 1]
        yaws.sort()
        let yaw = yawNow - yaws[yaws.count / 2]

        var heading: Double?
        if let q = f.attitude {
            let w = simd_act(q, axis)  // world: x magnetic north, y west
            heading = (atan2(-w.y, w.x) * 180 / .pi + model.track.declination + 360).truncatingRemainder(dividingBy: 360)
        }

        // Which way to read it (sign), and its zero (offset). Two ways, the first much the
        // better when it is available:
        //  (a) from a station stop inside this stretch. Door chimes are certain, so: the
        //      level while the doors are open is zero; the train braked into the stop
        //      (negative) and pulls away from it (positive).
        //  (b) otherwise, from how the acceleration goes with the filter's own speed changes.
        var aLong: Accel?
        let known = min(sDoors.count, horiz.count)
        let a = horiz.map { simd_dot($0, axis) * gAcc }
        let aNow = a[a.count - 1]
        var zeroSum = 0.0, zeroN = 0.0
        for k in 0..<known where sDoors[k] { zeroSum += a[k]; zeroN += 1 }
        if zeroN >= 3 {
            let zero = zeroSum / zeroN
            var score = 0.0
            func mean(_ lo: Int, _ hi: Int) -> Double? {
                let (l, h) = (max(lo, 0), min(hi, a.count))
                return h - l >= 8 ? a[l..<h].reduce(0, +) / Double(h - l) - zero : nil
            }
            var k = 0
            while k < known {
                guard sDoors[k] else { k += 1; continue }
                var end = k
                while end < known, sDoors[end] { end += 1 }
                if let braking = mean(k - 25, k - 3) { score -= braking }
                if let pulling = mean(end + 8, end + 30) { score += pulling }
                k = end
            }
            if abs(score) >= Self.minEventAccel { aLong = (aNow, score > 0 ? 1 : -1, zero) }
        }
        let m = min(sDv.count, horiz.count) - 1
        if aLong == nil, m >= Self.minStretch - 1 {
            var sa = 0.0, sd = 0.0, saa = 0.0, sdd = 0.0, sad = 0.0
            for k in 1...m {
                // sDv[k] is the change INTO second k; the acceleration behind it was measured in second k - 1
                let x = a[k - 1], d = sDv[k]
                sa += x; sd += d; saa += x * x; sdd += d * d; sad += x * d
            }
            let cnt = Double(m)
            let varA = saa / cnt - (sa / cnt) * (sa / cnt)
            let varD = sdd / cnt - (sd / cnt) * (sd / cnt)
            let cov = sad / cnt - sa / cnt * sd / cnt
            // The filter's speed changes are the noisy side of this pair (they are what the
            // acceleration is meant to improve), so judge by correlation, not by the slope,
            // which noise in the regressor shrinks; and take the acceleration at face value
            // (slope 1) for the offset. Needs the train to have accelerated in this stretch.
            if varA > Self.minAccelSd * Self.minAccelSd, varD > 0, abs(cov) / (varA * varD).squareRoot() >= Self.minCorrelation {
                let sign: Double = cov > 0 ? 1 : -1
                aLong = (aNow, sign, sa / cnt - sign * sd / cnt)
            }
        }
        return (aLong, yaw, heading)
    }

    /// Adds log p(line spectrum | speed) - log p(no lines) to the moving states (every
    /// regime alike), scaled so that it says which speed, never whether moving. Returns it
    /// per speed.
    @discardableResult
    private func addComb(_ c: Model.Comb, _ spec: [Float], _ lb: inout [Double]) -> [Double] {
        var ll = [Double](repeating: 0, count: nV)
        var pooled = spec
        for p in c.partials {
            var s = spec
            if p.extra > 0 { Filters.maximum(spec, size: 2 * p.extra + 1, into: &pooled); s = pooled }
            for v in 0..<nV where p.bin[v] >= 0 {
                let z = Double(s[p.bin[v]])
                var zb = 0
                while zb < c.z_edges.count, z >= c.z_edges[zb] { zb += 1 }
                ll[v] += p.table[p.band[v]][zb]
            }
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

/// Which station: model/stations.py's second layer, an HMM over (station, direction) at
/// each stop the first layer finds, weighing every possible leg a -> b by its length and
/// (where the phone gives them) the yaw, heading and pressure altitude measured along it
/// against the map. Any stop may be false (not at a station: a hold at a signal); the leg
/// then runs on to the next. `run` is the whole layer over the stops so far, as the
/// pipeline runs it causally at each stop.
final class StationLayer {
    struct Measured { let yaw: Double?; let heading: Double?; let baro: Double? }

    private let tr: Model.Track
    private let c: [String: Double]
    private let nS: Int
    private let sinH: [[Double]], cosH: [[Double]]  // per profile
    private let lineM: Double
    // from the latest run
    private var now: [Double] = []  // [station * 2 + direction] P(the last real stop was there | stops so far)
    private var sinceReal: [Double] = []  // per (station, direction): m from its stop to the latest stop
    private var path: [Int] = []  // station of each stop in the most likely explanation, -1 false
    private(set) var pReal: Double?  // P(the latest stop is at a station | the stops so far)
    private(set) var lastLeg: Double?  // m, from the stop before to the latest

    init(model: Model) {
        tr = model.track
        c = model.stations
        nS = tr.stations.count
        sinH = tr.profiles.map { $0.heading_south.map { sin($0 * .pi / 180) } }
        cosH = tr.profiles.map { $0.heading_south.map { cos($0 * .pi / 180) } }
        let south = tr.profiles[tr.south].station_s
        lineM = south.last! - south.first!
    }

    // MARK: the map

    private func interp(_ a: [Double], _ x: Double, _ step: Double) -> Double {
        let u = min(max(x / step, 0), Double(a.count - 1))
        let i = min(Int(u), a.count - 2)
        return a[i] + (a[i + 1] - a[i]) * (u - Double(i))
    }

    /// The profile (index) of the track a train of this direction (> 0: southbound) runs on.
    private func usual(_ direction: Double) -> Int { direction > 0 ? tr.south : tr.north }

    /// Metres a train runs from station a to station b, along the track of its direction.
    private func legM(_ a: Int, _ b: Int) -> Double {
        let s = tr.profiles[usual(b > a ? 1 : -1)].station_s
        return abs(s[b] - s[a])
    }

    /// The compass heading of travel southbound (direction > 0) or northbound at s on the
    /// track of that direction.
    private func trackHeading(_ s: Double, _ direction: Double) -> Double {
        let k = usual(direction), step = tr.profiles[k].step
        let e = interp(sinH[k], s, step), nth = interp(cosH[k], s, step)
        return mod360(atan2(e, nth) * 180 / .pi + (direction > 0 ? 0 : 180))
    }

    private func mod360(_ x: Double) -> Double { let m = x.truncatingRemainder(dividingBy: 360); return m < 0 ? m + 360 : m }
    private func wrap(_ x: Double) -> Double { mod360(x + 180) - 180 }

    // MARK: the measurements

    private func robust(_ r: [Double], _ outlier: Double, _ weight: Double) -> Double {
        weight * r.reduce(0) { $0 + log((1 - outlier) * exp(-0.5 * $1 * $1) + outlier * 0.05) }
    }

    private func headingOff(_ ratio: Double) -> Double {
        let p = c["HEADING_P_OFF"]!
        return logAddExp(log1p(-p) + ratio, log(p))
    }

    /// The seconds of a leg that each measurement can use.
    private struct Usable { var yaw: [Int] = [], heading: [Int] = [], baro: [Int] = [] }

    /// log p(what was measured along a leg | it ran from station a to station b), beyond its length.
    private func legLogLik(_ a: Int, _ b: Int, _ dMeas: Double, _ t0: Int, _ use: Usable,
                           _ dist: [Double], _ v: [Double], _ meas: [Measured]) -> Double {
        let direction: Double = b > a ? 1 : -1
        let on = tr.profiles[usual(direction)]
        let sa = on.station_s[a], scale = legM(a, b) / dMeas
        func pos(_ t: Int) -> Double { sa + direction * (dist[t] - dist[t0]) * scale }
        var ll = 0.0
        if use.yaw.count >= 5 {
            ll += robust(use.yaw.map { t in (meas[t].yaw! - direction * v[t] * interp(on.curvature, pos(t), on.step)) / c["YAW_SD"]! },
                         c["YAW_OUTLIER"]!, c["YAW_WEIGHT"]!)
        }
        if use.heading.count >= 5 {
            let r = use.heading.map { t in wrap(meas[t].heading! - trackHeading(pos(t), direction)) / c["HEADING_SD"]! }
            ll += headingOff(robust(r, c["HEADING_OUTLIER"]!, c["HEADING_WEIGHT"]!)
                             + c["HEADING_WEIGHT"]! * Double(r.count) * c["HEADING_VS_ANY"]!)
        }
        if use.baro.count >= 20 {
            let r = use.baro.map { t in meas[t].baro! - interp(on.elevation, pos(t), on.elev_step) }
            let s = r.sorted(), k = s.count
            let med = k % 2 == 1 ? s[k / 2] : (s[k / 2 - 1] + s[k / 2]) / 2
            ll += robust(r.map { ($0 - med) / c["BARO_SD"]! }, c["BARO_OUTLIER"]!, c["BARO_WEIGHT"]!)
        }
        return ll
    }

    /// [station * 2 + direction] log p(heading measured around a stop | station, direction),
    /// from the 15 s up to it.
    private func stopLogLik(_ t: Int, _ meas: [Measured]) -> [Double] {
        var out = [Double](repeating: 0, count: 2 * nS)
        let h = meas[max(t - 15, 0)...t].compactMap(\.heading)
        guard h.count >= 5 else { return out }
        let sx = h.reduce(0) { $0 + sin($1 * .pi / 180) } / Double(h.count)
        let cx = h.reduce(0) { $0 + cos($1 * .pi / 180) } / Double(h.count)
        let here = atan2(sx, cx) * 180 / .pi
        let o = c["HEADING_OUTLIER"]!
        for a in 0..<nS { for d in 0..<2 {
            let direction: Double = d == 0 ? 1 : -1
            let z = wrap(here - trackHeading(tr.profiles[usual(direction)].station_s[a], direction)) / c["HEADING_SD"]!
            out[2 * a + d] = headingOff(log((1 - o) * exp(-0.5 * z * z) + o * 0.05) + c["HEADING_VS_ANY"]!)
        } }
        return out
    }

    /// [a * n + b] log p(a span of the first layer's output | it ran from station a to b),
    /// with `nFalse` false stops inside it and the one at its end real (stations.py, _span_logw).
    private func spanLogW(_ t0: Int, _ t1: Int, _ nFalse: Int, _ dist: [Double], _ v: [Double], _ meas: [Measured]) -> [Double] {
        let n = nS, pFalse = c["P_FALSE"]!
        let d = max(dist[t1] - dist[t0], 1)
        let sd = hypot(c["DIST_REL"]! * d, c["DIST_ABS"]!)
        var use = Usable()
        for t in t0..<t1 {
            if meas[t].yaw != nil, v[t] > c["MIN_YAW_SPEED"]! { use.yaw.append(t) }
            if meas[t].heading != nil { use.heading.append(t) }
            if meas[t].baro != nil, v[t] > c["MIN_BARO_SPEED"]! { use.baro.append(t) }
        }
        var ld = [Double](repeating: -.infinity, count: n * n), ls = [Double](repeating: 0, count: n * n)
        for a in 0..<n { for b in 0..<n where a != b {
            let trueD = legM(a, b)
            if abs(trueD - d) > 6 * sd { continue }
            let z = (d - trueD) / sd
            ld[a * n + b] = -0.5 * z * z - log(sd) + Double(abs(b - a) - 1) * log(c["P_SKIP"]!)
            ls[a * n + b] = legLogLik(a, b, d, t0, use, dist, v, meas)
            // where the false stops fell: anywhere along the leg (ordered uniforms)
            if nFalse > 0 { ld[a * n + b] += lgamma(Double(nFalse + 1)) - Double(nFalse) * log(trueD) }
        } }
        var total = logSumExp(ld)
        var lw: [Double]
        if total.isFinite {
            lw = zip(ld, ls).map { $0 + $1 }
            let shift = total - logSumExp(lw)
            lw = lw.map { $0 + shift }
        } else {  // nothing explains it: its distance anywhere on the line
            lw = ld
            total = -log(lineM)
        }
        // an unexplained span: any hop ahead, P_UNEXPLAINED as likely as all the explanations
        let floor = total + log(c["P_UNEXPLAINED"]! / Double(n * (n - 1)))
        let extra = Double(nFalse) * log(pFalse) + log1p(-pFalse)
        for a in 0..<n { for b in 0..<n { lw[a * n + b] = a == b ? -.infinity : logAddExp(lw[a * n + b], floor) + extra } }
        return lw
    }

    private func lOpen(_ m: Int) -> Double {
        m == 0 ? 0 : Double(m) * log(c["P_FALSE"]! * Double(nS - 1) / lineM)
    }

    /// The layer over the stops (seconds into the arrays) given the first layer's odometry
    /// (`dist`, no distance while standing) and speeds since the first stop, smoothed up to
    /// the last of them, and what was measured each second. Keeps what the latest stop says.
    func run(stops ts: [Int], dist: [Double], v: [Double], meas: [Measured]) {
        let n = nS, J = ts.count
        let lReal = log1p(-c["P_FALSE"]!)
        var logw = [[Double]](repeating: [], count: J * J)  // [k * J + j]
        for j in 0..<J { for k in 0..<j { logw[k * J + j] = spanLogW(ts[k], ts[j], j - k - 1, dist, v, meas) } }
        let loge: [[Double]] = ts.map { t in
            let e = stopLogLik(t, meas)
            let z = logSumExp(e) - log(Double(e.count))
            return e.map { $0 - z }
        }
        // forward: la[j][b * 2 + d] = log p(stops up to j, j real, at (b, d)); and its Viterbi twin
        var la = [[Double]](), vm = [[Double]]()
        var back = [[(k: Int, a: Int)]]()  // [j][b * 2 + d]
        for j in 0..<J {
            let first = lOpen(j) + lReal - log(Double(2 * n))
            var sum = [Double](repeating: first, count: 2 * n)
            var best = [Double](repeating: first, count: 2 * n)
            var from = [(k: Int, a: Int)](repeating: (-1, -1), count: 2 * n)
            for k in 0..<j {
                let w = logw[k * J + j]
                for b in 0..<n { for d in 0..<2 {
                    // southbound (d 0): from a station before b; northbound: after it
                    let range = d == 0 ? 0..<b : (b + 1)..<n
                    var terms: [Double] = []
                    var top = -Double.infinity, arg = -1
                    for a in range {
                        terms.append(la[k][2 * a + d] + w[a * n + b])
                        let x = vm[k][2 * a + d] + w[a * n + b]
                        if x > top { (top, arg) = (x, a) }
                    }
                    sum[2 * b + d] = logAddExp(sum[2 * b + d], logSumExp(terms))
                    if arg >= 0, top > best[2 * b + d] { best[2 * b + d] = top; from[2 * b + d] = (k, arg) }
                } }
            }
            la.append(zip(sum, loge[j]).map { $0 + $1 })
            vm.append(zip(best, loge[j]).map { $0 + $1 })
            back.append(from)
        }
        let j = J - 1
        let lreal = la.map(logSumExp)
        // P(the latest stop real | stops so far): against it false, with every real stop before it (or none)
        let lfalse = logSumExp([lOpen(j + 1)] + (0..<j).map { lreal[$0] + lOpen(j - $0) })
        pReal = lreal[j].isFinite ? 1 / (1 + exp(lfalse - lreal[j])) : 0
        // where the last real stop among them was, and how far back
        var terms = [Double](repeating: -.infinity, count: 2 * n)
        var bestK = [Int](repeating: j, count: 2 * n), bestKVal = [Double](repeating: -.infinity, count: 2 * n)
        for k in 0...j { for s in 0..<(2 * n) {
            let x = la[k][s] + lOpen(j - k)
            terms[s] = logAddExp(terms[s], x)
            if x > bestKVal[s] { (bestKVal[s], bestK[s]) = (x, k) }
        } }
        let lall = logAddExp(logSumExp(terms), lOpen(j + 1))
        now = terms.map { exp($0 - lall) }
        sinceReal = bestK.map { dist[ts[j]] - dist[ts[$0]] }
        lastLeg = j > 0 ? dist[ts[j]] - dist[ts[j - 1]] : nil
        // the most likely explanation (Viterbi): the last real stop is j', the ones after it false
        path = [Int](repeating: -1, count: J)
        let ends = (0..<J).map { vm[$0].max()! + lOpen(J - 1 - $0) }
        var jj = ends.indices.max { ends[$0] < ends[$1] || (ends[$0] == ends[$1] && $0 > $1) }!
        if ends[jj] > lOpen(J) {
            var s = vm[jj].indices.max { vm[jj][$0] < vm[jj][$1] || (vm[jj][$0] == vm[jj][$1] && $0 > $1) }!
            let d = s % 2
            while jj >= 0 {
                path[jj] = s / 2
                let f = back[jj][s]
                jj = f.k
                s = 2 * f.a + d
            }
        }
    }

    /// The station of every stop in the most likely explanation, nil where it was no station.
    func pathNames() -> [String?] { path.map { $0 >= 0 ? tr.stations[$0] : nil } }

    /// For the hypothesis (station a, direction dir) and metres since that stop: the
    /// station behind, the next one ahead that hasn't clearly been passed (an express skips
    /// some), and the position between them.
    private func segment(_ a: Int, _ dir: Int, _ d: Double) -> (last: Int, next: Int?, from: Double, to: Double?) {
        let step = dir == 0 ? 1 : -1
        let at = tr.profiles[usual(Double(step))].station_s
        let here = at[a] + Double(step) * d
        var nxt = a + step
        while nxt >= 0, nxt < nS, Double(step) * (at[nxt] - here) < -300 { nxt += step }
        guard nxt >= 0, nxt < nS else { return (a, nil, abs(here - at[a]), nil) }
        return (nxt - step, nxt, abs(here - at[nxt - step]), max(abs(at[nxt] - here), 0))
    }

    /// The most probable (station, direction) of the last real stop, turned into "between
    /// here and there". `d`: metres since the latest stop.
    func place(metresSinceStop d: Double) -> Belief.Place? {
        guard !now.isEmpty else { return nil }
        let ranked = now.indices.sorted { now[$0] > now[$1] }
        let best = ranked[0], second = ranked[1]
        guard now[best] > 0.2 else { return nil }  // one stop in, with nothing to tell the stations apart
        let seg = segment(best / 2, best % 2, sinceReal[best] + d)
        var alternative: String?
        if now[second] > 0.15 {
            let alt = segment(second / 2, second % 2, sinceReal[second] + d)
            alternative = tr.stations[alt.last] + (alt.next.map { " → " + tr.stations[$0] } ?? "")
        }
        let span = seg.to.map { seg.from + $0 } ?? 1
        return Belief.Place(
            last: tr.stations[seg.last], next: seg.next.map { tr.stations[$0] },
            southbound: best % 2 == 0, confidence: now[best],
            progress: seg.next == nil ? 0 : min(max(seg.from / max(span, 1), 0), 1),
            metresFromLast: seg.from, metresToNext: seg.to, alternative: alternative)
    }

    /// Where the last real stop was, most probable first.
    func top(_ k: Int) -> [Belief.Station] {
        now.indices.filter { now[$0] > 0.005 }.sorted { now[$0] > now[$1] }.prefix(k)
            .map { .init(name: tr.stations[$0 / 2], southbound: $0 % 2 == 0, p: now[$0]) }
    }
}

func logAddExp(_ a: Double, _ b: Double) -> Double {
    let m = max(a, b)
    return m == -.infinity ? -.infinity : m + log(exp(a - m) + exp(b - m))
}

func logSumExp(_ x: [Double]) -> Double {
    let m = x.max() ?? -.infinity
    guard m.isFinite else { return m }
    return m + log(x.reduce(0) { $0 + exp($1 - m) })
}
