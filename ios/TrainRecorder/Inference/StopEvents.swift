import Foundation
import simd

/// A stop as it unfolds: when the wheels stopped and started, and the doors' chimes, each to
/// about 0.1 s (docs/stop-timeline.md). What the stop widget draws.
/// Times are seconds into the recording (in a `Ride`, Unix s).
struct StopInstance: Sendable, Equatable, Codable {
    enum Kind: String, Sendable, Codable {
        case wheelStop = "wheel_stop", openStart = "open_start", openEnd = "open_end"
        case closeStart = "close_start", closeEnd = "close_end", wheelStart = "wheel_start"
    }

    struct Event: Sendable, Equatable, Codable {
        var kind: Kind
        var t: Double
    }

    var id: Int
    var start: Double  // the wheels stopping; if that wasn't seen, the first thing that was
    var end: Double?  // the wheels starting for good; nil while the train is still there
    var events: [Event]  // in order

    /// When the doors last began to close.
    var lastClose: Double? { events.last { $0.kind == .closeStart }?.t }

    /// With its times moved by `seconds`.
    func shifted(by seconds: Double) -> StopInstance {
        StopInstance(id: id, start: start + seconds, end: end.map { $0 + seconds },
                     events: events.map { Event(kind: $0.kind, t: $0.t + seconds) })
    }
}

/// As meta.json has it (docs/recorder.md), its times uptimes.
extension StopInstance {
    var meta: [String: Any] {
        ["started_uptime_s": start, "ended_uptime_s": end ?? NSNull(),
         "events": events.map { ["kind": $0.kind.rawValue, "uptime_s": $0.t] as [String: Any] }]
    }

    init?(meta: [String: Any]) {
        guard let start = meta["started_uptime_s"] as? Double else { return nil }
        self.init(id: 0, start: start, end: meta["ended_uptime_s"] as? Double,
                  events: (meta["events"] as? [[String: Any]] ?? []).compactMap { e in
                      guard let kind = (e["kind"] as? String).flatMap(Kind.init), let t = e["uptime_s"] as? Double else { return nil }
                      return Event(kind: kind, t: t)
                  })
    }
}

/// The 10 Hz stop-event HMM (phone-sensor-fusion/model/stop_events.py): a strictly causal
/// forward filter over the phases of a stop, and each tick the posterior of the last 2 s again
/// given everything up to now (model/stop_timeline.py, RollingSmoother).
struct StopEventFilter {
    /// What the 1 Hz model believed at the end of the second before a tick's.
    struct Context {
        var gravity: SIMD3<Double>?  // g, in the gyro frame; nil: that frame can't be used yet
        var gravityVar = 0.0  // along the track, (m/s^2)^2
        var forward: SIMD3<Double>?  // the direction of travel in the gyro frame; nil: not known
        var pFast = 0.0, pChimeFast = 0.0, pStopped = 0.0
        var rumbleOffset: Double?
    }

    private let p: Model.StopEvents
    private let g: Double, restingMax: Double, heldMax: Double
    private let accelSdPerRad: Double, calmTurning: Double, startVar: Double
    private let n: Int, lag: Int
    private let edges: [(from: Int, to: Int, p: Double)]

    private(set) var tick = -1  // the latest taken in
    private var alphas: [[Double]] = [], bs: [[Double]] = []  // the latest lag + 1 ticks'
    private var recentAccel: [Double?] = []  // along the track, the latest 7 ticks

    init(model: Model) {
        p = model.stop_events
        g = model.along["G"]!
        (restingMax, heldMax) = (model.phone.resting_max, model.phone.held_max)
        (accelSdPerRad, calmTurning) = (model.along["ACCEL_SD_PER_RAD_S"]!, model.along["CALM_TURNING"]!)
        startVar = model.along["ZERO_START_SD"]! * model.along["ZERO_START_SD"]!
        n = p.prior.count
        lag = Int(p.constants.SETTLE_LAG_TICKS)
        edges = p.transitions.map { (Int($0[0]), Int($0[1]), $0[2]) }
    }

    /// Take in the next tick. Returns P(mode) (Belief.modeP's order) for the last ticks up to
    /// it, at most `lag` + 1 of them, as they are believed now.
    mutating func step(_ f: Frame.Tick, _ c: Context) -> [[Double]] {
        tick += 1
        let lb = emissions(f, c), top = lb.max()!
        let b = lb.map { exp($0 - top) }
        var a = [Double](repeating: 0, count: n)
        if let before = alphas.last {
            for e in edges { a[e.to] += before[e.from] * e.p }
        } else {
            a = p.prior
        }
        for s in 0..<n { a[s] *= b[s] }
        alphas.append(normalised(a))
        bs.append(b)
        if alphas.count > lag + 1 { alphas.removeFirst(); bs.removeFirst() }

        let m = alphas.count
        var out = [[Double]](repeating: [], count: m)
        out[m - 1] = modes(alphas[m - 1])
        var beta = [Double](repeating: 1, count: n)
        for i in stride(from: m - 2, through: 0, by: -1) {
            var before = [Double](repeating: 0, count: n)
            for e in edges { before[e.from] += e.p * bs[i + 1][e.to] * beta[e.to] }
            beta = normalised(before)
            out[i] = modes(normalised((0..<n).map { alphas[i][$0] * beta[$0] }))
        }
        return out
    }

    private func normalised(_ x: [Double]) -> [Double] {
        let total = x.reduce(0, +)
        return total > 0 ? x.map { $0 / total } : [Double](repeating: 1 / Double(n), count: n)
    }

    private func modes(_ post: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: 6)
        for s in 0..<n { out[p.mode[s]] += post[s] }
        return out
    }

    /// np.digitize: how many of the edges x has reached.
    private func bin(_ x: Float, _ edges: [Double]) -> Int { edges.reduce(0) { Double(x) >= $1 ? $0 + 1 : $0 } }

    /// Log-likelihoods per state (stop_events.py, log_emissions).
    private mutating func emissions(_ f: Frame.Tick, _ c: Context) -> [Double] {
        let k = p.constants
        var lb = [Double](repeating: 0, count: n)

        // the chimes
        let open = k.W_OPEN_CHIME * p.open_llr[bin(f.openP1, p.open_edges[0])][bin(f.openP2, p.open_edges[1])]
        for s in p.open_chime { lb[s] += open }
        let close = k.W_CLOSE_CHIME * p.close_llr[bin(f.closeP1, p.close_edges[0])][bin(f.closeP2, p.close_edges[1])][bin(f.closeFund, p.close_edges[2])]
        for s in p.close_chime { lb[s] += close }
        for s in p.close_gap { lb[s] -= 0.05 }

        // the acceleration along the track, and its latest change; before the direction of
        // travel is known, the size of the horizontal acceleration
        let turning = pow(10, Double(f.gyroRms)), turnVar = (accelSdPerRad * turning) * (accelSdPerRad * turning)
        var along: Double?, level: Double?
        let gravityVar = c.gravity == nil ? startVar : c.gravityVar
        if let gravity = c.gravity {
            let d = (f.acc - gravity) * g
            if let forward = c.forward {
                along = -simd_dot(d, forward)
            } else if gravityVar < 0.35 * 0.35 {
                let up = gravity / max(simd_length(gravity), 1e-9)
                level = simd_length(d - simd_dot(d, up) * up)
            }
        }
        recentAccel.append(along)
        if recentAccel.count > 7 { recentAccel.removeFirst() }
        func add(_ q: Model.StopEvents.Gauss, _ x: Double, _ extra: Double, weight: Double) {
            let out = k.ACCEL_OUTLIER_SD * k.ACCEL_OUTLIER_SD
            let lpOut = -0.5 * x * x / out - 0.5 * log(out) + log(k.ACCEL_OUTLIER_EPS)
            let ll = zip(q.mu, q.sd).map { mu, sd in
                let v = sd * sd + extra
                return weight * logAddExp(-0.5 * (x - mu) * (x - mu) / v - 0.5 * log(v) + log(1 - k.ACCEL_OUTLIER_EPS), lpOut)
            }
            for s in 0..<n { lb[s] += ll[p.accel_group[s]] }
        }
        if turning < k.ACCEL_TURN_GATE {
            if let along {
                add(p.accel, along, gravityVar + turnVar, weight: k.W_ACCEL)
                // the last two ticks' mean less that of the four from six ago
                let now = recentAccel.suffix(2).compactMap { $0 }, before = recentAccel.prefix(4).compactMap { $0 }
                if recentAccel.count == 7, now.count == 2, before.count == 4, turning < calmTurning {
                    add(p.da, now.reduce(0, +) / 2 - before.reduce(0, +) / 4, 1.5 * turnVar, weight: k.W_DA)
                }
            } else if let level {
                add(p.hmag, level, gravityVar + turnVar, weight: k.W_HMAG)
            }
        }

        // the vibration, sway and rumble levels
        func add(level q: Model.StopEvents.Gauss, _ x: Double, weight: Double) {
            let ll = zip(q.mu, q.sd).map { mu, sd in
                let z = (x - mu) / sd
                return weight * log((1 - k.LEVEL_OUTLIER_EPS) * exp(-0.5 * z * z) + k.LEVEL_OUTLIER_EPS * k.LEVEL_OUTLIER_FLOOR)
            }
            for s in 0..<n { lb[s] += ll[p.level_group[s]] }
        }
        let gyro = Double(f.gyroRms)
        if gyro < restingMax {
            add(level: p.vib, Double(f.vibDb), weight: k.W_VIB)
            add(level: p.sway_rest, Double(f.swayDb), weight: k.W_SWAY)
        } else if gyro < heldMax {
            add(level: p.sway_held, Double(f.swayDb), weight: k.W_SWAY)
        }
        if let offset = c.rumbleOffset { add(level: p.rumble, Double(f.rumbleDb) - offset, weight: k.W_RUMBLE) }

        // the 1 Hz model's speed
        func penalise(_ states: [Int], _ x: Double, _ weight: Double) {
            let by = weight * log(1 - min(max(x, 0), 0.999))
            for s in states { lb[s] += by }
        }
        penalise(p.fast_vetoed, c.pFast, k.W_FAST_VETO)
        penalise(p.chime_fast_vetoed, c.pChimeFast, k.W_CHIME_FAST)
        penalise(p.stop_penalized, c.pStopped, k.W_STOP_CTX)
        return lb
    }
}

/// The stop instances of a ride, from the filter's beliefs as they come (the state machine of
/// phone-sensor-fusion/model/stop_timeline.py, simulate_timeline). Every tick the events of
/// the last 2 s are made again from what is believed of them now; older ones are final.
struct StopTimeline {
    private typealias Found = (tick: Int, event: StopInstance.Event)
    private enum State { case pending, active, left }

    private struct Working {
        let id: Int
        var state: State
        let from: Int  // the first tick whose events are its
        let opened: Double  // when it was opened
        var settled: [Found]
        var metres = 0.0, topSpeed = 0.0  // since the wheels started
        var fastTicks = 0, seenSlow = false
        /// At a station, not held somewhere else: decided while the train stands there.
        var isStation = false
        var place: (station: String, southbound: Bool, p: Double)?
    }

    /// An instance as it is now, and whether it is a stop at a station.
    struct Entry {
        var instance: StopInstance
        var isStation: Bool
        var isVisible = true  // false: too short so far to say it is a stop at all
        var place: (station: String, southbound: Bool, p: Double)?
    }

    private static let dt = 0.1, enter = 0.65, exit = 0.35
    private let c: Model.StopEvents.Constants
    private let lag: Int, lookback: Int

    private(set) var finished: [Entry] = []  // oldest first
    private var working: Working?
    private var live: [Found] = []  // of the last 2 s, as believed now
    private var settled: [Found] = []  // older, not in a finished instance
    private var consumed = -1  // the last tick whose events an earlier instance had
    private var nextID = 1

    private var mode = 0  // at the last settled tick
    private var lastSettled = 0
    private var rows: [[Double]] = []  // P(mode) of the last settled ticks, up to `lastSettled`

    init(model: Model) {
        c = model.stop_events.constants
        (lag, lookback) = (Int(c.SETTLE_LAG_TICKS), Int(c.LOOKBACK))
    }

    /// The instance going on (or just left, and maybe not for good), if there is one.
    var current: Entry? { working.map { entry($0, end: nil) } }

    /// How long a stop is still shown once the train has left it, s.
    private static let shownAfter = 10.0

    /// The stop at a station to show at time t: the one the train stands at, or has just left.
    func shown(at t: Double) -> Entry? {
        if let w = working, w.state == .active, w.isStation { return current }
        let last = working?.state == .left ? current : finished.last
        guard let last, last.isStation, let end = last.instance.end, t - end < Self.shownAfter else { return nil }
        return last
    }

    /// What the localiser has to say about where the train stands: `served`, P(within
    /// STATION_TOL_M of a station the train calls at); `near`, P(within STATION_CHIME_MAX_M of
    /// any), or nil while it doesn't know where it is; and the likeliest station there.
    mutating func locate(served: Double, near: Double?, place: (station: String, southbound: Bool, p: Double)?) {
        guard let w = working, w.state != .left else { return }
        let chime = events(w).contains { Self.isChime($0.event.kind) }
        working!.isStation = served >= c.STATION_P_MIN || (chime && (near ?? 1) >= 0.5)
        working!.place = place
    }

    /// Take in tick `now`. tail: P(mode) of the last ticks up to it (StopEventFilter.step);
    /// speed: m/s, and served: as in `locate`, both a second ago.
    mutating func step(_ now: Int, tail: [[Double]], speed: Double, served: Double) {
        // 1. settle the tick that is now `lag` old
        var tail = tail[...]
        if now <= lag {
            rows = [tail.removeFirst()]
            mode = Self.likeliest(rows[0])
        } else {
            rows.append(tail.removeFirst())
            lastSettled += 1
            let window = Array(rows.suffix(lookback + 1))
            let found = transitions(window, from: window.count - 1, offset: lastSettled - window.count + 1, mode: &mode)
            settled += found
            if let w = working { working!.settled += found.filter { $0.tick >= w.from } }
            if rows.count > lookback + 1 { rows.removeFirst() }
        }
        guard now > 0 else { return }
        // 2. the events since, as believed now
        let before = Array(rows.suffix(lookback))
        var m = mode
        live = transitions(before + tail, from: before.count, offset: lastSettled - before.count + 1, mode: &m)

        let t = Double(now + 1) * Self.dt
        if advance(now, t, modeNow: Self.likeliest(tail.last ?? rows.last!), speed: speed, served: served) {
            openNext(t, served: served)
        }
    }

    // MARK: the events

    private static func likeliest(_ p: [Double]) -> Int { p.indices.max { p[$0] < p[$1] }! }
    private static func isChime(_ k: StopInstance.Kind) -> Bool { k == .openStart || k == .closeStart }

    /// Changes of mode with hysteresis, each timed where its probability crossed a half.
    /// rows[i] is tick offset + i.
    private func transitions(_ rows: [[Double]], from: Int, offset: Int, mode: inout Int) -> [Found] {
        var out: [Found] = []
        func change(to next: Int, at j: Int, _ p: (Int) -> Double) {
            var t = Double(j)
            for i in stride(from: j, through: max(1, j - 8), by: -1) where p(i - 1) < 0.5 && p(i) >= 0.5 {
                t = Double(i) - 0.5 + (0.5 - p(i - 1)) / max(p(i) - p(i - 1), 1e-9)
                break
            }
            t = (t + Double(offset)) * Self.dt
            func add(_ k: StopInstance.Kind) { out.append((offset + j, .init(kind: k, t: t))) }
            if mode == 0 { add(.wheelStop) } else if next == 0 { add(.wheelStart) }
            if next == 2 { add(.openStart) } else if mode == 2 { add(.openEnd) }
            if next == 4 { add(.closeStart) } else if mode == 4 { add(.closeEnd) }
            mode = next
        }
        for j in from..<max(rows.count, from) {
            let p = rows[j]
            if p[mode] > Self.exit { continue }
            if mode == 0, 1 - p[0] >= Self.enter {
                change(to: 1 + Self.likeliest(Array(p[1...])), at: j) { 1 - rows[$0][0] }
                continue
            }
            let next = Self.likeliest(p)
            if next != mode, p[next] >= Self.enter { change(to: next, at: j) { rows[$0][next] } }
        }
        return out
    }

    // MARK: the instances

    private func events(_ w: Working) -> [Found] { w.settled + live.filter { $0.tick >= w.from } }

    /// The last tick of each kind: the wheels starting, and anything a standing train does.
    private func lastTicks(_ e: [Found]) -> (left: Int, stood: Int) {
        (e.last { $0.event.kind == .wheelStart }?.tick ?? -1, e.last { $0.event.kind != .wheelStart }?.tick ?? -1)
    }

    /// Move the instance going on along. Returns whether to look for the next one.
    private mutating func advance(_ now: Int, _ t: Double, modeNow: Int, speed: Double, served: Double) -> Bool {
        guard var w = working else { return true }
        let all = events(w)
        guard !all.isEmpty else {  // on second thoughts, nothing happened
            working = nil
            return false
        }
        let chime = all.contains { Self.isChime($0.event.kind) }
        let (left, stood) = lastTicks(all)
        let departed = left >= 0 && left >= stood

        if w.state == .pending {
            if departed, !chime {  // too short to be a stop
                consumed = max(consumed, left)
                working = nil
                return false
            }
            let start = (all.first { $0.event.kind == .wheelStop } ?? all[0]).event.t
            if chime || served >= c.STATION_P_MIN || t - start >= c.HOLD_CONFIRM_S { w.state = .active }
        }
        switch w.state {
        case .pending: break
        case .active:
            if departed {
                w.state = .left
                (w.metres, w.topSpeed, w.fastTicks) = (0, speed, 0)
                break
            }
            // going fast, whatever became of the wheels starting
            if speed < c.FORCE_CLOSE_SLOW_V { w.seenSlow = true }
            let armed = w.seenSlow || t - w.opened >= c.FORCE_CLOSE_MIN_AGE_S
            w.fastTicks = armed && modeNow != 2 && modeNow != 4 && speed >= c.FORCE_CLOSE_V ? w.fastTicks + 1 : 0
            if Double(w.fastTicks) >= (c.FORCE_CLOSE_S / Self.dt).rounded() {
                finish(w, end: t)
                consumed = max(consumed, now)
                return false
            }
        case .left:
            if left < 0 {  // on second thoughts, it didn't leave
                w.state = .active
                break
            }
            w.metres += max(speed, 0) * Self.dt
            w.topSpeed = max(w.topSpeed, speed)
            if stood > left {
                // it stopped again: the same stop if it only crept along
                let new = all.filter { $0.tick > left }, newChime = new.contains { Self.isChime($0.event.kind) }
                if w.metres < c.MERGE_DIST_M, newChime || w.topSpeed < c.MERGE_MAX_V {
                    w.state = .active
                } else {
                    finish(w, before: new[0].tick)
                    working = open(from: new[0].tick, t, visible: newChime || served >= c.STATION_P_MIN)
                    return false
                }
            } else if w.metres >= c.MERGE_DIST_M, left <= lastSettled {
                finish(w)
                return true
            }
        }
        working = w
        return false
    }

    private mutating func openNext(_ t: Double, served: Double) {
        settled.removeAll { $0.tick <= consumed }
        let free = settled + live.filter { $0.tick > consumed }
        guard let first = free.first(where: { $0.event.kind != .wheelStart }) else { return }
        // (the wheels stopping may yet turn up a little before the doors)
        let from = max(consumed + 1, first.tick - lag)
        let its = free.filter { $0.tick >= from }
        let chime = its.contains { Self.isChime($0.event.kind) }
        let (left, stood) = lastTicks(its)
        if left >= 0, left >= stood, !chime {
            consumed = max(consumed, left)
        } else {
            working = open(from: from, t, visible: chime || served >= c.STATION_P_MIN)
        }
    }

    private mutating func open(from: Int, _ t: Double, visible: Bool) -> Working {
        defer { nextID += 1 }
        return Working(id: nextID, state: visible ? .active : .pending, from: from, opened: t, settled: settled.filter { $0.tick >= from })
    }

    private func entry(_ w: Working, end: Double?, before: Int = .max) -> Entry {
        let all = events(w).filter { $0.tick < before }
        let (left, stood) = lastTicks(all)
        let start = all.first { $0.event.kind == .wheelStop } ?? all.first { $0.event.kind != .wheelStart } ?? all.first
        let wheelsStarted = left >= 0 && left >= stood ? all.last { $0.event.kind == .wheelStart }?.event.t : nil
        return Entry(instance: StopInstance(id: w.id, start: start?.event.t ?? w.opened, end: wheelsStarted ?? end, events: all.map(\.event)),
                     isStation: w.isStation, isVisible: w.state != .pending, place: w.place)
    }

    private mutating func finish(_ w: Working, end: Double? = nil, before: Int = .max) {
        finished.append(entry(w, end: end, before: before))
        consumed = max(consumed, events(w).last { $0.tick < before }?.tick ?? w.from)
        working = nil
    }
}
