import Foundation

/// The rumble's gain offset, followed causally (model/emissions.py, RumbleLive). Phones and
/// microphone modes differ by about 10 dB in level, and seats and pockets by several more,
/// so the rumble is fitted relative to standing and each recording's offset is learnt as it
/// goes: from seconds the filter is sure of, in a door cycle or cruising fast, with the phone
/// not being handled. Before it has locked on, the rumble says nothing.
///
/// The offset is the median of what the latest such seconds showed, so a loud start or a
/// change of level midway can't trap it.
///
/// With an AR(1) residual (`ar_phi` > 0) the rumble weighs the transitions instead of
/// each second: `factors` gives that weight per edge of the transition matrix.
struct RumbleLive {
    private let q: Model.Level
    private let mu2: [Double]
    private let outlier: Double, floor: Double
    private let initN: Int, maxW: Int, maxSd: Double, cruiseV: Double
    private let door: [Int]  // the door cycle's states: door-open chime, doors open, door-close chime
    private(set) var delta: Double?  // dB, nil until locked on
    private var recent: [Double] = []  // dB, the offset each of the latest seconds learnt from showed, oldest first

    init(_ q: Model.Level, model: Model) {
        self.q = q
        mu2 = q.mu.map { $0 * $0 }
        (outlier, floor) = (model.level_outlier, model.level_floor)
        let c = model.rumble_live
        (initN, maxW, maxSd, cruiseV) = (Int(c["INIT_N"]!), Int(c["MAX_W"]!), c["MAX_SD"]!, c["CRUISE_V"]!)
        door = [model.open_chime_state, model.open_state, model.close_chime_state]
    }

    var phi: Double { q.ar_phi ?? 0 }
    var usesAR: Bool { phi > 0 }
    var offsetVar: Double { q.sd * q.sd / Double(max(recent.count, 1)) }

    /// Per state, the log-likelihood of reading `x` at a given `offset` and `offsetVar`.
    func emit(_ x: Double, offset: Double, offsetVar: Double) -> [Double]? {
        guard x.isFinite else { return nil }
        let sd = (q.sd * q.sd + offsetVar).squareRoot()
        return q.mu.map { m in
            let z = (x - offset - m) / sd
            return q.weight * log((1 - outlier) * exp(-0.5 * z * z) + outlier * floor)
        }
    }

    /// Per state, the log-likelihood of reading `x` (nil before locking on).
    func emit(_ x: Double) -> [Double]? {
        guard let delta else { return nil }
        return emit(x, offset: delta, offsetVar: offsetVar)
    }

    /// The AR(1) innovation of the step from `prev` to `cur` at a given `offset` and `offsetVar`.
    func arObs(_ prev: Double, _ cur: Double, offset: Double, offsetVar: Double) -> (y: Double, sd: Double)? {
        guard phi > 0, prev.isFinite, cur.isFinite else { return nil }
        let sd = (q.ar_sd! * q.ar_sd! + (1 - phi) * (1 - phi) * offsetVar).squareRoot()
        return ((cur - offset) - phi * (prev - offset), sd)
    }

    /// The AR(1) innovation of the step from reading `prev` to `cur`, and its sd (nil
    /// before locking on).
    func arObs(_ prev: Double, _ cur: Double) -> (y: Double, sd: Double)? {
        guard let delta else { return nil }
        return arObs(prev, cur, offset: delta, offsetVar: offsetVar)
    }

    /// The weight of an AR(1) observation on a transition whose expected innovation is
    /// `dmu` (mu[to] - phi mu[from]).
    func factor(_ obs: (y: Double, sd: Double), dmu: Double) -> Double {
        let z = (obs.y - dmu) / obs.sd
        return pow((1 - outlier) * exp(-0.5 * z * z) + outlier * floor, q.ar_weight!)
    }

    /// Learn from second's reading `x`, given the filter's belief `post` about that second
    /// (nothing from a handled phone: fingers on it are heard in the rumble's band).
    mutating func update(_ x: Double, post: [Double], v: [Double], handled: Bool) {
        guard !handled, x.isFinite else { return }
        var inDoor = 0.0, speed = 0.0, m = 0.0, m2 = 0.0
        for s in door { inDoor += post[s] }
        for k in 0..<post.count {
            speed += post[k] * v[k]
            m += post[k] * q.mu[k]
            m2 += post[k] * mu2[k]
        }
        if inDoor <= 0.8, speed < cruiseV { return }
        let variance = max(m2 - m * m, 0)
        if variance > maxSd * maxSd { return }
        recent.append(x - m)
        if recent.count > maxW { recent.removeFirst() }
        if recent.count >= initN {
            let sorted = recent.sorted(), k = sorted.count / 2
            delta = sorted.count % 2 == 1 ? sorted[k] : (sorted[k - 1] + sorted[k]) / 2
        }
    }

    /// The belief jumped to a door-open chime: forget the platform's audio from before boarding.
    mutating func forget() {
        delta = nil
        recent.removeAll()
    }
}
