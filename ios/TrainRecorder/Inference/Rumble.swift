import Foundation

/// The rumble's gain offset, followed causally (model/emissions.py, RumbleLive). Phones and
/// microphone modes differ by about 10 dB in level, and seats and pockets by several more,
/// so the rumble is fitted relative to standing and each recording's offset is learnt as it
/// goes: from seconds a filter without the rumble (so it can't confirm itself) is sure of,
/// in a door cycle or cruising fast. Before it has locked on, the rumble says nothing.
///
/// With an AR(1) residual (`ar_phi` > 0) the rumble weighs the transitions instead of
/// each second: `factors` gives that weight per edge of the transition matrix.
struct RumbleLive {
    private let q: Model.Level
    private let mu2: [Double]
    private let outlier: Double, floor: Double
    private let initN: Int, maxW: Double, maxSd: Double, initSd: Double, cruiseV: Double
    private let door: [Int]  // the door cycle's states: door-open chime, doors open, door-close chime
    private(set) var delta: Double?  // dB, nil until locked on
    private var wSum = 0.0
    private var first: [Double] = []

    init(_ q: Model.Level, model: Model) {
        self.q = q
        mu2 = q.mu.map { $0 * $0 }
        (outlier, floor) = (model.level_outlier, model.level_floor)
        let c = model.rumble_live
        (initN, maxW, maxSd, initSd, cruiseV) = (Int(c["INIT_N"]!), c["MAX_W"]!, c["MAX_SD"]!, c["INIT_SD"]!, c["CRUISE_V"]!)
        door = [model.open_chime_state, model.open_state, model.close_chime_state]
    }

    var phi: Double { q.ar_phi ?? 0 }
    var usesAR: Bool { phi > 0 }

    private var offsetVar: Double { initSd * initSd / (1 + wSum / 20) }

    /// Per state, the log-likelihood of reading `x` (nil before locking on).
    func emit(_ x: Double) -> [Double]? {
        guard let delta, x.isFinite else { return nil }
        let sd = (q.sd * q.sd + offsetVar).squareRoot()
        return q.mu.map { m in
            let z = (x - delta - m) / sd
            return q.weight * log((1 - outlier) * exp(-0.5 * z * z) + outlier * floor)
        }
    }

    /// The AR(1) innovation of the step from reading `prev` to `cur`, and its sd (nil
    /// before locking on).
    func arObs(_ prev: Double, _ cur: Double) -> (y: Double, sd: Double)? {
        guard let delta, phi > 0, prev.isFinite, cur.isFinite else { return nil }
        let sd = (q.ar_sd! * q.ar_sd! + (1 - phi) * (1 - phi) * offsetVar).squareRoot()
        return ((cur - delta) - phi * (prev - delta), sd)
    }

    /// The weight of an AR(1) observation on a transition whose expected innovation is
    /// `dmu` (mu[to] - phi mu[from]).
    func factor(_ obs: (y: Double, sd: Double), dmu: Double) -> Double {
        let z = (obs.y - dmu) / obs.sd
        return pow((1 - outlier) * exp(-0.5 * z * z) + outlier * floor, q.ar_weight!)
    }

    /// Learn from second's reading `x`, given the belief `post` of the filter without the rumble.
    mutating func update(_ x: Double, post: [Double], v: [Double]) {
        guard x.isFinite else { return }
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
        let y = x - m
        guard let delta else {
            first.append(y)
            if first.count >= initN {
                let s = first.sorted(), c = s.count
                self.delta = c % 2 == 1 ? s[c / 2] : (s[c / 2 - 1] + s[c / 2]) / 2
                wSum = Double(initN)
                first.removeAll()
            }
            return
        }
        let s2 = q.sd * q.sd + variance + offsetVar
        let core = (1 - outlier) * exp(-0.5 * (y - delta) * (y - delta) / s2)
        let pIn = core / (core + outlier * floor)
        let w = min(wSum, maxW)
        self.delta = (w * delta + pIn * y) / (w + pIn)
        wSum = min(w + pIn, maxW)
    }

    /// The belief jumped to a door-open chime with probability `pJump`: forget the
    /// platform's audio from before boarding.
    mutating func forget(_ pJump: Double) {
        let keep = max(1 - pJump, 0)
        if keep < 0.5 {
            delta = nil
            wSum = 0
            first.removeAll()
        } else {
            wSum *= keep
        }
    }
}
