import Foundation

/// The rumble's gain offset, followed causally (model/emissions.py, RumbleLive). Phones and
/// microphone modes differ by about 10 dB in level, and seats and pockets by several more,
/// so the rumble is fitted relative to standing and each recording's offset is learnt as it
/// goes: from seconds the filter is sure of, in a door cycle or cruising fast, with the phone
/// not being handled. Before it has locked on, the rumble says nothing.
///
/// The offset's belief is a grid about the first reading, under the same Gaussian and
/// outliers as the rumble itself, slowly forgetting: a loud start or a change of level
/// midway can't trap it.
///
/// With an AR(1) residual (`ar_phi` > 0) the rumble weighs the transitions instead of
/// each second: `factors` gives that weight per edge of the transition matrix.
struct RumbleLive {
    private let q: Model.Level
    private let mu2: [Double]
    private let outlier: Double, floor: Double
    private let initN: Int, maxW: Double, maxSd: Double, initSd: Double, cruiseV: Double
    private let offsets: [Double]  // dB, the grid about the first reading
    private let door: [Int]  // the door cycle's states: door-open chime, doors open, door-close chime
    private(set) var delta: Double?  // dB, nil until locked on
    private var wSum = 0.0  // seconds learnt from, the forgotten ones discounted
    private var count = 0  // seconds learnt from
    private var gridVar = 0.0  // the grid belief's variance
    private var y0 = 0.0  // what the grid is about
    private var logP: [Double] = []  // over the grid, its maximum 0; empty before the first reading

    init(_ q: Model.Level, model: Model) {
        self.q = q
        mu2 = q.mu.map { $0 * $0 }
        (outlier, floor) = (model.level_outlier, model.level_floor)
        let c = model.rumble_live
        (initN, maxW, maxSd, initSd, cruiseV) = (Int(c["INIT_N"]!), c["MAX_W"]!, c["MAX_SD"]!, c["INIT_SD"]!, c["CRUISE_V"]!)
        let half = c["GRID_HALF"]!, step = c["GRID_STEP"]!
        offsets = (0...Int((2 * half / step).rounded())).map { -half + Double($0) * step }
        door = [model.open_chime_state, model.open_state, model.close_chime_state]
    }

    var phi: Double { q.ar_phi ?? 0 }
    var usesAR: Bool { phi > 0 }

    private var offsetVar: Double { max(gridVar, initSd * initSd / (1 + wSum / 20)) }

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
        let y = x - m
        if logP.isEmpty {
            y0 = y
            logP = [Double](repeating: 0, count: offsets.count)
        }
        let s2 = q.sd * q.sd + variance, decay = 1 - 1 / maxW
        for k in 0..<logP.count {
            let d = y - (y0 + offsets[k])
            logP[k] = decay * logP[k] + log((1 - outlier) * exp(-0.5 * d * d / s2) + outlier * floor)
        }
        let top = logP.max()!
        for k in 0..<logP.count { logP[k] -= top }
        wSum = decay * wSum + 1
        count += 1
        if count >= initN { summarise() }
    }

    /// The offset and its variance from the grid.
    private mutating func summarise() {
        let p = logP.map { exp($0) }, total = p.reduce(0, +)
        var mean = 0.0, variance = 0.0
        for k in 0..<p.count { mean += p[k] / total * (y0 + offsets[k]) }
        for k in 0..<p.count { variance += p[k] / total * (y0 + offsets[k] - mean) * (y0 + offsets[k] - mean) }
        (delta, gridVar) = (mean, variance)
    }

    /// The belief jumped to a door-open chime: forget the platform's audio from before boarding.
    mutating func forget() {
        (delta, wSum, count, gridVar) = (nil, 0, 0, 0)
        logP.removeAll()
    }
}
