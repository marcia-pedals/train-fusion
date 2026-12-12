import Foundation
import simd

/// A unit quaternion as (x, y, z, w), as phone-sensor-fusion/common/dsp.py has them.
typealias Quat = SIMD4<Double>

/// Rotate by b, then by a.
func quatMul(_ a: Quat, _ b: Quat) -> Quat {
    Quat(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
         a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
         a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
         a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z)
}

func quatConj(_ q: Quat) -> Quat { Quat(-q.x, -q.y, -q.z, q.w) }

func quatRotate(_ q: Quat, _ v: SIMD3<Double>) -> SIMD3<Double> {
    let u = SIMD3(q.x, q.y, q.z)
    let t = 2 * simd_cross(u, v)
    return v + q.w * t + simd_cross(u, t)
}

/// A value as the pipeline's float32 arrays hold it.
func single(_ x: Double) -> Double { Double(Float(x)) }
func single(_ v: SIMD3<Double>) -> SIMD3<Double> { SIMD3(single(v.x), single(v.y), single(v.z)) }
func single(_ q: Quat) -> Quat { Quat(single(q.x), single(q.y), single(q.z), single(q.w)) }

/// The angle (rad) between two attitudes: the net turn from one to the other
/// (model/along.py, turned).
func turnBetween(_ a: Quat, _ b: Quat) -> Double {
    2 * acos(min(max(abs(simd_dot(a, b)), 0), 1))
}

/// What the tracker believes, for showing. It is in the gyro frame, on the tracker's own
/// horizontal basis; `screen` turns it onto the phone's screen for an attitude of the
/// phone, so that the dial can follow the phone between beliefs (LiveDial).
struct AccelDial: Sendable {
    /// P(the reading for a train speeding up is at the angle `turned + 2 pi k / count` on
    /// the basis), per k.
    var belief: [Double]
    var turned: Double
    /// The basis, and the reading's direction at rest (down), in the gyro frame.
    var e1: SIMD3<Double>, e2: SIMD3<Double>, down: SIMD3<Double>
    /// g in m/s^2: a reading r (g, gyro frame) is (g r . e1, g r . e2) on the basis.
    var g: Double
    /// The reading the model last took, m/s^2 on the basis, about the zero believed.
    var reading: SIMD2<Double>
    /// How well the zero is known: its covariance on the basis (xx, xy, yy), (m/s^2)^2.
    var zero: SIMD3<Double>
    /// On the basis, the reading's direction for a train speeding up: either end of the
    /// axis once that is known; the end that is forward's once that is.
    var axis: SIMD2<Double>?
    var forward: SIMD2<Double>?
    /// The phone's attitude in the gyro frame when this was believed, and when that was
    /// (seconds into the recording).
    var attitude: Quat
    var time: Double

    /// The dial as if the screen were a window onto the floor: 2-vectors are horizontal
    /// ones, x to the right of the screen and y to its top, so a direction drawn on the
    /// screen points the way it points in the train, however the phone is turned.
    struct Screen {
        /// Direction k of the belief is at the angle `first + sense * 2 pi k / count`,
        /// anticlockwise from x: the train's front, if k is right.
        var first: Double, sense: Double
        var zero: SIMD3<Double>
        var axis: SIMD2<Double>?, forward: SIMD2<Double>?
        /// From the basis to the screen: a reading there is this acceleration here.
        var m: simd_double2x2
    }

    /// attitude: the phone's in the gyro frame.
    func screen(attitude q: Quat) -> Screen {
        // The screen's two directions, in the gyro frame, with the phone laid flat by the
        // smallest turn that does it (so the top of a phone on its side stays where it
        // points, and the top of one held upright goes away from whoever holds it).
        let out3 = quatRotate(q, SIMD3(0, 0, 1)), axis3 = simd_cross(out3, -down), near = 1 + simd_dot(out3, -down)
        func flat(_ v: SIMD3<Double>) -> SIMD3<Double> {
            guard near > 0.05 else { return v }  // (face down: as it is)
            let t = simd_cross(axis3, v)
            return v + t + simd_cross(axis3, t) / near
        }
        var top = flat(quatRotate(q, SIMD3(0, 1, 0)))
        top -= simd_dot(top, down) * down
        top = simd_length(top) > 1e-3 ? top / simd_length(top) : e1
        let right = -simd_cross(top, down)
        // the phone reads the negative of the train's acceleration, so (x, y) on (e1, e2) is
        // the acceleration -(x e1 + y e2)
        let m = simd_double2x2(columns: (-SIMD2(simd_dot(e1, right), simd_dot(e1, top)),
                                         -SIMD2(simd_dot(e2, right), simd_dot(e2, top))))
        let p = simd_double2x2(columns: (SIMD2(zero.x, zero.y), SIMD2(zero.y, zero.z)))
        let z = m * p * m.transpose
        let step = 2 * Double.pi / Double(max(belief.count, 1))
        let d0 = m * SIMD2(cos(turned), sin(turned)), d1 = m * SIMD2(cos(turned + step), sin(turned + step))
        return Screen(first: atan2(d0.y, d0.x), sense: d0.x * d1.y - d0.y * d1.x > 0 ? 1 : -1,
                      zero: SIMD3(z[0, 0], z[1, 0], z[1, 1]), axis: axis.map { m * $0 }, forward: forward.map { m * $0 }, m: m)
    }
}

/// The train's along-track acceleration out of the phone's horizontal acceleration in the
/// gyro frame, whatever the phone is doing: model/along.py's `Live`, step for step.
///
/// Each second the phone reads, across the vertical, h = -u x (the train's acceleration)
/// + b + noise: u the direction the train is heading in, b the zero. Neither is known
/// beforehand; this keeps a belief about both that each second's reading updates:
///  - u is one of `dirs` directions, each with a probability;
///  - b is a Gaussian (a Kalman filter), kept by tilting the vertical the readings are
///    taken across.
/// `step` is given how likely each speed change is from everything else, returns how likely
/// the reading is under each (u and b summed out), and takes up what the reading says of
/// u and b. The reasons for each rule are in model/along.py and model/README.md.
///
/// A value: copying it copies the belief (the engine steps a copy through the seconds
/// whose measurements aren't all in yet).
struct AlongLive {
    private let c: [String: Double]
    private let g: Double
    private let dv: [Double], dv2: [Double]  // the distinct speed changes of a step, m/s^2
    private let realIdx: [Int]  // those a train can make (|dv| <= MAX_DV)
    private let dvReal: [Double], dv2Real: [Double]
    private let eps: Double, sdOut: Double  // share and sd of readings that say nothing
    private let dirs: Int
    private let mix: Double
    private var turned = 0.0  // how far the directions have been turned with the track, rad
    private var n0: [Double], n1: [Double]  // the reading's direction for a train speeding up (-u), per direction
    private var p: [Double]
    private var up: SIMD3<Double>, e1: SIMD3<Double>, e2: SIMD3<Double>
    private var P: simd_double2x2
    /// The latest step's reading on the basis (e1, e2) as it was then, m/s^2, about the zero believed.
    private(set) var y = SIMD2<Double>()

    /// dv: the distinct speed changes of a step. first: the first second's reading (g, in
    /// the gyro frame).
    init(constants: [String: Double], outlier: Double, sdOutlier: Double, dv: [Double], first: SIMD3<Double>) {
        c = constants
        g = constants["G"]!
        self.dv = dv
        dv2 = dv.map { $0 * $0 }
        let maxDv = constants["MAX_DV"]!
        realIdx = dv.indices.filter { abs(dv[$0]) <= maxDv }
        dvReal = realIdx.map { dv[$0] }
        dv2Real = realIdx.map { dv[$0] * dv[$0] }
        (eps, sdOut) = (outlier, sdOutlier)
        dirs = Int(constants["DIRS"]!)
        let walk = constants["AXIS_WALK"]!, bin = 2 * Double.pi / Double(dirs)
        mix = walk * walk / (2 * bin * bin)
        n0 = [Double](repeating: 0, count: dirs)
        n1 = n0
        p = [Double](repeating: 1 / Double(dirs), count: dirs)
        up = first / simd_length(first)
        var e = simd_cross(up, SIMD3(1, 0, 0))
        if simd_length(e) < 0.1 { e = simd_cross(up, SIMD3(0, 1, 0)) }
        e1 = e / simd_length(e)
        e2 = simd_cross(up, e1)
        let s = constants["ZERO_START_SD"]!
        P = simd_double2x2(diagonal: SIMD2(s * s, s * s))
        directions()
    }

    private mutating func directions() {
        for k in 0..<dirs {
            let ang = 2 * Double.pi * Double(k) / Double(dirs) + turned
            n0[k] = cos(ang)
            n1[k] = sin(ang)
        }
    }

    /// The mean of the reading's direction for a train speeding up, over the belief.
    private var mean: SIMD2<Double> {
        var m = SIMD2<Double>()
        for k in 0..<dirs { m += p[k] * SIMD2(n0[k], n1[k]) }
        return m
    }

    /// The direction believed (on the basis the readings are taken on), and whether it
    /// counts as known.
    var u: (u: SIMD2<Double>, known: Bool) {
        let m = mean, r = simd_length(m)
        return (-m / max(r, 1e-9), r > c["KNOWN"]!)
    }

    /// The belief for showing (AccelDial). attitude: the phone's in the gyro frame at
    /// `time`, seconds into the recording.
    func dial(attitude: Quat, time: Double) -> AccelDial {
        var out = AccelDial(belief: p, turned: turned, e1: e1, e2: e2, down: up, g: g, reading: y,
                            zero: SIMD3(P[0, 0], P[1, 0], P[1, 1]), attitude: attitude, time: time)
        if axis > c["KNOWN"]! {
            var (a, b) = (0.0, 0.0)
            for k in 0..<dirs {
                a += p[k] * (n0[k] * n0[k] - n1[k] * n1[k])
                b += p[k] * 2 * n0[k] * n1[k]
            }
            let half = atan2(b, a) / 2
            out.axis = SIMD2(cos(half), sin(half))
        }
        let mu = mean, r = simd_length(mu)
        if r > c["KNOWN"]! { out.forward = mu / r }
        return out
    }

    /// How well the axis is known, whichever end is the front: the resultant length of
    /// the belief over twice the angle.
    private var axis: Double {
        var a = 0.0, b = 0.0
        for k in 0..<dirs {
            a += p[k] * (n0[k] * n0[k] - n1[k] * n1[k])
            b += p[k] * 2 * n0[k] * n1[k]
        }
        return hypot(a, b)
    }

    /// Give up this share of what is believed of u.
    mutating func forget(_ share: Double) {
        let s = min(max(share, 0), 1)
        for k in 0..<dirs { p[k] = (1 - s) * p[k] + s / Double(dirs) }
    }

    /// inv(P + v I) and log det(P + v I).
    private func inverse(_ v: Double) -> (inv: simd_double2x2, logDet: Double) {
        let a = P[0, 0] + v, b = P[1, 0], d = P[1, 1] + v
        let det = a * d - b * b
        return (simd_double2x2(rows: [SIMD2(d / det, -b / det), SIMD2(-b / det, a / det)]), log(det))
    }

    /// log N(y - dv n; 0, P + v I) up to a constant, [direction * D + speed change], for
    /// the speed changes given; with what the zero's update needs.
    private func logGauss(_ v: Double, _ y: SIMD2<Double>, _ dv: [Double], _ dv2: [Double])
        -> (log: [Double], inv: simd_double2x2, ny: [Double], nn: [Double]) {
        let (inv, logDet) = inverse(v)
        let iy = inv * y
        let yiy = simd_dot(y, iy)
        let D = dv.count
        var out = [Double](repeating: 0, count: dirs * D)
        var ny = [Double](repeating: 0, count: dirs), nn = ny
        let (i00, i01, i11) = (inv[0, 0], inv[1, 0], inv[1, 1])
        for k in 0..<dirs {
            ny[k] = n0[k] * iy.x + n1[k] * iy.y
            nn[k] = i00 * n0[k] * n0[k] + 2 * i01 * n0[k] * n1[k] + i11 * n1[k] * n1[k]
            for d in 0..<D { out[k * D + d] = -0.5 * (yiy - 2 * ny[k] * dv[d] + nn[k] * dv2[d]) - 0.5 * logDet }
        }
        return (out, inv, ny, nn)
    }

    private func logGaussZero(_ v: Double, _ y: SIMD2<Double>) -> (log: Double, inv: simd_double2x2) {
        let (inv, logDet) = inverse(v)
        return (-0.5 * simd_dot(y, inv * y) - 0.5 * logDet, inv)
    }

    /// One step of the model, t -> t + 1. acc: the reading (g), averaged over the two
    /// seconds; turning: the larger of their turning rates (rad/s rms); turn: the net angle
    /// the phone turned by (rad); v: the speed believed at t; w: how likely each speed
    /// change of a moving train is from everything but this reading; wStill: how likely
    /// that the train stands through the step with its doors open; wNone: that nothing is
    /// known of the speed change. dq: with the phone resting, how its attitude in the frame
    /// turned over the step; nil otherwise. allDv: false when the speed changes no train
    /// makes have no weight this step (no re-anchor).
    /// Returns the reading's likelihood under each speed change (any scale).
    mutating func step(acc: SIMD3<Double>, turning: Double, turn: Double, v: Double, w: [Double], wStill: Double,
                       wNone: Double, dq: Quat?, allDv: Bool) -> [Double] {
        var y = SIMD2(g * simd_dot(acc, e1), g * simd_dot(acc, e2))
        self.y = y
        // the curve: how far u turns over this step, and with a resting phone the sideways
        // acceleration that goes with it, taken out
        let m = mean, r = simd_length(m)
        let across = SIMD2(-m.y, m.x) / max(r, 1e-9)
        let maxTurn = c["CROSS_MAX_TURN"]!
        var turnU = 0.0
        var other: [Bool]?
        if let dq {
            let then = quatRotate(dq, e1)
            turnU = atan2(simd_dot(then, e2), simd_dot(then, e1))
            if r > c["KNOWN"]!, abs(turnU) < maxTurn { y -= (v * turnU) * across }
        } else if v > c["CROSS_MIN_V"]!, r > c["SIGN_SURE"]!, axis > c["KNOWN"]! {
            // the likelier end of the axis; the other turns the other way (below)
            turnU = max(-maxTurn, min(maxTurn, simd_dot(y, across) / v))
            other = (0..<dirs).map { n0[$0] * m.x + n1[$0] * m.y < 0 }
        }

        let (dvUse, dv2Use) = allDv ? (dv, dv2) : (dvReal, dv2Real)
        let D = dvUse.count
        let sd = c["ACCEL_SD"]!, perRad = c["ACCEL_SD_PER_RAD_S"]!, zeroPerRad = c["ZERO_SD_PER_RAD_S"]!, zeroDv = c["ZERO_DV_SD"]!
        let logl = logGauss(sd * sd + (perRad * turning) * (perRad * turning), y, dvUse, dv2Use).log
        let logo = logGaussZero(sdOut * sdOut, y).log
        var top = max(logl.max()!, logo)
        let lo = exp(logo - top)
        var fUse = [Double](repeating: 0, count: D)
        for k in 0..<dirs where p[k] > 0 {
            for d in 0..<D { fUse[d] += p[k] * exp(logl[k * D + d] - top) }
        }
        for d in 0..<D { fUse[d] = (1 - eps) * fUse[d] + eps * lo }
        var factor = fUse
        if !allDv {
            factor = [Double](repeating: eps * lo, count: dv.count)
            for (i, d) in realIdx.enumerated() { factor[d] = fUse[i] }
        }

        // for u and b the reading is taken as looser than that: the model's speed changes
        // of one second are themselves rough
        let varC = sd * sd + (zeroPerRad * turning) * (zeroPerRad * turning) + zeroDv * zeroDv
        let (logc, inv, ny, nn) = logGauss(varC, y, dvUse, dv2Use)
        // ... except for a train that stands with its doors open: no speed change, exactly,
        // so the reading is the zero. This is what pins the zero at every stop
        let (logs, invS) = logGaussZero(sd * sd + (zeroPerRad * turning) * (zeroPerRad * turning), y)
        var logcMax = logc.max()!
        if !allDv, (0..<dirs).contains(where: { abs(ny[$0] / nn[$0]) > c["MAX_DV"]! }) {
            // a speed change no train makes would fit best: keep wNone on the scale of the whole grid
            logcMax = logGauss(varC, y, dv, dv2).log.max()!
        }
        top = max(logcMax, logo, logs)
        var joint = [Double](repeating: 0, count: dirs * D)
        var total = 0.0, wSum = 0.0
        for x in w { wSum += x }
        for k in 0..<dirs {
            for d in 0..<D {
                let x = (1 - eps) * p[k] * (allDv ? w[d] : w[realIdx[d]]) * exp(logc[k * D + d] - top)
                joint[k * D + d] = x
                total += x
            }
        }
        var still = (1 - eps) * wStill * exp(logs - top)
        var out = eps * exp(logo - top) * (wSum + wStill)
        let Z = total + still + out + wNone  // (nothing known: fits as well as the best)
        if Z.isFinite, Z > 0 {
            still /= Z
            out /= Z
            // a speed change no train makes says nothing of u or b
            var w0 = [Double](repeating: 0, count: dirs), w1 = w0, w2 = w0
            var rSum = 0.0
            for k in 0..<dirs {
                if allDv {
                    for d in realIdx {
                        let x = joint[k * D + d] / Z
                        w0[k] += x; w1[k] += x * dv[d]; w2[k] += x * dv2[d]
                    }
                } else {
                    for d in 0..<D {
                        let x = joint[k * D + d] / Z
                        w0[k] += x; w1[k] += x * dvReal[d]; w2[k] += x * dv2Real[d]
                    }
                }
                rSum += w0[k]
            }
            let rest = 1 - rSum
            var pSum = 0.0
            for k in 0..<dirs { p[k] = w0[k] + p[k] * rest; pSum += p[k] }
            for k in 0..<dirs { p[k] /= pSum }
            forget(c["AXIS_RESET"]! * out)
            // the zero: each (direction, speed change)'s Kalman update, weighed, as one Gaussian
            let K = P * inv, Ks = P * invS
            let ksY = Ks * y
            var mN = SIMD2<Double>()
            var nwn = simd_double2x2()
            for k in 0..<dirs {
                let nk = SIMD2(n0[k], n1[k])
                mN += w1[k] * nk
                nwn += simd_double2x2(rows: [w2[k] * nk.x * nk, w2[k] * nk.y * nk])
            }
            let shift = K * (rSum * y - mN) + still * ksY
            let ym = outer(y, mN)
            let ee = rSum * outer(y, y) - ym - ym.transpose + nwn
            let second = K * ee * K.transpose + still * outer(ksY, ksY)
            var next = rSum * (P - K * P) + still * (P - Ks * P) + (rest - still) * P + second - outer(shift, shift)
            next = 0.5 * (next + next.transpose)
            P = next
            // ... kept by tilting the vertical, and carrying the basis along
            let tilted = up + (shift.x * e1 + shift.y * e2) / g
            up = tilted / simd_length(tilted)
            let flat = e1 - simd_dot(e1, up) * up
            e1 = flat / simd_length(flat)
            e2 = simd_cross(up, e1)
        }
        let zw = c["ZERO_WALK"]!, zwr = c["ZERO_WALK_PER_RAD"]! * turn
        let walk = zw * zw + zwr * zwr
        P = P + simd_double2x2(diagonal: SIMD2(walk, walk))
        var q = p
        for k in 0..<dirs { q[k] = (1 - 2 * mix) * p[k] + mix * (p[(k + dirs - 1) % dirs] + p[(k + 1) % dirs]) }
        let forget = c["SIGN_FORGET"]!
        for k in 0..<dirs { p[k] = (1 - forget) * q[k] + forget * q[(k + dirs / 2) % dirs] }
        if turnU != 0 {
            if let other {
                // the end of the axis taken for the back turns the other way
                let bins = -2 * turnU / (2 * Double.pi / Double(dirs))
                let k = Int(bins.rounded(.down)), frac = bins - bins.rounded(.down)
                let moved = (0..<dirs).map { other[$0] ? p[$0] : 0 }
                func at(_ i: Int) -> Double { moved[((i % dirs) + dirs) % dirs] }
                for i in 0..<dirs { p[i] = (other[i] ? 0 : p[i]) + (1 - frac) * at(i - k) + frac * at(i - k - 1) }
            }
            turned += turnU
            directions()
        }
        return factor
    }

    private func outer(_ a: SIMD2<Double>, _ b: SIMD2<Double>) -> simd_double2x2 {
        simd_double2x2(rows: [a.x * b, a.y * b])
    }
}
