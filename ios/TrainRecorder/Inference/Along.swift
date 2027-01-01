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
func single(_ m: simd_double3x3) -> simd_double3x3 {
    simd_double3x3(columns: (single(m.columns.0), single(m.columns.1), single(m.columns.2)))
}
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
    /// the basis), per k: all in one direction once the train's heading is believed, in two
    /// opposite ones while only its axis is, else the same in every direction.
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

/// The constants of model/along.py, out of model.json once.
struct AlongConstants {
    let g: Double
    let accelSd: Double, accelSdPerRad: Double  // m/s^2; and per rad/s of turning
    let zeroWalk: Double, zeroWalkHeld: Double, zeroWalkPerRad: Double, zeroSdPerRad: Double, zeroStartSd: Double
    let maxDv: Double, maxBrakeDv: Double, ringMaxBrakeDv: Double
    let holdAnchorSd: Double, holdAnchorMinS: Int, holdAnchorTrimS: Int
    let holdSwayMaxDbRest: Double, holdSwayMaxDbHeld: Double
    let calmTurning: Double, fastV: Double
    let ringDirs: Int
    let crossMinV: Double, crossMaxTurn: Double

    init(_ c: [String: Double]) {
        g = c["G"]!
        (accelSd, accelSdPerRad) = (c["ACCEL_SD"]!, c["ACCEL_SD_PER_RAD_S"]!)
        (zeroWalk, zeroWalkHeld, zeroWalkPerRad) = (c["ZERO_WALK"]!, c["ZERO_WALK_HELD"]!, c["ZERO_WALK_PER_RAD"]!)
        (zeroSdPerRad, zeroStartSd) = (c["ZERO_SD_PER_RAD_S"]!, c["ZERO_START_SD"]!)
        (maxDv, maxBrakeDv, ringMaxBrakeDv) = (c["MAX_DV"]!, c["MAX_BRAKE_DV"]!, c["RING_MAX_BRAKE_DV"]!)
        (holdAnchorSd, holdAnchorMinS, holdAnchorTrimS) = (c["HOLD_ANCHOR_SD"]!, Int(c["HOLD_ANCHOR_MIN_S"]!), Int(c["HOLD_ANCHOR_TRIM_S"]!))
        (holdSwayMaxDbRest, holdSwayMaxDbHeld) = (c["HOLD_SWAY_MAX_DB_REST"]!, c["HOLD_SWAY_MAX_DB_HELD"]!)
        (calmTurning, fastV) = (c["CALM_TURNING"]!, c["FAST_V"]!)
        ringDirs = Int(c["RING_DIRS"]!)
        (crossMinV, crossMaxTurn) = (c["CROSS_MIN_V"]!, c["CROSS_MAX_TURN"]!)
    }
}

/// One second as the tracker and the re-projection read it.
struct AlongSecond {
    var acc: SIMD3<Double>  // mean specific force in the gyro frame, g
    var liveQ: Quat  // the phone's attitude in it at the second's middle
    var liveOK: Bool  // whether that frame can be used yet
    var sway: simd_double3x3  // the carbody's sway in it (Frame.swayCov)
    var turning: Double  // rad/s rms
    var phone: Int, phoneBefore: Int  // resting, held, handled: this second and the one before
    var turnedBy: Quat?  // how the attitude turned from the second before to this one; nil in the first
    // door chimes: a strong one for this second and the one before
    var opening: Bool, closing: Bool
}

private func square(_ x: Double) -> Double { x * x }
private func clamp(_ x: Double, _ limit: Double) -> Double { min(max(x, -limit), limit) }
private func rotated(_ v: SIMD2<Double>, _ a: Double) -> SIMD2<Double> {
    let (c, s) = (cos(a), sin(a))
    return SIMD2(c * v.x - s * v.y, s * v.x + c * v.y)
}

/// The train's along-track acceleration out of the phone's accelerometer in the gyro frame,
/// whatever the phone is doing: model/along.py's `Live`, step for step.
///
/// Each second the phone reads gravity, less the train's acceleration along its heading u,
/// plus noise. Neither gravity nor u is known beforehand:
///  - gravity is pinned while the train certainly stands (at a door chime), and followed
///    in between: across the track where that is straight, and along it
///    by the bounds of what speed a train can have and on fast cruises (`cruise`);
///  - u's axis comes from how the carbody sways (across the track),
///    turned along curves with a resting phone's gyro; which end is forward, from pulling
///    away from a stop and braking into one.
/// Until both are known the reading still says how much the speed changes, not which way
/// (the ring of directions). The reasons for each rule are in model/along.py and
/// model/README.md; the numbers without a name here have none there.
///
/// A value: copying it copies the belief (the engine steps a copy through the seconds
/// whose measurements aren't all in yet).
struct AlongLive {
    private let c: AlongConstants
    private let dv: [Double]  // the distinct speed changes of a step, m/s^2
    private let realIdx: [Int]  // those a train can make (-MAX_BRAKE_DV <= dv <= MAX_DV)
    private let ringIdx: [Int]  // pre-lock 2-D ring (-RING_MAX_BRAKE_DV <= dv <= MAX_DV)
    private let eps: Double, outVar: Double  // share and variance of readings that say nothing
    private let ring: [SIMD2<Double>]

    // gravity (g), its variance along and across the track ((m/s^2)^2), and the horizontal basis about it
    private(set) var gHat: SIMD3<Double>
    private var pinned = false
    private(set) var P: Double
    private var pLat: Double
    private var e1: SIMD3<Double>, e2: SIMD3<Double>
    // the axis: the sway's direction as a doubled angle, accumulated, and its weight
    private var nem = SIMD2<Double>(), nemW = 0.0
    private var axis: SIMD2<Double>?
    private var sign = 0.0  // > 0: forward is along `axis`
    private var early = SIMD2<Double>()  // forward, from departures and braking
    // stops
    private var inStop = false
    private var sinceStop = 999, burstS = 0, burstRun = 0
    private var fastSinceStop = false, seenFirstStop = false
    private(set) var chimeStops = 0
    private var stopSum = SIMD3<Double>(), stopCount = 0  // the calm readings of this stop
    private var recent: [SIMD3<Double>] = []  // the latest calm readings since the last one
    private var lastStop: (g: SIMD3<Double>, t: Int)?
    private var legTurn = 0.0
    private var drift = SIMD3<Double>()  // g per second, stop to stop, of a held phone
    private var vImu = 0.0  // the readings' sum since the last stop, m/s

    /// The latest step: its reading on the basis, m/s^2, about the gravity believed, ...
    private(set) var y = SIMD2<Double>()
    /// ... along the heading, ...
    private(set) var reading = 0.0
    /// ... whether the heading and gravity were both known, and whether the train stood at a chime.
    private(set) var locked = false, isStop = false
    private var heading: SIMD2<Double>?  // the train's, on the basis; nil: not known
    /// The heading as a unit vector in the gyro frame, nil while not known.
    private(set) var uFrame: SIMD3<Double>?

    /// dv: the distinct speed changes of a step. first: the first second's reading (g, in
    /// the gyro frame).
    init(constants: AlongConstants, outlier: Double, sdOutlier: Double, dv: [Double], first: SIMD3<Double>) {
        c = constants
        self.dv = dv
        realIdx = dv.indices.filter { dv[$0] >= -constants.maxBrakeDv && dv[$0] <= constants.maxDv }
        ringIdx = dv.indices.filter { dv[$0] >= -constants.ringMaxBrakeDv && dv[$0] <= constants.maxDv }
        (eps, outVar) = (outlier, sdOutlier * sdOutlier)
        ring = (0..<constants.ringDirs).map {
            let a = 2 * Double.pi * Double($0) / Double(constants.ringDirs)
            return SIMD2(cos(a), sin(a))
        }
        gHat = first
        P = square(constants.zeroStartSd)
        pLat = P
        (_, e1, e2) = Self.basis(first, along: nil)
    }

    /// (up, e1, e2) about `g`: e1 as near `along` as it can be.
    private static func basis(_ g: SIMD3<Double>, along: SIMD3<Double>?) -> (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>) {
        let up = g / max(simd_length(g), 1e-12)
        if let along {
            let e = along - simd_dot(along, up) * up, l = simd_length(e)
            if l > 0.1 { return (up, e / l, simd_cross(up, e / l)) }
        }
        var e = simd_cross(up, SIMD3(1, 0, 0))
        if simd_length(e) < 0.1 { e = simd_cross(up, SIMD3(0, 1, 0)) }
        e /= simd_length(e)
        return (up, e, simd_cross(up, e))
    }

    private func onBasis(_ v: SIMD3<Double>) -> SIMD2<Double> { SIMD2(simd_dot(v, e1), simd_dot(v, e2)) }
    private func inFrame(_ v: SIMD2<Double>) -> SIMD3<Double> { v.x * e1 + v.y * e2 }

    /// The heading on the basis (as model/along.py's `u` has it: x while not known).
    var u: SIMD2<Double> { heading ?? SIMD2(1, 0) }

    /// The track's axis from the sway alone, either way round, in the gyro frame.
    var axisFrame: SIMD3<Double>? { axis.map(inFrame) }

    /// Forget the axis and the heading from before boarding; gravity stays.
    mutating func resetForBoarding() {
        seenFirstStop = true
        (nem, nemW, axis, sign, early) = (SIMD2(), 0, nil, 0, SIMD2())
        (vImu, burstS, burstRun, fastSinceStop, legTurn) = (0, 0, 0, false, 0)
    }

    /// One step of the model, t -> t + 1, out of second `now` into `next`. seenDoor: the
    /// filter has been sure of a door cycle by t; v, pMoving: the filter's belief at t; allDv: false when
    /// the speed changes no train makes have no weight this step (no re-anchor).
    /// Returns the reading's likelihood under each speed change (any scale), and the
    /// acceleration across the track (m/s^2) where it can be trusted.
    mutating func step(_ t: Int, _ now: AlongSecond, _ next: AlongSecond, seenDoor: Bool, v: Double,
                       pMoving: Double, allDv: Bool) -> (factor: [Double], across: Double?) {
        let accMid = (now.acc + next.acc) * 0.5, turning = max(now.turning, next.turning)
        let turn = turnBetween(now.liveQ, next.liveQ), phone = now.phone, resting = phone == 0
        if seenDoor, !seenFirstStop { resetForBoarding() }

        let stop = now.opening || now.closing  // the train stands at a door chime

        // 1. turn what is known of the heading along the curve, with a resting phone's gyro
        var turnU = 0.0
        if let dq = now.turnedBy, resting, now.phoneBefore == 0 {
            let then = quatRotate(dq, e1), a = atan2(simd_dot(then, e2), simd_dot(then, e1))
            if abs(a) < c.crossMaxTurn { turnU = a }
        }
        if turnU != 0 {
            nem = rotated(nem, 2 * turnU)
            axis = axis.map { rotated($0, turnU) }
            early = rotated(early, turnU)
        }
        let calm = turning < c.calmTurning
        if !resting, pinned, !stop { gHat += drift }

        // 2. gravity: pinned at a stop; before the first chime, followed on the platform
        if stop {
            if !inStop {
                inStop = true
                (stopSum, stopCount) = (SIMD3(), 0)
                if !seenFirstStop { resetForBoarding() }
                chimeStops += 1
            }
            let r = square(resting ? 0.03 : 0.07) + square(c.zeroSdPerRad * turning), k = P / (P + r)
            if calm {
                stopSum += now.acc
                stopCount += 1
                if stopCount <= 5 {
                    gHat = stopSum / Double(stopCount)
                    P = max(r / Double(stopCount), square(0.015))
                } else {
                    gHat = 0.8 * gHat + 0.2 * now.acc
                    P = max((1 - k) * P, square(0.015))
                }
                pinned = true
                legTurn = 0
                // braking into a stop points forward
                if stopCount == 3, recent.count >= 5 {
                    let before = recent.suffix(10).dropLast()
                    let b = onBasis((before.reduce(SIMD3(), +) / Double(before.count) - gHat) * c.g)
                    if simd_length(b) > 0.2 {
                        early = resting && simd_dot(early, b) < 0 ? 2 * b : early + b
                        if let axis { sign += (resting ? 5 : 3) * simd_dot(b, axis) }
                    }
                }
            } else {
                gHat += k * (now.acc - gHat)
                P = max((1 - k) * P, square(0.08))
            }
            pLat = P
            (vImu, sinceStop, burstS, burstRun, fastSinceStop) = (0, 0, 0, 0, false)
        } else {
            if inStop {
                inStop = false
                if stopCount >= 3 {
                    let g = stopSum / Double(stopCount)
                    if let last = lastStop, t - last.t >= 40, legTurn < 4 {
                        let rate = (g - last.g) / Double(t - last.t)
                        if simd_length(rate) * c.g < 0.006, !resting { drift = 0.65 * drift + 0.35 * rate }
                    }
                    lastStop = (g, t)
                    legTurn = 0
                }
                recent = []
            }
            if !seenFirstStop {
                let r = square(0.22) + square(c.zeroSdPerRad * turning), k = P / (P + r)
                gHat += k * (now.acc - gHat)
                P = max((1 - k) * P, square(calm ? 0.14 : 0.18))
                pLat = P
            }
            sinceStop += 1
            legTurn += turn
            if calm {
                recent.append(now.acc)
                if recent.count > 15 { recent.removeFirst() }
            }
        }
        (_, e1, e2) = Self.basis(gHat, along: e1)
        let hNow = onBasis((now.acc - gHat) * c.g), h = onBasis((accMid - gHat) * c.g)

        // 3. the axis from the sway, and which end is forward from pulling away
        var swaying = false, burstStarts = false
        if seenFirstStop, !stop, calm {
            func onto(_ m: simd_double3x3) -> (xx: Double, xy: Double, yy: Double) {
                let (a, b) = (m * e1, m * e2)
                return (simd_dot(e1, a), simd_dot(e1, b), simd_dot(e2, b))
            }
            let a = onto(now.sway), ta = a.xx + a.yy
            swaying = max(ta, 0).squareRoot() > (resting ? 0.015 : 0.035)
            if swaying, pMoving > 0.5, v >= 5, sinceStop > 6 {
                let decay = resting ? 0.996 : 0.985
                nem *= decay
                nemW *= decay
                if burstS == 0 || burstS > 8 {  // (sway is across the track)
                    let weight = resting ? 1 : 0.7
                    nem += weight * SIMD2(-(a.xx - a.yy), -2 * a.xy) / ta
                    nemW += weight
                }
            }
            if nemW > 4, simd_length(nem) / nemW > (axis != nil ? 0.08 : 0.15) {
                let half = 0.5 * atan2(nem.y, nem.x)
                var to = SIMD2(cos(half), sin(half))
                if let axis {
                    if simd_dot(to, axis) < 0 { to = -to }
                } else {
                    if simd_length(early) > 0.3, simd_dot(to, early) < 0 { to = -to }
                    if simd_length(early) > 0.3 { sign += simd_dot(to, early) }
                }
                axis = to
            }
            if v >= c.fastV { fastSinceStop = true }

            // accelerating away from a freshly pinned stop: the reading points backwards
            let sd = P.squareRoot()
            if pinned, P < square(0.06), legTurn < 0.4, phone <= 1, turning < 0.15, pMoving > 0.10, !fastSinceStop,
               (1...90).contains(sinceStop), burstS <= 12 {
                let size = simd_length(hNow)
                var counts = false
                if burstS > 0 {
                    counts = size > max(0.25, 2.2 * sd)
                } else if size > max(0.35, 3 * sd) {
                    burstRun += 1
                    if burstRun >= 2 { (burstS, burstStarts, counts) = (1, true, true) }
                } else {
                    burstRun = 0
                }
                if counts {
                    let weight = resting ? 1 : 0.6
                    early -= weight * hNow
                    if let axis { sign -= weight * simd_dot(hNow, axis) }
                }
            }
        }
        if !stop, burstS > 0, !burstStarts { burstS += 1 }  // (its seconds count on, calm or not)
        if !resting, !stop, pMoving > 0.5 {
            early *= 0.992
            sign *= 0.998
        }
        var earlySize = simd_length(early)
        if earlySize > 6 {
            early *= 6 / earlySize
            earlySize = 6
        }
        sign = clamp(sign, 6)

        // 4. the heading: the axis with its sign, and the departures and braking themselves
        let hasG = pinned || (P < square(0.25) && chimeStops >= 1)
        heading = nil
        if let axis, abs(sign) > 0.3 {
            let signed = sign > 0 ? axis : -axis
            if earlySize > 0.5, simd_dot(early, signed) > 0 {
                let blend = nemW * (resting ? 1 : 0.08) * signed + early
                heading = blend / max(simd_length(blend), 1e-9)
            } else {
                heading = signed
            }
        } else if earlySize > 0.5 {
            heading = early / earlySize
        }
        let known = heading != nil, u = self.u
        locked = known && hasG
        if !(stop && calm) {
            let walk = square(resting ? c.zeroWalk : c.zeroWalkHeld) + square(c.zeroWalkPerRad * turn)
            P = min(P + walk, square(c.zeroStartSd))
            pLat = min(pLat + walk, square(c.zeroStartSd))
        }
        let along = -simd_dot(h, u), left = SIMD2(-u.y, u.x), side = simd_dot(h, left)
        let u3 = inFrame(u)
        let across: Double? = locked && pLat < square(0.25) ? side : nil

        // 5. gravity across the track, where that is straight
        if known, !stop, turning < 0.40, abs(turnU) < 0.003 {
            let k = pLat / (pLat + square(0.32) + square(c.zeroSdPerRad * turning))
            gHat += k * clamp(side, 0.4) / c.g * inFrame(left)
            if abs(side) <= 0.4 { pLat = max((1 - k) * pLat, square(0.03)) }
        }
        // 6. ... and along it, once the readings add up to a speed no train has
        if locked, !stop {
            vImu += along
            let under = min(vImu + (swaying ? 4 : 8), 0), excess = vImu > 44 ? vImu - 44 : under
            if excess != 0 {
                P = max(P, square(0.35))
                gHat -= clamp(0.015 * excess, 0.08) / c.g * u3
                vImu -= 0.05 * excess
            }
        }

        // 7. how likely the reading is under each speed change
        let noise = square(c.accelSd) + square(c.accelSdPerRad * turning), iso = 0.5 * (P + pLat)
        var log1: [Double]  // per speed change (known), or per direction and speed change
        let use = allDv ? Array(dv.indices) : (locked ? realIdx : ringIdx)
        let hh = simd_dot(h, h)
        if locked {
            let va = noise + P
            log1 = use.map { -0.5 * square(along - dv[$0]) / va - 0.5 * log(va) }
        } else {
            let variance = noise + iso
            log1 = []
            log1.reserveCapacity(ring.count * use.count)
            for n in ring {
                let hn = simd_dot(n, h)
                for d in use { log1.append(-0.5 * (hh - 2 * hn * dv[d] + dv[d] * dv[d]) / variance - log(variance)) }
            }
        }
        let vo = iso + outVar, logOut = locked ? -0.5 * along * along / vo - 0.5 * log(vo) : -0.5 * hh / vo - log(vo)
        let top = max(log1.max()!, logOut), out = eps * exp(logOut - top)
        var factor = [Double](repeating: out, count: dv.count)
        let share = (1 - eps) / Double(log1.count / use.count)
        for (i, x) in log1.enumerated() { factor[use[i % use.count]] += share * exp(x - top) }

        (y, reading, isStop) = (h, along, stop)
        uFrame = known ? u3 : nil
        return (factor, across)
    }

    /// Gravity along the track on a fast cruise, after the step (model/along.py,
    /// update_cruise): where the filter with the acceleration (`alpha`, the belief stepped
    /// from) and one step of it without (`plain`) are both sure, and the emissions `b` have a
    /// clear peak near that speed, the reading must be the speed change the rest shows.
    mutating func cruise(alpha: [Double], plain: [Double], b: [Double], turning: Double, speeds: [Double], standing: Int) {
        guard !isStop, locked, turning < c.calmTurning, let u3 = uFrame else { return }
        func sure(_ p: [Double]) -> Double? {
            var (fast, m, m2) = (0.0, 0.0, 0.0)
            for k in p.indices {
                if speeds[k] >= c.fastV { fast += p[k] }
                m += p[k] * speeds[k]
                m2 += p[k] * speeds[k] * speeds[k]
            }
            return fast >= 0.9 && max(m2 - m * m, 0).squareRoot() <= 2 ? m : nil
        }
        guard let v = sure(alpha), let vPlain = sure(plain), abs(vPlain - v) <= c.maxDv else { return }
        let moving = b[standing...], sorted = moving.sorted(), n = sorted.count
        guard let peak = sorted.last, peak > 0 else { return }
        let median = n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2
        guard peak >= 3 * median, abs(speeds[moving.firstIndex(of: peak)!] - v) <= 3 else { return }
        let error = vPlain - v - reading
        let k = P / (P + square(0.22) + square(c.zeroSdPerRad * turning))
        gHat += k * clamp(error, 0.6) / c.g * u3
        if abs(error) <= 0.6 {
            P = max((1 - k) * P, square(0.03))
            pinned = true
            if P < square(0.25) { vImu = 0.9 * vImu + 0.1 * vPlain }
        }
    }

    /// The belief for showing (AccelDial). attitude: the phone's in the gyro frame at
    /// `time`, seconds into the recording.
    func dial(attitude: Quat, time: Double) -> AccelDial {
        // the basis about gravity as it is now, after the step's own corrections
        let (up, e1, e2) = Self.basis(gHat, along: self.e1)
        let n = c.ringDirs
        // the reading for a train speeding up is backwards
        let back = heading.map { -$0 } ?? axis
        var belief = [Double](repeating: back == nil ? 1 / Double(n) : 0, count: n)
        if heading != nil { belief[0] = 1 } else if axis != nil { (belief[0], belief[n / 2]) = (0.5, 0.5) }
        var zero = SIMD3(P, 0, P)
        if let back {  // P along the track, pLat across it
            zero = SIMD3(P * back.x * back.x + pLat * back.y * back.y, (P - pLat) * back.x * back.y,
                         P * back.y * back.y + pLat * back.x * back.x)
        }
        return AccelDial(belief: belief, turned: back.map { atan2($0.y, $0.x) } ?? 0, e1: e1, e2: e2, down: up, g: c.g, reading: y,
                         zero: zero, axis: back, forward: heading.map { -$0 }, attitude: attitude, time: time)
    }
}

/// The re-projection at a stop (model/infer.py, _run_pending_reproj): the ride so far, read
/// again with the heading and gravity as they are known by now.
enum AlongPrefix {
    /// Total 0.5-1.5 Hz acceleration power in dB of (m/s^2)^2 from `swayCov` (features/frames.py, sway_db).
    static func swayDb(_ cov: simd_double3x3) -> Double {
        let tr = max(cov[0, 0] + cov[1, 1] + cov[2, 2], 1e-12)
        return Double(Float(10 * log10(tr)))
    }

    /// Posterior (mean, variance) of a random walk (steps of variance q[t], from 0 with variance 1)
    /// given y[t] = it + noise of variance r[t]: Kalman filter, then Rauch-Tung-Striebel.
    static func smoothWalkVar(_ y: [Double], _ r: [Double], _ q: [Double]) -> (mean: [Double], variance: [Double]) {
        let T = y.count
        guard T > 0 else { return ([], []) }
        var m = [Double](repeating: 0, count: T), p = m, mPred = m, pPred = m
        var mean = 0.0, variance = 1.0
        for t in 0..<T {
            (mPred[t], pPred[t]) = (mean, variance)
            let k = variance / (variance + r[t])
            mean += k * (y[t] - mean)
            variance *= 1 - k
            (m[t], p[t]) = (mean, variance)
            variance += q[t]
        }
        var ps = p
        for t in stride(from: T - 2, through: 0, by: -1) {
            let c = pPred[t + 1] > 0 ? p[t] / pPred[t + 1] : 0
            m[t] += c * (m[t + 1] - mPred[t + 1])
            ps[t] = max(p[t] + c * c * (ps[t + 1] - pPred[t + 1]), 0)
        }
        return (m, ps)
    }

    static func smoothWalk(_ y: [Double], _ r: [Double], _ q: [Double]) -> [Double] {
        smoothWalkVar(y, r, q).mean
    }

    /// Verified long calm non-chime stands safe to anchor gravity/drift on (model/along.py, still_hold_mask).
    static func stillHoldMask(_ c: AlongConstants, _ s: [AlongSecond], isStop: [Bool],
                              pStopped: [Double], v: [Double], vSd: [Double]) -> [Bool] {
        let L = s.count
        var cand = [Bool](repeating: false, count: L)
        for t in 0..<L {
            let maxDb = s[t].phone == 0 ? c.holdSwayMaxDbRest : c.holdSwayMaxDbHeld
            cand[t] = !isStop[t] && pStopped[t] > 0.9 && v[t] < 0.25 && vSd[t] < 0.5
                && swayDb(s[t].sway) <= maxDb && s[t].phone != 2 && s[t].turning < c.calmTurning && s[t].liveOK
        }
        var out = [Bool](repeating: false, count: L)
        var t = 0
        while t < L {
            guard cand[t] else { t += 1; continue }
            var end = t
            while end < L, cand[end] { end += 1 }
            if end - t >= c.holdAnchorMinS {
                for k in (t + c.holdAnchorTrimS)..<(end - c.holdAnchorTrimS) { out[k] = true }
            }
            t = end
        }
        return out
    }

    /// The headings `u` (one per step), the unknown ones filled from the nearest known one,
    /// first backwards from the first and then forwards, along the curves where the phone
    /// rests. `s`: the seconds, one more than steps. nil: none is known.
    static func fill(_ u: [SIMD3<Double>?], _ s: [AlongSecond]) -> [SIMD3<Double>]? {
        guard let first = u.firstIndex(where: { $0 != nil }) else { return nil }
        var out = u.map { $0 ?? SIMD3() }
        func turned(_ q: Quat, _ v: SIMD3<Double>) -> SIMD3<Double> {
            let r = quatRotate(q, v)
            return r / max(simd_length(r), 1e-9)
        }
        func rests(_ t: Int) -> Bool { s[t].phone == 0 && s[t + 1].phone == 0 }
        for t in stride(from: first - 1, through: 0, by: -1) {
            out[t] = rests(t) ? turned(quatConj(s[t + 1].turnedBy!), out[t + 1]) : out[t + 1]
        }
        for t in (first + 1)..<max(u.count, first + 1) where u[t] == nil {
            out[t] = rests(t - 1) ? turned(s[t].turnedBy!, out[t - 1]) : out[t - 1]
        }
        return out
    }

    struct Smoothed {
        var a: [Double], sd: [Double]  // per step: the acceleration along the track, and how good it is
        var u: [SIMD3<Double>]  // the headings, the right way round
        var across: [Double]
    }

    /// model/along.py, smooth_along on a prefix. s, isStop, v, vSd, pMoving (v >= 3 m/s): per
    /// second; u: per step, one fewer. flipBelow: the headings are turned round if the
    /// readings and the believed speed changes agree by less than this.
    static func smooth(_ c: AlongConstants, _ s: [AlongSecond], isStop: [Bool], stillHold: [Bool],
                       u: [SIMD3<Double>], v: [Double], vSd: [Double], pMoving: [Double], flipBelow: Double) -> Smoothed {
        let L = s.count, M = u.count
        let calmStop = (0..<L).map { isStop[$0] && s[$0].turning < c.calmTurning && s[$0].liveOK }
        let few = calmStop.filter { $0 }.count < 2
        let turning = (0..<M).map { max(s[$0].turning, s[$0 + 1].turning) }
        let turn = (0..<M).map { turnBetween(s[$0].liveQ, s[$0 + 1].liveQ) }

        // gravity: a random walk pinned at the stops (and verified non-chime holds)
        let rG = (0..<L).map { t -> Double in
            var r: Double
            if few {
                r = isStop[t] && s[t].liveOK ? square(0.07 / c.g) + square(c.zeroSdPerRad * s[t].turning / c.g) : 1e6
            } else {
                r = calmStop[t] ? square(0.03 / c.g) + square(0.2 * s[t].turning / c.g) : 1e6
            }
            if stillHold[t] {
                r = min(r, square(c.holdAnchorSd / c.g) + square(0.2 * s[t].turning / c.g))
            }
            return r
        }
        let qG = [Double](repeating: square(c.zeroWalk / c.g), count: L)
        let g = (0..<3).map { axis in smoothWalk(s.map { $0.acc[axis] }, rG, qG) }
        let h = (0..<M).map { ((s[$0].acc + s[$0 + 1].acc) * 0.5 - SIMD3(g[0][$0], g[1][$0], g[2][$0])) * c.g }

        // which way round
        var u = u
        var a = (0..<M).map { -simd_dot(h[$0], u[$0]) }
        let dv = (0..<M).map { v[$0 + 1] - v[$0] }
        let usable = (0..<M).map { !isStop[$0] && turning[$0] < c.calmTurning && abs(dv[$0]) <= c.maxDv && s[$0].liveOK }
        let telling = (0..<M).filter { usable[$0] && pMoving[$0] > 0.7 }
        if !telling.isEmpty, telling.reduce(0, { $0 + a[$1] * dv[$1] }) < flipBelow {
            u = u.map { -$0 }
            a = a.map { -$0 }
        }

        // what is left of gravity along the track, and across it
        let sure = (0..<M).map { usable[$0] && pMoving[$0] > 0.85 && pMoving[$0 + 1] > 0.85 && vSd[$0] < 2 && vSd[$0 + 1] < 2 }
        let q = turn.map { square(c.zeroWalk) + square(c.zeroWalkPerRad * $0) }
        let loose = turning.map { square(0.25) + square(c.zeroSdPerRad * $0) }
        let (rest, pRes) = smoothWalkVar(
            (0..<M).map { !(calmStop[$0] || stillHold[$0]) && sure[$0] ? a[$0] - dv[$0] : 0 },
            (0..<M).map { calmStop[$0] ? square(0.03) : stillHold[$0] ? square(c.holdAnchorSd) : sure[$0] ? loose[$0] : 1e6 },
            q)
        let side = (0..<M).map { t -> Double in
            let up = SIMD3(g[0][t], g[1][t], g[2][t])
            return simd_dot(h[t], simd_cross(up / max(simd_length(up), 1e-9), u[t]))
        }
        let sideRest = smoothWalk(side, (0..<M).map { (calmStop[$0] || stillHold[$0]) ? square(0.03) : loose[$0] }, q)
        return Smoothed(
            a: zip(a, rest).map { $0 - $1 },
            sd: (0..<M).map { (square(c.accelSd) + square(c.accelSdPerRad * turning[$0]) + pRes[$0]).squareRoot() },
            u: u, across: zip(side, sideRest).map { $0 - $1 })
    }
}
