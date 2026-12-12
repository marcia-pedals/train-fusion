import Foundation
import simd

/// The train's compass heading of travel through the ride so far, for the station layer's
/// compass update: model/stations.py's `_heading_meas(causal=True)`, worked out afresh at
/// each stop from the seconds since the first one.
///
/// The direction of travel is the one the horizontal acceleration (in the gyro frame)
/// follows the believed speed changes along, fitted in a window of a minute around each
/// second (so a curve between two stations gives each its own bearing), with the zero
/// smoothed as a random walk; iOS's attitude turns it into a compass bearing. Seconds are
/// left out where the fit is poor, where the magnetometer's calibration is, and for good
/// once magnetic north has moved too far in the gyro frame within five minutes (north
/// should stay put there however the phone and the train turn).
enum TravelHeading {
    /// What is needed of one second.
    struct Second {
        var accLive: SIMD3<Double>  // mean specific force in the gyro frame, g
        var liveQ: Quat  // the phone's attitude in that frame
        var turning: Double  // rad/s rms
        var attitude: Quat?  // iOS's: phone axes -> world (x magnetic north, y west, z up)
        var magAccuracy: Int?
    }

    /// Degrees true per second of `s` (nan: not known), or nil if there is nothing usable.
    /// `v`: the speed believed in each of those seconds.
    static func measure(_ s: ArraySlice<Second>, v: [Double], model: Model) -> [Double]? {
        let s = Array(s)
        let L = s.count
        let al = model.along, st = model.stations
        guard L >= 15, L == v.count, s.allSatisfy({ $0.attitude != nil }) else { return nil }
        let g = al["G"]!

        // the horizontal acceleration: the reading less its mean over BASE_S around it,
        // across that mean (features/motion.py, horizontal)
        let base = Int(model.motion["BASE_S"]!)
        var cum = [SIMD3<Double>](repeating: SIMD3(), count: L + 1)
        for i in 0..<L { cum[i + 1] = cum[i] + s[i].accLive }
        var e1 = [SIMD3<Double>](repeating: SIMD3(), count: L), e2 = e1
        var h = [SIMD2<Double>](repeating: SIMD2(), count: L)
        var e = SIMD3<Double>()
        for i in 0..<L {
            let lo = i - base / 2, hi = i + base - base / 2 - 1  // (the edges hold the end values)
            var sum = cum[min(hi, L - 1) + 1] - cum[max(lo, 0)]
            if lo < 0 { sum += Double(-lo) * s[0].accLive }
            if hi > L - 1 { sum += Double(hi - (L - 1)) * s[L - 1].accLive }
            let mean = sum / Double(base)
            let up = mean / simd_length(mean)
            if i == 0 {
                e = simd_cross(up, SIMD3(1, 0, 0))
                if simd_length(e) < 0.1 { e = simd_cross(up, SIMD3(0, 1, 0)) }
            }
            e -= simd_dot(e, up) * up
            e /= simd_length(e)
            e1[i] = e
            e2[i] = simd_cross(up, e)
            let d = (s[i].accLive - mean) * g
            h[i] = SIMD2(simd_dot(d, e1[i]), simd_dot(d, e2[i]))
        }

        // per step t -> t + 1 (model/along.py, steps and turned)
        var hs = h, turning = [Double](repeating: 0, count: L), turn = turning, dv = turning
        for t in 0..<(L - 1) {
            hs[t] = (h[t] + h[t + 1]) / 2
            turning[t] = max(s[t].turning, s[t + 1].turning)
            turn[t] = turnBetween(s[t].liveQ, s[t + 1].liveQ)
            dv[t] = v[t + 1] - v[t]
        }
        turning[L - 1] = s[L - 1].turning
        let maxDv = al["MAX_DV"]!
        let sd = turning.map { hypot(al["ACCEL_SD"]!, al["ACCEL_SD_PER_RAD_S"]! * $0) }
        let r = (0..<L).map { t -> Double in
            let a = al["ACCEL_SD"]!, b = al["ZERO_SD_PER_RAD_S"]! * turning[t], c = al["ZERO_DV_SD"]!
            return abs(dv[t]) <= maxDv ? a * a + b * b + c * c : 1e6
        }
        let q = turn.map { al["ZERO_WALK"]! * al["ZERO_WALK"]! + (al["ZERO_WALK_PER_RAD"]! * $0) * (al["ZERO_WALK_PER_RAD"]! * $0) }

        // the direction and the zero, in turn
        var zero: [SIMD2<Double>]?
        var u = [SIMD2<Double>](repeating: SIMD2(), count: L)
        var gain = [Double](repeating: 0, count: L), slopeSd = gain
        for _ in 0..<Int(model.motion["N_REFINE"]!) {
            let fit = localAxis(zero.map { z in (0..<L).map { hs[$0] - z[$0] } } ?? hs, dv, sd, maxDv: maxDv,
                                window: st["HEADING_AXIS_S"]!, step: Int(st["HEADING_AXIS_STEP_S"]!))
            slopeSd = fit.sd
            for t in 0..<L {
                gain[t] = simd_length(fit.slope[t])
                u[t] = -fit.slope[t] / max(gain[t], 1e-9)
            }
            let rest = (0..<L).map { hs[$0] + u[$0] * dv[$0] }
            let zx = smoothWalk(rest.map(\.x), r, q), zy = smoothWalk(rest.map(\.y), r, q)
            zero = (0..<L).map { SIMD2(zx[$0], zy[$0]) }
        }
        var used = (0..<L).map { gain[$0] >= al["MIN_GAIN"]! && slopeSd[$0] <= st["HEADING_MAX_SLOPE_SD"]! }
        used[L - 1] = false
        guard used.contains(true) else { return nil }

        // onto the compass (features/motion.py, compass), where the magnetometer is calibrated
        var out = [Double](repeating: .nan, count: L)
        for t in 0..<L where used[t] && (s[t].magAccuracy ?? 0) >= Int(st["MIN_MAG_ACCURACY"]!) {
            let inFrame = u[t].x * e1[t] + u[t].y * e2[t]
            let world = quatRotate(s[t].attitude!, quatRotate(quatConj(s[t].liveQ), inFrame))
            let deg = (atan2(-world.y, world.x) * 180 / .pi + model.track.declination).truncatingRemainder(dividingBy: 360)
            out[t] = deg < 0 ? deg + 360 : deg
        }

        // ... and until magnetic north has drifted in the gyro frame (features/motion.py, compass_drift)
        var th = [Double](repeating: 0, count: L)
        func inGyroFrame(_ t: Int, _ x: SIMD3<Double>) -> SIMD3<Double> { quatRotate(s[t].liveQ, quatRotate(quatConj(s[t].attitude!), x)) }
        var north = inGyroFrame(0, SIMD3(1, 0, 0))
        for t in 1..<L {
            let now = inGyroFrame(t, SIMD3(1, 0, 0)), up = inGyroFrame(t, SIMD3(0, 0, 1))
            th[t] = th[t - 1] + atan2(simd_dot(simd_cross(north, now), up), simd_dot(north, now)) * 180 / .pi
            north = now
        }
        let window = Int(st["HEADING_DRIFT_WINDOW_S"]!)
        for t in 0..<L {
            let seg = th[max(0, t - window + 1)...t]
            if seg.max()! - seg.min()! > st["HEADING_MAX_DRIFT"]! {
                for k in t..<L { out[k] = .nan }
                break
            }
        }
        return out.contains { $0.isFinite } ? out : nil
    }

    /// The slope of h on the speed change dv (and a constant), weighted by 1 / sd^2 (0
    /// beyond maxDv) in a Gaussian window around each second, and that slope's standard
    /// error: fitted at centres `step` apart and interpolated (model/stations.py, _local_axis).
    private static func localAxis(_ h: [SIMD2<Double>], _ dv: [Double], _ sd: [Double], maxDv: Double, window: Double, step: Int)
        -> (slope: [SIMD2<Double>], sd: [Double]) {
        let L = dv.count
        let w0 = (0..<L).map { abs(dv[$0]) <= maxDv ? 1 / (sd[$0] * sd[$0]) : 0 }
        let bell = (0..<(L + step)).map { exp(-0.5 * (Double($0) / window) * (Double($0) / window)) }
        let centres = Array(stride(from: 0, to: L + step, by: step))
        var slopes = [SIMD2<Double>](repeating: SIMD2(), count: centres.count)
        var sds = [Double](repeating: 0, count: centres.count)
        for (i, c) in centres.enumerated() {
            var sxx = 0.0, sx1 = 0.0, s11 = 0.0
            var sxh = SIMD2<Double>(), s1h = SIMD2<Double>()
            for t in 0..<L where w0[t] > 0 {
                let w = bell[abs(t - c)] * w0[t]
                sxx += w * dv[t] * dv[t]; sx1 += w * dv[t]; s11 += w
                sxh += (w * dv[t]) * h[t]; s1h += w * h[t]
            }
            sxx += 1e-9; s11 += 1e-9
            let det = sxx * s11 - sx1 * sx1
            slopes[i] = (s11 * sxh - sx1 * s1h) / det
            sds[i] = max(s11 / max(det, 1e-18), 0).squareRoot()
        }
        var slope = [SIMD2<Double>](repeating: SIMD2(), count: L), out = [Double](repeating: 0, count: L)
        for t in 0..<L {
            let i = t / step, f = Double(t - i * step) / Double(step)
            slope[t] = slopes[i] + f * (slopes[i + 1] - slopes[i])
            out[t] = sds[i] + f * (sds[i + 1] - sds[i])
        }
        return (slope, out)
    }

    /// A random walk (steps of variance q[t]) seen as y[t] in noise of variance r[t]: its
    /// mean given all of y (a Kalman filter, then Rauch-Tung-Striebel; model/along.py, smooth_walk).
    private static func smoothWalk(_ y: [Double], _ r: [Double], _ q: [Double]) -> [Double] {
        let T = y.count
        var m = [Double](repeating: 0, count: T), p = m, mPred = m, pPred = m
        var mean = 0.0, v = 1.0
        for t in 0..<T {
            (mPred[t], pPred[t]) = (mean, v)
            let k = v / (v + r[t])
            (mean, v) = (mean + k * (y[t] - mean), (1 - k) * v)
            (m[t], p[t]) = (mean, v)
            v += q[t]
        }
        for t in stride(from: T - 2, through: 0, by: -1) { m[t] += p[t] / pPred[t + 1] * (m[t + 1] - mPred[t + 1]) }
        return m
    }
}
