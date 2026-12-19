import Foundation
import simd

/// The train's compass heading of travel through the ride so far, for the station layer's
/// compass update: model/stations.py's `_heading_meas(causal=True)`, worked out afresh at
/// each stop from the seconds since the first one.
///
/// The direction of travel is the one the acceleration's tracker (`AlongLive`) believes,
/// where it counts as known; iOS's attitude turns it into a compass bearing. Seconds are
/// left out where the magnetometer's calibration is poor, and for good once magnetic north
/// has moved too far in the gyro frame within five minutes (north should stay put there
/// however the phone and the train turn).
enum TravelHeading {
    /// What is needed of one second.
    struct Second {
        var liveQ: Quat  // the phone's attitude in the gyro frame
        var attitude: Quat?  // iOS's: phone axes -> world (x magnetic north, y west, z up)
        var magAccuracy: Int?
        /// The direction of travel the tracker believed after the step out of this second,
        /// in the gyro frame; nil where not known (known once the next second is settled).
        var uFrame: SIMD3<Double>?
    }

    /// Degrees true per second of `s` (nan: not known), or nil if there is nothing usable.
    static func measure(_ s: ArraySlice<Second>, model: Model) -> [Double]? {
        let s = Array(s)
        let L = s.count
        let st = model.stations
        guard L > 0, s.allSatisfy({ $0.attitude != nil }) else { return nil }

        // onto the compass (features/motion.py, compass_frame), where the magnetometer is calibrated
        var out = [Double](repeating: .nan, count: L)
        for t in 0..<L {
            guard let u = s[t].uFrame, (s[t].magAccuracy ?? 0) >= Int(st["MIN_MAG_ACCURACY"]!) else { continue }
            let world = quatRotate(s[t].attitude!, quatRotate(quatConj(s[t].liveQ), u))
            let deg = (atan2(-world.y, world.x) * 180 / .pi + model.track.declination).truncatingRemainder(dividingBy: 360)
            out[t] = deg < 0 ? deg + 360 : deg
        }

        // ... and until magnetic north has drifted in the gyro frame (features/motion.py, compass_drift)
        var th = [Double](repeating: 0, count: L)
        func inGyroFrame(_ t: Int, _ x: SIMD3<Double>) -> SIMD3<Double> { quatRotate(s[t].liveQ, quatRotate(quatConj(s[t].attitude!), x)) }
        var north = inGyroFrame(0, SIMD3(1, 0, 0))
        for t in 1..<max(L, 1) {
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
}
