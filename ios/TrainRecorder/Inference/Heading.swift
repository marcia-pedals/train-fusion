import Foundation
import simd

/// The train's compass heading of travel through the ride so far, for the station layer's
/// compass update: model/stations.py's `_heading_meas(causal=True)`, worked out afresh at
/// each stop from the seconds since the first one.
///
/// The direction of travel is the one the acceleration's tracker (`AlongLive`) believes,
/// where it counts as known; iOS's attitude turns it into a compass bearing. Seconds are
/// left out where the magnetometer's calibration is poor.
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

    /// Compass heading (degrees true in [0, 360)) for one second, or nil when unavailable.
    static func compass(_ u: SIMD3<Double>, liveQ: Quat, attitude: Quat?, magAccuracy: Int?, model: Model) -> Double? {
        guard let attitude, (magAccuracy ?? 0) >= Int(model.pf.MIN_MAG_ACCURACY), u.x.isFinite else { return nil }
        let world = quatRotate(attitude, quatRotate(quatConj(liveQ), u))
        let deg = (atan2(-world.y, world.x) * 180 / .pi + model.track.declination).truncatingRemainder(dividingBy: 360)
        return deg < 0 ? deg + 360 : deg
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
        return out.contains { $0.isFinite } ? out : nil
    }
}
