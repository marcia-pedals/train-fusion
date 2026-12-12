import Foundation
import simd

/// The acceleration dial between beliefs. A belief comes once a second; this follows the
/// phone's turning and the accelerometer sample by sample, and reads each sample on the
/// latest belief's frame (AccelDial), so that the dial can be drawn many times a second:
///  - the phone's attitude: the rotation rate integrated from wherever, tied to the gyro
///    frame at each belief (whose attitude is in that frame);
///  - the reading: each accelerometer sample turned into the gyro frame and taken on the
///    belief's basis, smoothed a little (the train shakes).
/// What it shows is therefore not what the model used, which is the belief's own reading.
///
/// Samples come from the sensors' threads as they are measured (a recording in progress),
/// or a second at a time from a replay, which then says when each is to be shown (`play`).
/// Everything is under a lock; each sample is a few multiplications.
final class LiveDial: @unchecked Sendable {
    struct Shown {
        var dial: AccelDial
        var attitude: Quat  // the phone's in the gyro frame
        var reading: SIMD2<Double>  // m/s^2 on the dial's basis
    }

    private static let smooth = 0.3  // s: the reading's time constant
    private static let kept = 6.0  // s of attitudes kept, to tie to a belief that comes late

    private let lock = NSLock()
    private var rates: [(t: Double, w: SIMD3<Double>)] = []  // not yet taken in, in order
    private var accels: [(t: Double, a: SIMD3<Double>)] = []
    private var q = Quat(0, 0, 0, 1)  // the phone's attitude, in a frame of this object's own
    private var lastRate: Double?
    private var history: [(t: Double, q: Quat)] = []
    private var tie: Quat?  // from that frame to the gyro frame
    private var waiting: AccelDial?  // a belief later than the samples taken in
    private var dial: AccelDial?
    private var reading: SIMD2<Double>?
    private var lastAccel: Double?
    // a replay: recording time `from` is shown at `at` (any clock, s), going at `speed`
    // (nil: at once) up to `until`
    private var playing: (from: Double, at: Double, speed: Double?, until: Double)?

    func reset() {
        lock.lock(); defer { lock.unlock() }
        rates.removeAll(); accels.removeAll(); history.removeAll()
        (q, lastRate, tie, waiting, dial, reading, lastAccel, playing) = (Quat(0, 0, 0, 1), nil, nil, nil, nil, nil, nil, nil)
    }

    /// The rotation rate (rad/s, the gyro's bias out) at t, seconds into the recording.
    func addRate(_ t: Double, _ w: SIMD3<Double>) { lock.lock(); rates.append((t, w)); lock.unlock() }

    /// The accelerometer's reading (g) at t.
    func addAccel(_ t: Double, _ a: SIMD3<Double>) { lock.lock(); accels.append((t, a)); lock.unlock() }

    /// The latest belief's dial (nil: the tracker isn't running).
    func believe(_ d: AccelDial?) {
        lock.lock(); defer { lock.unlock() }
        guard let d else { (dial, waiting, tie) = (nil, nil, nil); return }
        if let last = lastRate, d.time <= last { adopt(d) } else { waiting = d }
    }

    /// A replay: the samples added from recording time `from` up to `until` are to be shown
    /// from clock time `at` on, at `speed` recording seconds a second (nil: at once).
    func play(from: Double, until: Double, at: Double, speed: Double?) {
        lock.lock(); playing = (from, at, speed, until); lock.unlock()
    }

    /// What to draw at clock time `now` (the clock `play` was given), or nil while there is
    /// no belief tied to the samples (then the belief's own reading is all there is).
    func shown(at now: Double) -> Shown? {
        lock.lock(); defer { lock.unlock() }
        var upTo = Double.infinity  // a recording in progress: everything measured
        if let p = playing { upTo = p.speed.map { min(p.from + (now - p.at) * $0, p.until) } ?? p.until }
        take(upTo: upTo)
        guard let dial, let tie, let reading else { return nil }
        return Shown(dial: dial, attitude: quatMul(tie, q), reading: reading)
    }

    // MARK: under the lock

    private func adopt(_ d: AccelDial) {
        // the attitude this object had when the belief's was measured
        guard let then = history.min(by: { abs($0.t - d.time) < abs($1.t - d.time) }) else { return }
        tie = quatMul(d.attitude, quatConj(then.q))
        dial = d
        waiting = nil
    }

    /// Take in the samples up to recording time `upTo`, in the order they were measured.
    private func take(upTo: Double) {
        var (i, j) = (0, 0)
        while true {
            let r = i < rates.count && rates[i].t <= upTo ? rates[i] : nil
            let a = j < accels.count && accels[j].t <= upTo ? accels[j] : nil
            if let r, a == nil || r.t <= a!.t {
                if let last = lastRate, r.t > last, r.t - last < 0.5 {
                    let ang = r.w * (r.t - last), th = simd_length(ang)
                    let half = th > 1e-12 ? sin(th / 2) / th : 0.5
                    let turnedQ = quatMul(q, Quat(half * ang.x, half * ang.y, half * ang.z, cos(th / 2)))
                    q = turnedQ / simd_length(turnedQ)
                }
                lastRate = r.t
                history.append((r.t, q))
                if history.count > 2, history[0].t < r.t - Self.kept { history.removeFirst(history.count / 2) }
                if let w = waiting, w.time <= r.t { adopt(w) }
                i += 1
            } else if let a {
                if let dial, let tie {
                    let f = quatRotate(quatMul(tie, q), a.a)
                    let y = dial.g * SIMD2(simd_dot(f, dial.e1), simd_dot(f, dial.e2))
                    if let before = reading, let last = lastAccel, a.t > last, a.t - last < 1 {
                        reading = before + (y - before) * (1 - exp(-(a.t - last) / Self.smooth))
                    } else {
                        reading = y
                    }
                    lastAccel = a.t
                }
                j += 1
            } else {
                break
            }
        }
        rates.removeFirst(i); accels.removeFirst(j)
    }
}
