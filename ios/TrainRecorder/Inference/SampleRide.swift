import Accelerate
import Foundation
import simd

/// A made-up ride from San Francisco 4th & King to Palo Alto, stopping everywhere but
/// Broadway, generated second by second as it is played back, so the real feature
/// extraction and filter run on it as on a recording. For trying the app without a train
/// (and for the store's reviewers).
///
/// The only hard-coded data is the stop list below and how long the train stands at each.
/// Everything else comes from simple models plus noise:
///  - motion: as fast as the speed limits allow, with an electric train's power-limited
///    acceleration and service braking. The limits: the line's 79 mph, curves (from the
///    map's curvature, at the sideways acceleration a canted curve allows) and the slow
///    approach to 4th & King. Positions are the map's (`model.track`);
///  - audio: a noise floor, rolling rumble that grows with speed, the traction motor's tone
///    (two partials proportional to speed) and the door chimes (their partials);
///  - accelerometer: gravity, the along-track acceleration and some of the centripetal one
///    in a phone lying flat at an angle to the track, the carbody's sway across the track,
///    wheel-rotation lines and vibration that grow with speed;
///  - gyro: the train's turning (speed x the track's curvature) and the carbody's roll about
///    the track, plus noise and bias;
///  - iOS's device motion: the same turning without the bias, and an attitude that
///    points along the track's heading, the compass calibrated.
/// Same seed, same ride: replaying it from the start gives the same data.
final class SampleRide: ReplaySource {
    /// Which station, and how long the train stands there (s; the last one: until the
    /// sample ends).
    private static let legs: [(station: String, dwell: Double)] = [
        ("22nd Street", 40),
        ("Bayshore", 35),
        ("South San Francisco", 45),
        ("San Bruno", 35),
        ("Millbrae", 55),
        ("Burlingame", 40),
        ("San Mateo", 45),
        ("Hayward Park", 35),
        ("Hillsdale", 45),
        ("Belmont", 35),
        ("San Carlos", 40),
        ("Redwood City", 60),
        ("Menlo Park", 40),
        ("Palo Alto", 25),
    ]
    private static let origin = "San Francisco 4th & King Street"
    private static let originOpen = 6.0  // s into the sample: the doors open at the origin
    private static let originDwell = 50.0
    private static let closeLead = 13.0  // s from the doors beginning to close to the wheels starting
    private static let seed: UInt64 = 0x5EED_CA17

    // a few physical constants of the made-up train, track and phone
    private static let maxAccel = 0.9  // m/s^2 (an electric multiple unit's starting acceleration)
    private static let power = 16.0  // m^2/s^3: acceleration x speed at most (power per mass)
    private static let braking = 0.8  // m/s^2, service braking
    private static let lineSpeed = 35.3  // m/s: 79 mph, the line's maximum
    private static let curveAccel = 1.3  // m/s^2 sideways that a canted curve allows at its limit
    private static let terminal = (length: 500.0, speed: 11.2)  // m past 4th & King at 25 mph
    private static let phoneYaw = 25.0  // degrees between the phone's x axis and the train's forward
    private static let gridStep = 0.1  // s, of the precomputed motion

    let duration: Double
    let deviceMotion = true
    let startedUnix: Double? = nil  // made up: no schedule applies
    /// The stops: station and when (s into the sample) the doors open and close.
    let stops: [(station: String, opened: Double, closed: Double)]
    private let arrivals: [Double], departures: [Double]  // when the wheels stop and start at each

    private let track: Model.Profile  // the southbound track: the sample runs south
    private let declination: Double
    private let s: [Double], v: [Double], a: [Double]  // position (m on that track), speed, acceleration on the grid
    private let openChimes: [Double], closeChimes: [Double]

    // generator state (reset by rewind)
    private var rng = Random(seed: SampleRide.seed)
    private var rumbleFilter = Biquad.bandpass(f0: 40, q: 0.9, fs: 16000)
    private var tonePhase = [0.0, 0.0]
    private var wheelPhase = [0.0, 0.0, 0.0, 0.0]
    private var swayFilter = Biquad.bandpass(f0: 1, q: 2, fs: 100), rollFilter = Biquad.bandpass(f0: 2, q: 2, fs: 100)
    private let rumbleGain: Double  // output rms of the rumble filter for unit white noise

    init(model: Model) {
        let track = model.track.profiles[model.track.south]
        func at(_ name: String) -> Double { track.station_s[model.track.stations.firstIndex(of: name) ?? 0] }

        // the motion, leg by leg, on the grid
        var (gs, gv, ga): ([Double], [Double], [Double]) = ([], [], [])
        var t = 0.0
        var sNow = at(Self.origin)
        func stand(until end: Double) {
            while t < end { gs.append(sNow); gv.append(0); ga.append(0); t += Self.gridStep }
        }
        let departure = Self.originOpen + Self.originDwell
        var stops = [(station: Self.origin, opened: Self.originOpen, closed: departure - Self.closeLead)]
        var arrivals = [0.0], departures = [departure]
        stand(until: departure)
        for leg in Self.legs {
            let target = at(leg.station)
            for (vv, aa) in Self.drive(from: sNow, to: target, track: track, origin: at(Self.origin)) {
                sNow += vv * Self.gridStep
                gs.append(sNow); gv.append(vv); ga.append(aa)
                t += Self.gridStep
            }
            sNow = target
            let leaves = t + leg.dwell
            arrivals.append(t)
            departures.append(leaves)
            stops.append((leg.station, t + 2, leaves - Self.closeLead))
            stand(until: leaves)
        }

        var probe = Biquad.bandpass(f0: 40, q: 0.9, fs: 16000)
        var r = Random(seed: 1)
        var sum = 0.0
        for _ in 0..<32000 { let y = probe.step(r.gaussian()); sum += y * y }

        self.track = track
        declination = model.track.declination
        (s, v, a) = (gs, gv, ga)
        self.stops = stops
        (self.arrivals, self.departures) = (arrivals, departures)
        duration = t.rounded(.down)
        openChimes = stops.map(\.opened)
        closeChimes = stops.dropLast().map(\.closed)  // the sample ends with the doors open
        rumbleGain = (sum / 32000).squareRoot()
    }

    func rewind() {
        rng = Random(seed: Self.seed)
        rumbleFilter = Biquad.bandpass(f0: 40, q: 0.9, fs: 16000)
        tonePhase = [0, 0]
        wheelPhase = [0, 0, 0, 0]
        (swayFilter, rollFilter) = (Biquad.bandpass(f0: 1, q: 2, fs: 100), Biquad.bandpass(f0: 2, q: 2, fs: 100))
    }

    /// The speed limit at map position x (m): the line's, a curve's (the sharpest within
    /// 100 m, about a train's length), or the terminal's.
    private static func limit(_ x: Double, track: Model.Profile, origin: Double) -> Double {
        let c = track.curvature
        let lo = max(Int((x - 100) / track.step), 0), hi = min(Int((x + 100) / track.step), c.count - 1)
        var sharpest = 1e-9
        if lo <= hi { for k in lo...hi { sharpest = max(sharpest, abs(c[k])) } }
        var v = min(lineSpeed, (curveAccel / sharpest).squareRoot())
        if x - origin < terminal.length { v = min(v, terminal.speed) }
        return v
    }

    /// Speed and acceleration every grid step of a leg from map position `a` to a stop at
    /// `b`: as fast as the limits allow, braking in time for lower limits ahead and the stop
    /// (the shortest-time profile: the lower of what acceleration can reach going forwards
    /// and what braking allows going backwards).
    private static func drive(from a: Double, to b: Double, track: Model.Profile, origin: Double) -> [(Double, Double)] {
        let ds = 2.0
        let n = max(Int(((b - a) / ds).rounded()), 1)
        var envelope = (0...n).map { limit(a + Double($0) * ds, track: track, origin: origin) }
        envelope[n] = 0
        for i in stride(from: n - 1, through: 0, by: -1) {
            envelope[i] = min(envelope[i], (envelope[i + 1] * envelope[i + 1] + 2 * braking * ds).squareRoot())
        }
        var speed = [Double](repeating: 0, count: n + 1)
        for i in 0..<n {
            let push = min(maxAccel, power / max(speed[i], 0.1))
            speed[i + 1] = min(envelope[i + 1], (speed[i] * speed[i] + 2 * push * ds).squareRoot())
        }
        // to time: speed every grid step, then the acceleration, smoothed over a second (traction
        // and brakes don't change instantly)
        var out: [Double] = []
        var (t, i) = (0.0, 0)
        var at = 0.0  // time at distance step i
        while i < n {
            let dt = 2 * ds / max(speed[i] + speed[i + 1], 0.01)
            while t < at + dt {
                let w = (t - at) / dt
                out.append(speed[i] + (speed[i + 1] - speed[i]) * w)
                t += gridStep
            }
            at += dt
            i += 1
        }
        out.append(0)
        var raw = [Double](repeating: 0, count: out.count)
        for k in 1..<out.count { raw[k] = (out[k] - out[k - 1]) / gridStep }
        let half = Int(0.5 / gridStep)
        var result: [(Double, Double)] = []
        result.reserveCapacity(out.count)
        for k in out.indices {
            let lo = max(k - half, 0), hi = min(k + half, raw.count - 1)
            var sum = 0.0
            for j in lo...hi { sum += raw[j] }
            result.append((out[k], sum / Double(hi - lo + 1)))
        }
        return result
    }

    // MARK: one second of every stream

    func feed(_ second: Int, into f: FeatureExtractor) {
        let t0 = Double(second)
        audio(t0, into: f)
        imu(t0, into: f)
    }

    /// Motion at time t (s into the sample), interpolated on the grid.
    private func motion(_ t: Double) -> (s: Double, v: Double, a: Double) {
        let x = min(max(t / Self.gridStep, 0), Double(s.count - 1))
        let i = min(Int(x), s.count - 2), w = x - Double(i)
        return (s[i] + (s[i + 1] - s[i]) * w, v[i] + (v[i + 1] - v[i]) * w, a[i] + (a[i + 1] - a[i]) * w)
    }

    private func onTrack(_ table: [Double], _ x: Double, _ step: Double) -> Double {
        let p = min(max(x / step, 0), Double(table.count - 1))
        let i = min(Int(p), table.count - 2)
        return table[i] + (table[i + 1] - table[i]) * (p - Double(i))
    }

    private func audio(_ t0: Double, into f: FeatureExtractor) {
        let fs = 16000
        let floor = 0.01  // rms of the broadband noise floor
        var x = [Float](repeating: 0, count: fs)
        let m0 = motion(t0), m1 = motion(t0 + 1)
        // rolling rumble, dB in 20..70 Hz: quiet standing, louder with speed
        let rumbleDb = -49 + 11 * tanh(max(m0.v, m1.v) / 15)
        let rumbleScale = pow(10, rumbleDb / 20) / rumbleGain
        // the traction motor's whine: stronger while pulling than while braking
        let pull = { (m: (s: Double, v: Double, a: Double)) in m.v < 0.5 ? 0 : min(m.v / 3, 1) * (m.a < -0.1 ? 0.5 : 1) }
        let tone0 = pull(m0), tone1 = pull(m1)
        let ratios = [26.41, 58.12], toneAmp = [0.3 * floor, 0.18 * floor]
        let chime = chimeEnvelope(t0)
        for k in 0..<fs {
            let u = Double(k) / Double(fs)
            let vv = m0.v + (m1.v - m0.v) * u
            var y = floor * rng.gaussian() + rumbleScale * rumbleFilter.step(rng.gaussian())
            let tone = tone0 + (tone1 - tone0) * u
            if tone > 0 {
                for p in 0..<2 {
                    tonePhase[p] += 2 * .pi * ratios[p] * vv / Double(fs)
                    y += tone * toneAmp[p] * sin(tonePhase[p])
                }
            }
            x[k] = Float(y)
        }
        for (partials, parts, start) in [(Self.openPartials, Self.openParts, chime.open), (Self.closePartials, Self.closeParts, chime.close)] {
            guard let start else { continue }
            addChime(&x, partials: partials, parts: parts, from: start, amplitude: 3 * floor)
        }
        x.withUnsafeBufferPointer { f.addAudio16k($0) }
    }

    private static let openPartials = [2203.0, 4398.0, 6602.0]  // Hz, inside the model's bands
    private static let closePartials = [3516.0, 5281.0, 7039.0, 1758.0]  // with its fundamental, which the model wants too
    // s: when each chime's parts sound (the door-close chime has two)
    private static let openParts = [(0.0, 5.8)], closeParts = [(0.0, 5.0), (5.7, 8.3)]

    /// When, relative to the second starting at `t0`, a door chime sounding in it started.
    private func chimeEnvelope(_ t0: Double) -> (open: Double?, close: Double?) {
        func find(_ times: [Double], _ parts: [(Double, Double)]) -> Double? {
            times.first { $0 < t0 + 1 && $0 + parts.last!.1 > t0 }.map { $0 - t0 }
        }
        return (find(openChimes, Self.openParts), find(closeChimes, Self.closeParts))
    }

    /// A "ding" every 1.3 s while one of its parts sounds, each decaying, with these partials.
    private func addChime(_ x: inout [Float], partials: [Double], parts: [(Double, Double)], from start: Double, amplitude: Double) {
        let fs = Double(x.count)
        for k in 0..<x.count {
            let tc = Double(k) / fs - start  // s into the chime
            guard parts.contains(where: { tc >= $0.0 && tc < $0.1 }) else { continue }
            let ding = exp(-tc.truncatingRemainder(dividingBy: 1.3) * 0.5)
            var y = 0.0
            for (i, p) in partials.enumerated() { y += sin(2 * .pi * p * tc) * (i == 0 ? 1 : 0.8) }
            x[k] += Float(amplitude * ding * y)
        }
    }

    private func imu(_ t0: Double, into f: FeatureExtractor) {
        let phi = Self.phoneYaw * .pi / 180
        let forward = SIMD3(cos(phi), sin(phi), 0.0)  // the train's forward, in phone axes
        let left = SIMD3(-sin(phi), cos(phi), 0.0)
        let up = SIMD3(0.0, 0.0, 1.0)
        let gyroBias = SIMD3(0.002, -0.001, 0.0015)
        let wheelRatios = [0.2639, 0.3611, 0.7013, 1.0481]  // Hz per m/s
        let wheelAmp = [0.45, 0.25, 0.3, 0.25]  // x the vibration's rms
        for k in 0..<100 {
            let t = t0 + Double(k) / 100
            let m = motion(t)
            let curvature = onTrack(track.curvature, m.s, track.step)  // rad/m, + turning left
            // vertical vibration (g): its 10..45 Hz level in dB grows with speed
            let highDb = -58 + 24 * tanh(m.v / 18)
            let vib = (pow(10, highDb / 10) / 0.7).squareRoot()
            var bump = vib * rng.gaussian()
            if m.v > 1 {
                for i in 0..<4 {
                    wheelPhase[i] += 2 * .pi * wheelRatios[i] * m.v / 100
                    bump += wheelAmp[i] * vib * sin(wheelPhase[i])
                }
            }
            // the carbody on its springs: up to 0.06 m/s^2 rms across the track near 1 Hz,
            // and 0.004 rad/s about it near 2 Hz
            let sway = 0.06 * tanh(m.v / 10) * swayFilter.step(rng.gaussian()) / swayFilter.noiseGain
            let roll = 0.004 * tanh(m.v / 20) * rollFilter.step(rng.gaussian()) / rollFilter.noiseGain
            // specific force (m/s^2): the train's acceleration, a third of the centripetal
            // (the rest is taken by the track's cant), the sway, and gravity's reaction; iOS
            // reports its negative in g
            let force = m.a * forward + (0.3 * m.v * m.v * curvature + sway) * left + 9.81 * up
            var acc = -force / 9.81
            acc += SIMD3(0.002 * rng.gaussian(), 0.002 * rng.gaussian(), bump)
            f.addAccel(t, acc)
            let turning = m.v * curvature * up + roll * forward + SIMD3(rng.gaussian(), rng.gaussian(), rng.gaussian()) * 0.0049
            f.addGyro(t, turning + gyroBias)
            // phone -> world (x magnetic north, y west, z up): the train's forward, in the
            // phone's axes, points along the track's heading, east of magnetic north by
            // that less the declination
            let heading = (onTrack(track.heading_south, m.s, track.step) - declination) * .pi / 180 + phi
            f.addDeviceMotion(t, attitude: Quat(0, 0, -sin(heading / 2), cos(heading / 2)), rotationRate: turning,
                              gravity: SIMD3(0, 0, -1), magAccuracy: 2)
        }
    }

    // MARK: the sample's place in History

    /// The sample's meta.json: enough for History (a ride with its stops, as if the model
    /// had heard them) and for replay to know it's the sample.
    func meta(startedUnix: Double) -> [String: Any] {
        [
            "sample": true,
            "app_version": "sample",
            "complete": true,
            "started_uptime_s": 0.0,
            "started_unix_s": startedUnix,
            "ended_uptime_s": duration,
            "inferred": [
                "direction": "southbound",
                "station_confidence": 1.0,
                "stops": zip(stops, zip(arrivals, departures)).map { stop, at in
                    let instance = StopInstance(id: 0, start: at.0, end: at.1, events: [
                        .init(kind: .wheelStop, t: at.0),
                        .init(kind: .openStart, t: stop.opened), .init(kind: .openEnd, t: stop.opened + Self.openParts.last!.1),
                        .init(kind: .closeStart, t: stop.closed), .init(kind: .closeEnd, t: stop.closed + Self.closeParts.last!.1),
                        .init(kind: .wheelStart, t: at.1),
                    ])
                    return ["station": stop.station, "doors_opened_uptime_s": stop.opened, "doors_closed_uptime_s": stop.closed,
                            "instance": instance.meta] as [String: Any]
                },
            ] as [String: Any],
        ]
    }
}

// MARK: - small helpers

/// xoshiro256** with Gaussian draws (Box-Muller, one cached).
private struct Random {
    private var s: (UInt64, UInt64, UInt64, UInt64)
    private var spare: Double?

    init(seed: UInt64) {
        var z = seed
        func next() -> UInt64 {  // splitmix64
            z &+= 0x9E37_79B9_7F4A_7C15
            var x = z
            x = (x ^ (x >> 30)) &* 0xBF58_476D_1CE4_E5B9
            x = (x ^ (x >> 27)) &* 0x94D0_49BB_1331_11EB
            return x ^ (x >> 31)
        }
        s = (next(), next(), next(), next())
    }

    private mutating func next() -> UInt64 {
        let result = ((s.1 &* 5) << 7 | (s.1 &* 5) >> 57) &* 9
        let t = s.1 << 17
        s.2 ^= s.0; s.3 ^= s.1; s.1 ^= s.2; s.0 ^= s.3
        s.2 ^= t
        s.3 = (s.3 << 45) | (s.3 >> 19)
        return result
    }

    mutating func uniform() -> Double { Double(next() >> 11) * 0x1.0p-53 }

    mutating func gaussian() -> Double {
        if let g = spare { spare = nil; return g }
        let u1 = max(uniform(), 1e-300), u2 = uniform()
        let r = (-2 * log(u1)).squareRoot()
        spare = r * sin(2 * .pi * u2)
        return r * cos(2 * .pi * u2)
    }
}

/// A second-order section (RBJ cookbook).
private struct Biquad {
    let b0, b1, b2, a1, a2: Double
    var z1 = 0.0, z2 = 0.0

    /// A `bandpass`'s output rms for unit white noise.
    var noiseGain: Double { b0.squareRoot() }

    /// Band-pass with 0 dB peak gain.
    static func bandpass(f0: Double, q: Double, fs: Double) -> Biquad {
        let w = 2 * .pi * f0 / fs, alpha = sin(w) / (2 * q), a0 = 1 + alpha
        return Biquad(b0: alpha / a0, b1: 0, b2: -alpha / a0, a1: -2 * cos(w) / a0, a2: (1 - alpha) / a0)
    }

    mutating func step(_ x: Double) -> Double {
        let y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        return y
    }
}
