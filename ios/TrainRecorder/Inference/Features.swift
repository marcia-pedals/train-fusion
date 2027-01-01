import Accelerate
import Foundation
import simd

/// One second of measurements: what phone-sensor-fusion/features/frames.py computes,
/// recomputed here from the live streams. Second n covers recording time [n, n+1).
struct Frame {
    /// A tenth of a second of measurements (features/frames10hz.py), for the stop events.
    /// Each depends only on samples up to its end.
    struct Tick {
        // the strongest and second strongest partial of each chime, and the close chime's
        // fundamental: dB over the spectrum around it, at their highest in the tick
        var openP1: Float = 0, openP2: Float = 0, closeP1: Float = 0, closeP2: Float = 0, closeFund: Float = 0
        var rumbleDb: Float = 0, vibDb: Float = 0
        var swayDb: Float = 0  // 0.5-1.5 Hz acceleration, dB of (m/s^2)^2
        var gyroRms: Float = 0  // log10 rad/s, over the last 0.5 s
        var acc = SIMD3<Double>()  // mean specific force in the gyro frame, g
    }
    var ticks: [Tick] = []  // ten

    var second = 0
    var openChime: Float = 0, closeChime: Float = 0  // fraction of the second each chime is present
    var toneSpec: [Float] = []  // audio line spectrum, dB over the local floor
    var toneRaw: [Float] = []  // the audio's power spectrum (dB), averaged over the second: for display only
    var rumbleDb: Float = 0
    var accelSpec: [Float] = []  // accelerometer line spectrum
    var vibDb: Float = 0  // |acceleration| level in 2..10 Hz, dB
    var gyroRms: Float = 0  // log10 rad/s
    var accMean = SIMD3<Double>()  // g
    var gyroMean = SIMD3<Double>()  // rad/s
    // the gyro frame: axes that don't turn with the phone (the accelerometer's readings
    // turned back by the rotation measured since the start), without looking ahead
    var accLive = SIMD3<Double>()  // mean specific force in it, g
    var liveQ = Quat(0, 0, 0, 1)  // the phone's attitude in it at the second's middle
    var liveOK = true  // whether that frame can be used yet
    // the carbody's sway across the track in it: the covariance over the second of the
    // acceleration in 0.5-1.5 Hz ((m/s^2)^2)
    var swayCov = simd_double3x3()
    var attitude: Quat?  // iOS's: phone axes -> world (x magnetic north, y west, z up), at the second's middle
    var magAccuracy: Int?  // the magnetometer's calibration then: -1 uncalibrated, 0 low, 1 medium, 2 high
}

/// Turns the sensor streams into `Frame`s. Feed it samples in time order per stream.
/// Numbers the pipeline keeps as float32 are rounded to that here too.
/// A second comes out in two parts: almost everything as soon as the second is over
/// (`makePromptFrame`), and the accelerometer line spectrum about 3 s later
/// (`makeAccelSpec`), because its 5 s window is centred on the second.
/// The motion sensors may come at any rate (`Resampler` brings them to the model's 100 Hz).
/// Not thread-safe: use from one queue.
final class FeatureExtractor {
    private let d: Model.DSP
    private let fs: Int
    /// Whether iOS's device motion is fed (`addDeviceMotion`): the gyro frame is then
    /// integrated from the gyro less the bias that iOS's rotation rate shows (`liveBias`),
    /// and seconds wait for it. Without, the bias is taken from the still seconds so far.
    let deviceMotion: Bool
    private let gyroStill: Double, gyroStillMin: Int
    private let liveQuietRms: Double, liveBiasInit: Int, liveBiasJump: Double, liveBiasSlew: Double, liveReanchorAC: Double
    private let g: Double

    // audio, 16 kHz, sample k at recording time k / fs
    private var decimator: Decimator
    private var a16: [Float] = []
    private var a16Base = 0  // index of a16[0] in the whole stream
    private var fed48 = 0  // 48 kHz samples received so far (including padding)
    private var rumble: SOSFilter
    private var rumbleSum: [Double] = []  // per second, sum of filtered^2
    private var rumbleTicks: [Double] = []  // the same per 0.1 s
    private var rumbleCount = 0  // 16 kHz samples filtered so far
    private var hops: [Int: ChimeHop] = [:]  // the chimes' spectrum frames that a later second may need again
    private let chimeSpec: SegmentSpectrum
    private let toneSpec: SegmentSpectrum
    private var chimeDb: [Float]
    private var toneDb: [Float], toneMed: [Float], tonePool: [Float]

    // IMU, resampled to 100 Hz from t = 0
    private var accel = Resampler()
    private var gyro = Resampler()
    private var rot = Resampler()  // iOS's bias-corrected rotation rate
    // The gyro's bias as iOS has it (the gyro less iOS's rate), followed over quiet seconds:
    // the frame integrates the gyro less this (features/frames.py, live_gyro_rate), and
    // iOS's rate until there is one.
    private var liveBias: SIMD3<Double>?
    private var firstBiases: [SIMD3<Double>] = []  // what the first quiet seconds showed, until there are enough for a bias
    private var newBiases: [SIMD3<Double>] = []  // what quiet seconds have shown that is a jump from the bias, if it may be believed
    private var lastQuiet = false  // whether the second before was quiet by iOS's rate
    private var frameQ = Quat(0, 0, 0, 1)  // the phone's attitude in the gyro frame, at the next sample to integrate
    private var gyroLow: [SOSFilter]  // per axis: the low-pass before the gyro's level
    private var sway: [SOSFilter]  // per axis of the gyro frame
    private var firstGyro: SIMD3<Double>?, firstAcc: SIMD3<Double>?  // where those filters start from
    private var stillMedians: [[Double]] = [[], [], []]  // per axis, sorted: the gyro's median in each still second so far
    private var stillBias = SIMD3<Double>()
    private var mag: [Float] = []  // |accel|, aligned with accel.out
    private var firstMag: Float?
    private var vib: SOSFilter
    private var vibSum: [Double] = []
    private var vibTicks: [Double] = []  // the same per 0.1 s, filtered from the first reading on rather than from 0
    private var vibFromFirst: SOSFilter
    private var recentGyro: [SIMD3<Double>] = []  // the last 0.5 s, low-passed
    private let accelSpec: SegmentSpectrum
    private var accDb: [Float], accMed: [Float], accSeg: [Float]
    /// The accelerometer's power spectrum (dB) behind the latest `makeAccelSpec`, before
    /// the local floor was taken out: for display only.
    private(set) var accelRaw: [Float] = []

    /// Called with each accelerometer and rotation-rate sample as it is fed (for a
    /// replay's LiveDial; a recording in progress gives it its samples as they are measured).
    var onAccel: ((Double, SIMD3<Double>) -> Void)?
    var onRotationRate: ((Double, SIMD3<Double>) -> Void)?

    private var attitude: [(t: Double, q: Quat, accuracy: Int)] = []
    private var attitudeFlip: Bool?  // whether iOS's quaternion has to be inverted to be phone -> world
    private var flipVotes = (keep: 0.0, flip: 0.0, n: 0)

    private(set) var nextPrompt = 0  // the next second whose prompt part is due
    private(set) var nextLate = 0  // the next second whose accelerometer spectrum is due

    init(model: Model, deviceMotion: Bool = true) {
        d = model.dsp
        fs = d.fs
        self.deviceMotion = deviceMotion
        gyroStill = model.motion["GYRO_STILL"]!
        liveQuietRms = model.motion["LIVE_QUIET_RMS"]!
        liveBiasInit = Int(model.motion["LIVE_BIAS_INIT"]!)
        liveBiasJump = model.motion["LIVE_BIAS_JUMP"]!
        liveBiasSlew = model.motion["LIVE_BIAS_SLEW"]!
        liveReanchorAC = model.motion["LIVE_REANCHOR_AC"]!
        g = model.along["G"]!
        gyroStillMin = Int(model.motion["GYRO_STILL_MIN"]!)
        decimator = Decimator(taps: d.decimate_taps)
        rumble = SOSFilter(d.rumble_sos)
        vib = SOSFilter(d.vib_sos)
        vibFromFirst = vib
        gyroLow = [SOSFilter](repeating: SOSFilter(d.gyro_sos), count: 3)
        sway = [SOSFilter](repeating: SOSFilter(d.sway_sos), count: 3)
        chimeSpec = SegmentSpectrum(window: d.chime.window, nfft: d.chime.nwin, fs: Float(d.fs))
        toneSpec = SegmentSpectrum(window: d.tone.window, nfft: d.tone.nfft, fs: Float(d.fs))
        accelSpec = SegmentSpectrum(window: d.accel.window, nfft: d.accel.nfft, fs: 100)
        chimeDb = [Float](repeating: 0, count: d.chime.nwin / 2 + 1)
        toneDb = [Float](repeating: 0, count: d.tone.bins)
        toneMed = toneDb
        tonePool = toneDb
        accDb = [Float](repeating: 0, count: d.accel.bins)
        accMed = accDb
        accSeg = [Float](repeating: 0, count: d.accel.nwin)
    }

    // MARK: feeding

    /// 48 kHz mono samples whose first sample was captured at recording time `t` (nil:
    /// straight after the previous buffer). Gaps are filled with silence.
    func addAudio48k(_ x: UnsafeBufferPointer<Float>, at t: Double?) {
        if let t {
            let want = Int((t * 48000).rounded())
            if want - fed48 > 2400 || fed48 == 0 {  // the start offset, or a gap of > 50 ms
                let pad = [Float](repeating: 0, count: max(want - fed48, 0))
                pad.withUnsafeBufferPointer { feed($0) }
            }
        }
        feed(x)
    }

    /// Audio already at the model's rate (`fs`), straight after what came before: for
    /// generated audio (the sample ride), which needn't be made at 48 kHz to be decimated.
    func addAudio16k(_ x: UnsafeBufferPointer<Float>) {
        let before = a16.count
        a16.append(contentsOf: x)
        fed48 += 3 * x.count
        filterRumble(from: before)
    }

    private func feed(_ x: UnsafeBufferPointer<Float>) {
        guard x.count > 0 else { return }
        fed48 += x.count
        let before = a16.count
        decimator.process(x, into: &a16)
        filterRumble(from: before)
    }

    private func filterRumble(from before: Int) {
        for i in before..<a16.count {
            let y = rumble.step(Double(a16[i]))
            let sec = rumbleCount / fs
            if sec >= rumbleSum.count { rumbleSum.append(0) }
            rumbleSum[sec] += y * y
            if rumbleCount / (fs / 10) >= rumbleTicks.count { rumbleTicks.append(0) }
            rumbleTicks[rumbleCount / (fs / 10)] += y * y
            rumbleCount += 1
        }
    }

    func addAccel(_ t: Double, _ v: SIMD3<Double>) {
        onAccel?(t, v)
        let before = accel.out.count
        accel.add(t, v)
        for i in before..<accel.out.count {
            let m = simd_length(accel.out[i])
            if firstMag == nil { firstMag = Float(m) }
            mag.append(Float(m))
            let k = accel.base + i
            let y = vib.step(m)
            if k / 100 >= vibSum.count { vibSum.append(0) }
            vibSum[k / 100] += y * y
            if k / 10 >= vibTicks.count { vibTicks.append(0) }
            let yTick = vibFromFirst.step(m - Double(firstMag!))
            vibTicks[k / 10] += yTick * yTick
        }
    }

    func addGyro(_ t: Double, _ v: SIMD3<Double>) { gyro.add(t, v) }

    /// One sample of iOS's device motion: its attitude quaternion (x, y, z, w), its
    /// rotation rate with the gyro's bias out (rad/s), gravity (phone axes) and the
    /// magnetometer's calibration accuracy.
    func addDeviceMotion(_ t: Double, attitude q: Quat, rotationRate: SIMD3<Double>, gravity: SIMD3<Double>, magAccuracy: Int) {
        let q = q / simd_length(q)
        if attitudeFlip == nil {
            // whichever sense of the quaternion sends gravity straight down is phone -> world
            flipVotes.keep += quatRotate(q, gravity).z
            flipVotes.flip += quatRotate(quatConj(q), gravity).z
            flipVotes.n += 1
            if flipVotes.n >= 100 { attitudeFlip = flipVotes.keep > flipVotes.flip }
        }
        attitude.append((t, q, magAccuracy))
        onRotationRate?(t, rotationRate)
        rot.add(t, rotationRate)
    }

    // MARK: producing

    /// Whether the prompt part of second `nextPrompt` can be made from what has arrived.
    var promptReady: Bool {
        let n = nextPrompt
        return a16Base + a16.count >= (n + 1) * fs + d.chime.nwin
            && accel.count >= 100 * (n + 1) && gyro.count >= 100 * (n + 1)
            && (!deviceMotion || rot.count >= 100 * (n + 1))
    }

    /// Everything but the accelerometer line spectrum (`accelSpec` is left empty).
    func makePromptFrame() -> Frame {
        let n = nextPrompt
        var f = Frame(ticks: [Frame.Tick](repeating: .init(), count: 10), second: n)
        a16.withUnsafeBufferPointer { audio in
            chimes(n, audio, &f)
            tone(n, audio, &f)
        }
        f.rumbleDb = Float(10 * log10(rumbleSum[n] / Double(fs) + 1e-16))
        f.vibDb = Float(10 * log10(vibSum[n] / 100 + 1e-16))
        for i in 0..<10 {
            f.ticks[i].rumbleDb = Float(10 * log10(rumbleTicks[10 * n + i] / Double(fs / 10) + 1e-16))
            f.ticks[i].vibDb = Float(10 * log10(vibTicks[10 * n + i] / 10 + 1e-16))
        }
        var swayTicks = [Double](repeating: 0, count: 10)

        // the gyro frame (features/frames.py, gyro_frame): each accelerometer sample turned
        // back by the rotation integrated up to it
        f.liveOK = deviceMotion || stillMedians[0].count >= gyroStillMin
        var sumSq = 0.0
        var (gyroSum, rotSum, rotSq) = (SIMD3<Double>(), SIMD3<Double>(), 0.0)
        func filtered(_ f: inout [SOSFilter], _ x: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(f[0].step(x.x), f[1].step(x.y), f[2].step(x.z))
        }
        func addSquare(_ x: SIMD3<Double>, _ m: inout simd_double3x3) {
            m += simd_double3x3(columns: (x * x.x, x * x.y, x * x.z))
        }
        for k in (100 * n)..<(100 * n + 100) {
            f.accMean += accel[k]
            f.gyroMean += gyro[k]
            sumSq += simd_length_squared(gyro[k])
            if k == 100 * n + 50 { f.liveQ = single(frameQ) }
            let acc = quatRotate(frameQ, accel[k])
            f.accLive += acc
            let tick = (k - 100 * n) / 10
            f.ticks[tick].acc += acc / 10
            if deviceMotion {
                gyroSum += gyro[k]
                rotSum += rot[k]
                rotSq += simd_length_squared(rot[k])
            }
            let rate = deviceMotion ? liveBias.map { gyro[k] - $0 } ?? rot[k] : gyro[k] - stillBias
            // the carbody's sway (features/frames.py, sway_cov)
            if firstAcc == nil { firstAcc = acc }
            let swayed = filtered(&sway, acc - firstAcc!) * g
            addSquare(swayed, &f.swayCov)
            swayTicks[tick] += simd_length_squared(swayed)
            let ang = rate / 100
            let th = simd_length(ang)
            let half = th > 1e-12 ? sin(th / 2) / th : 0.5
            let q = quatMul(frameQ, Quat(half * ang.x, half * ang.y, half * ang.z, cos(th / 2)))
            frameQ = q / simd_length(q)
        }
        f.accMean = single(f.accMean / 100)
        f.gyroMean = single(f.gyroMean / 100)
        f.accLive = single(f.accLive / 100)
        f.swayCov = single(f.swayCov * 0.01)
        // the AC part only: less each axis's mean over the second, so neither the gyro's bias
        // nor a curve's steady yaw counts; and below 10 Hz only, so that a surface's rocking
        // doesn't (features/frames.py, gyro_ac_rms)
        func variance(_ x: [SIMD3<Double>]) -> Double {
            let mean = x.reduce(SIMD3(), +) / Double(x.count)
            return x.reduce(0) { $0 + simd_length_squared($1 - mean) } / Double(x.count)
        }
        let raw = ((100 * n)..<(100 * n + 100)).map { gyro[$0] }
        if firstGyro == nil { firstGyro = raw[0] }
        let low = raw.map { filtered(&gyroLow, $0 - firstGyro!) }
        f.gyroRms = Float(0.5 * log10(variance(low) + 1e-12))
        for i in 0..<10 {
            recentGyro = (recentGyro + low[(10 * i)..<(10 * i + 10)]).suffix(50)
            f.ticks[i].gyroRms = Float(0.5 * log10(variance(recentGyro) + 1e-12))
            f.ticks[i].swayDb = Float(10 * log10(max(swayTicks[i] / 10, 1e-12)))
        }
        if deviceMotion {
            // from the next second on: after two quiet seconds running the bias moves towards
            // what this second shows, a little at most, and not at all if that is a jump;
            // unless enough seconds running show the same jump with the phone lying still and
            // iOS's rate at zero, as it is if its bias is right
            let quiet = (rotSq / 100).squareRoot() < liveQuietRms
            if quiet, lastQuiet {
                let shown = (gyroSum - rotSum) / 100
                if let bias = liveBias {
                    let diff = shown - bias
                    if simd_length(diff) <= liveBiasJump {
                        liveBias = bias + simd_clamp(diff, SIMD3(repeating: -liveBiasSlew), SIMD3(repeating: liveBiasSlew))
                        newBiases = []
                    } else if variance(raw).squareRoot() < liveReanchorAC, simd_length(rotSum / 100) < liveBiasJump {
                        if let first = newBiases.first, simd_length(shown - first) > liveBiasJump { newBiases = [] }
                        newBiases.append(shown)
                        if newBiases.count >= liveBiasInit {
                            liveBias = median(newBiases)
                            newBiases = []
                        }
                    }
                } else {
                    // the median of the first few, so that one bad second can't set it
                    firstBiases.append(shown)
                    if firstBiases.count >= liveBiasInit { liveBias = median(firstBiases) }
                }
            }
            lastQuiet = quiet
        }
        if !deviceMotion, (sumSq / 100).squareRoot() < gyroStill {
            // a still second shows the gyro's bias: from the next second on it is the median
            // over the still seconds so far (features/frames.py, still_bias)
            for axis in 0..<3 {
                var x = ((100 * n)..<(100 * n + 100)).map { gyro[$0][axis] }
                x.sort()
                let m = (x[49] + x[50]) / 2
                let at = stillMedians[axis].firstIndex { $0 > m } ?? stillMedians[axis].count
                stillMedians[axis].insert(m, at: at)
                let c = stillMedians[axis].count
                stillBias[axis] = c % 2 == 1 ? stillMedians[axis][c / 2] : (stillMedians[axis][c / 2 - 1] + stillMedians[axis][c / 2]) / 2
            }
        }

        // iOS's attitude at the second's middle: the first sample from then on
        let centre = Double(n) + 0.5
        if attitudeFlip == nil, flipVotes.n > 0 { attitudeFlip = flipVotes.keep > flipVotes.flip }
        if let flip = attitudeFlip {
            while attitude.count >= 2, attitude[0].t < centre { attitude.removeFirst() }
            if let a = attitude.first {
                f.attitude = single(flip ? quatConj(a.q) : a.q)
                f.magAccuracy = a.accuracy
            }
        }

        nextPrompt += 1
        // drop what no later second needs
        let keepAudio = nextPrompt * fs - d.chime.nwin - a16Base
        if keepAudio > fs { a16.removeFirst(keepAudio); a16Base += keepAudio }
        if 100 * nextPrompt - gyro.base > 500 { gyro.trim(before: 100 * nextPrompt) }
        if 100 * nextPrompt - rot.base > 500 { rot.trim(before: 100 * nextPrompt) }
        return f
    }

    /// Per axis.
    private func median(_ x: [SIMD3<Double>]) -> SIMD3<Double> {
        var out = SIMD3<Double>()
        for axis in 0..<3 {
            let s = x.map { $0[axis] }.sorted(), m = s.count
            out[axis] = m % 2 == 1 ? s[m / 2] : (s[m / 2 - 1] + s[m / 2]) / 2
        }
        return out
    }

    /// Whether the accelerometer line spectrum of second `nextLate` can be made.
    var lateReady: Bool {
        nextLate < nextPrompt && accel.count >= 100 * nextLate + d.accel.nwin - 206
    }

    /// The accelerometer line spectrum of second `nextLate`: 5.12 s centred on its middle.
    func makeAccelSpec() -> [Float] {
        let n = nextLate
        let start = 100 * n - 206
        for i in 0..<d.accel.nwin {
            let k = start + i
            accSeg[i] = k < 0 ? (firstMag ?? 1) : mag[max(k, accel.base) - accel.base]
        }
        accSeg.withUnsafeBufferPointer { accelSpec.db($0, into: &accDb) }
        accelRaw = accDb
        Filters.median(accDb, size: d.accel.median, into: &accMed)
        vDSP_vsub(accMed, 1, accDb, 1, &accDb, 1, vDSP_Length(accDb.count))
        var out = [Float](repeating: 0, count: accDb.count)
        Filters.maximum(accDb, size: d.accel.pool, into: &out)
        nextLate += 1
        let keepImu = 100 * nextLate - 300
        if keepImu - accel.base > 500 {
            mag.removeFirst(keepImu - accel.base)
            accel.trim(before: keepImu)
        }
        return out
    }

    private func chimes(_ n: Int, _ audio: UnsafeBufferPointer<Float>, _ f: inout Frame) {
        // STFT frames whose middle falls in this second
        let c = d.chime
        let lo = max(0, Int((Double(fs * n - c.nwin / 2) / Double(c.hop)).rounded(.up)))
        let hi = (fs * (n + 1) - c.nwin / 2 - 1) / c.hop
        var on = [0, 0], total = 0
        if hi >= lo {
            for i in lo...hi {
                let h = hop(i, audio)
                total += 1
                if h.open.filter({ $0 > c.db }).count >= c.min_partials { on[0] += 1 }
                // not the door-close chime: a horn, which has its partials but not its fundamental
                if h.close.filter({ $0 > c.db }).count >= c.min_partials, h.closeFund > c.fundamental_db { on[1] += 1 }
            }
        }
        // the ticks: the frames that end in each (by the last sample: none from after it)
        for i in 0..<10 {
            let end = fs / 10 * (10 * n + i)
            let first = max(0, (end - c.nwin + c.hop - 1) / c.hop), last = (end + fs / 10 - c.nwin - 1) / c.hop
            guard end + fs / 10 > c.nwin, first <= last else { continue }
            var t = (o1: -Float.infinity, o2: -Float.infinity, c1: -Float.infinity, c2: -Float.infinity, f: -Float.infinity)
            for k in first...last {
                let h = hop(k, audio), o = h.open.sorted(by: >), cl = h.close.sorted(by: >)
                t = (max(t.o1, o[0]), max(t.o2, o[1]), max(t.c1, cl[0]), max(t.c2, cl[1]), max(t.f, h.closeFund))
            }
            (f.ticks[i].openP1, f.ticks[i].openP2, f.ticks[i].closeP1, f.ticks[i].closeP2, f.ticks[i].closeFund) = (t.o1, t.o2, t.c1, t.c2, t.f)
        }
        let done = (fs * (n + 1) - c.nwin) / c.hop  // the next second's start after this
        hops = hops.filter { $0.key >= done }
        f.openChime = Float(on[0]) / Float(max(total, 1))
        f.closeChime = Float(on[1]) / Float(max(total, 1))
    }

    /// How far each of the chimes' partials stands out in one frame of their spectrum, dB.
    private struct ChimeHop {
        var open: [Float]  // all 0 if it is no door-open chime: a tone an octave below, whose even harmonics land on its partials
        let close: [Float]
        let closeFund: Float
    }

    private func hop(_ i: Int, _ audio: UnsafeBufferPointer<Float>) -> ChimeHop {
        if let h = hops[i] { return h }
        let c = d.chime, s = i * c.hop - a16Base
        chimeSpec.db(UnsafeBufferPointer(rebasing: audio[s..<(s + c.nwin)]), into: &chimeDb)
        var h = ChimeHop(open: c.open.map(prominence), close: c.close.map(prominence), closeFund: prominence(c.close_fundamental))
        if !c.open_veto.isEmpty, c.open_veto.allSatisfy({ prominence($0) > c.db }) { h.open = h.open.map { _ in 0 } }
        hops[i] = h
        return h
    }

    /// dB of the strongest bin at a partial over the median of the bins to either side.
    private func prominence(_ b: Model.Bins) -> Float {
        var peak = -Float.infinity
        for k in b.in where chimeDb[k] > peak { peak = chimeDb[k] }
        var side = b.side.map { chimeDb[$0] }
        side.sort()
        let m = side.count
        return peak - (m % 2 == 1 ? side[m / 2] : (side[m / 2 - 1] + side[m / 2]) / 2)
    }

    private func tone(_ n: Int, _ audio: UnsafeBufferPointer<Float>, _ f: inout Frame) {
        let t = d.tone
        let per = fs / t.hop!
        f.toneSpec = [Float](repeating: 0, count: t.bins)
        f.toneRaw = f.toneSpec
        for i in (per * n)..<(per * n + per) {
            let s = i * t.hop! - a16Base
            toneSpec.db(UnsafeBufferPointer(rebasing: audio[s..<(s + t.nwin)]), into: &toneDb)
            vDSP_vadd(f.toneRaw, 1, toneDb, 1, &f.toneRaw, 1, vDSP_Length(t.bins))
            Filters.median(toneDb, size: t.median, into: &toneMed)
            vDSP_vsub(toneMed, 1, toneDb, 1, &toneDb, 1, vDSP_Length(t.bins))
            Filters.maximum(toneDb, size: t.pool, into: &tonePool)
            vDSP_vadd(f.toneSpec, 1, tonePool, 1, &f.toneSpec, 1, vDSP_Length(t.bins))
        }
        var scale = 1 / Float(per)
        vDSP_vsmul(f.toneSpec, 1, &scale, &f.toneSpec, 1, vDSP_Length(t.bins))
        vDSP_vsmul(f.toneRaw, 1, &scale, &f.toneRaw, 1, vDSP_Length(t.bins))
    }
}

/// A motion sensor's samples, at whatever rate and however unevenly they come, on the model's
/// 100 Hz grid (sample k at time k / 100).
///
/// At about 100 Hz, which an iPhone records at and the model was fitted on, a grid point is
/// interpolated linearly between the samples either side, as the pipeline does (np.interp).
/// Samples that come faster (`fastHz` and up: a replay of an Android phone's recording) would
/// have everything above 50 Hz folded onto the frequencies the model reads that way, so there
/// a grid point is a low-pass filter's output instead: a windowed sinc over the samples within
/// `half` of it (features/frames.py, _low_pass_fast; the Android app's Resampler.kt). That
/// makes a grid point wait `half` for the samples after it.
private struct Resampler {
    private static let half = 0.08  // s, the filter's reach to either side
    private static let cutoff = 45.0  // Hz, where it is down to half: nearly nothing left above 60
    private static let fastHz = 150.0
    private static let recent = 16  // samples the rate is judged from
    private static let gap = 0.02  // s: with samples further apart than this in reach, not filtered

    private var samples: [(t: Double, v: SIMD3<Double>)] = []  // what grid points to come may need
    private(set) var out: [SIMD3<Double>] = []
    private(set) var base = 0  // the grid index of out[0]
    var count: Int { base + out.count }

    mutating func add(_ t: Double, _ v: SIMD3<Double>) {
        samples.append((t, v))
        let fast = isFast
        while true {
            let g = Double(count) * 0.01
            if g > t || (fast && g + Self.half > t) { break }
            out.append((fast ? filtered(g) : nil) ?? interpolated(g))
        }
        // kept: the samples in reach of the next grid point, the one before it, and those the rate is judged from
        let from = Double(count) * 0.01 - Self.half
        var drop = 0
        while samples.count - drop > Self.recent, samples[drop + 1].t < from { drop += 1 }
        if drop > 0 { samples.removeFirst(drop) }
    }

    subscript(i: Int) -> SIMD3<Double> { out[max(i, base) - base] }

    mutating func trim(before i: Int) {
        guard i > base else { return }
        out.removeFirst(min(i - base, out.count))
        base = i
    }

    private var isFast: Bool {
        guard samples.count >= Self.recent else { return false }
        let span = samples[samples.count - 1].t - samples[samples.count - Self.recent].t
        return span > 0 && Double(Self.recent - 1) / span >= Self.fastHz
    }

    /// np.interp: linear between samples, the first value held before it.
    private func interpolated(_ g: Double) -> SIMD3<Double> {
        var i = samples.count - 1  // the first sample at or after g (the last one is)
        while i > 0, samples[i - 1].t >= g { i -= 1 }
        let b = samples[i]
        guard i > 0 else { return b.v }
        let a = samples[i - 1]
        return b.t == a.t ? b.v : a.v + (b.v - a.v) * ((g - a.t) / (b.t - a.t))
    }

    /// The low-pass at g; nil where the samples don't cover its reach (the start, a gap).
    private func filtered(_ g: Double) -> SIMD3<Double>? {
        let lo = g - Self.half, hi = g + Self.half
        var sum = SIMD3<Double>(), weights = 0.0
        var reached = lo  // up to where there are samples
        for (i, s) in samples.enumerated() where s.t >= lo {
            if s.t - reached > Self.gap { return nil }
            reached = s.t
            if s.t > hi { break }
            // each sample stands for the time around it (they needn't be evenly spaced)
            let before = i > 0 ? samples[i - 1].t : s.t, after = i + 1 < samples.count ? samples[i + 1].t : s.t
            let w = Self.kernel(s.t - g) * (after - before)
            sum += s.v * w
            weights += w
        }
        return hi - reached > Self.gap || weights <= 0 ? nil : sum / weights
    }

    /// A sinc with its cutoff at `cutoff`, under a Hann window.
    private static func kernel(_ x: Double) -> Double {
        let a = 2 * Double.pi * cutoff * x
        return (abs(a) < 1e-9 ? 1 : sin(a) / a) * (0.5 + 0.5 * cos(Double.pi * x / half))
    }
}
