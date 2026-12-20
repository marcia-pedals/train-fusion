import AVFoundation
import CryptoKit
import Foundation
import Observation
import simd

/// What a screen shows: the latest belief.
@MainActor
@Observable
final class InferenceStore {
    private(set) var belief: Belief?
    var message: String?
    /// The acceleration dial between beliefs: fed by whatever feeds the engine.
    nonisolated let dial = LiveDial()

    func publish(_ beliefs: [Belief]) {
        if let last = beliefs.last {
            belief = last
            dial.believe(last.accelDial)
        }
    }

    /// dial: false when whoever feeds the dial has started it over already (a replay).
    func reset(dial: Bool = true) {
        belief = nil
        message = nil
        if dial { self.dial.reset() }
    }
}

enum SharedModel {
    private static let loaded: Result<(model: Model, hash: String), Error> = Result {
        guard let url = Bundle.main.url(forResource: "model", withExtension: "json") else {
            throw CocoaError(.fileNoSuchFile, userInfo: [NSLocalizedDescriptionKey: "model.json is not in the app bundle"])
        }
        let data = try Data(contentsOf: url)
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        return (try JSONDecoder().decode(Model.self, from: data), hash)
    }
    /// Loaded once (about a megabyte of JSON).
    static let result: Result<Model, Error> = loaded.map { $0.model }
    /// SHA-256 hex digest of the bundled model.json.
    static let hash: String? = try? loaded.get().hash
    /// The timetable the app was built with (gtfs.json, from app/export.py), loaded once;
    /// nil if it isn't in the bundle: the station layer then knows no stop patterns.
    static let schedule: Schedule? = Bundle.main.url(forResource: "gtfs", withExtension: "json").flatMap { try? Schedule.load($0) }

    /// The GTFS trip named `trip` on the service day of a ride that started at `startedUnix`:
    /// its stations and when it is scheduled to leave each (Unix s), in travel order; nil if
    /// there is none.
    static func departures(trip: Int, startedUnix: Double) -> [(station: String, time: Double)]? {
        guard let schedule, case .success(let model) = result,
              let t = schedule.trip(named: String(trip), at: startedUnix, model: model) else { return nil }
        return zip(t.stops, t.departures).map { (model.track.stations[$0], $1) }
    }
}

/// Inference alongside a recording in progress. The sensor callbacks only append to
/// buffers under a lock; once a second a timer on a utility queue drains them, runs the
/// model for whatever seconds are complete, and publishes the newest belief.
final class LiveInference: @unchecked Sendable {
    private let store: InferenceStore
    private let dial: LiveDial
    private let t0: Double
    private let queue = DispatchQueue(label: "inference", qos: .utility)
    private let lock = NSLock()
    private var engine: InferenceEngine?
    private var timer: DispatchSourceTimer?

    private var audio: [(t: Double?, x: [Float])] = []
    private var accel: [(Double, SIMD3<Double>)] = []
    private var gyro: [(Double, SIMD3<Double>)] = []
    private var fused: [(t: Double, q: Quat, rate: SIMD3<Double>, gravity: SIMD3<Double>, accuracy: Int)] = []
    private var badAudio = false

    @MainActor
    init(store: InferenceStore, startedUptime: Double, startedUnix: Double) {
        self.store = store
        dial = store.dial
        t0 = startedUptime
        store.reset()
        switch SharedModel.result {
        case .success(let model):
            engine = InferenceEngine(model: model, timetable: Schedule.timetable(SharedModel.schedule, startedUnix: startedUnix, model: model))
        case .failure(let error): store.message = "No model: \(error.localizedDescription)"
        }
        guard engine != nil else { return }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 1, repeating: 1, leeway: .milliseconds(200))
        timer.setEventHandler { [weak self] in self?.pump() }
        timer.resume()
        self.timer = timer
    }

    struct FinalSnapshot: Sendable {
        let belief: Belief?
        let trajectory: InferenceEngine.Trajectory?
        let stats: InferenceEngine.SufficientStats?
    }

    func stop() {
        timer?.cancel()
        timer = nil
    }

    /// Cancels the timer, drains remaining buffered samples, and computes the final smoothed
    /// 0.5 Hz trajectory and exact Layer 1 sufficient statistics on the inference queue
    /// (smoothing an hour takes a second or so: not on the main thread).
    func finish() async -> FinalSnapshot {
        timer?.cancel()
        timer = nil
        return await withCheckedContinuation { done in
            queue.async { done.resume(returning: self.finalSnapshot()) }
        }
    }

    /// The same, waiting for it: for when the app is being terminated and can't wait for
    /// anything to come back later.
    func finishNow() -> FinalSnapshot {
        timer?.cancel()
        timer = nil
        return queue.sync { finalSnapshot() }
    }

    /// On the inference queue.
    private func finalSnapshot() -> FinalSnapshot {
        let (beliefs, _) = drain()
        guard let engine else { return FinalSnapshot(belief: beliefs.last, trajectory: nil, stats: nil) }
        return FinalSnapshot(
            belief: beliefs.last,
            trajectory: engine.smoothedTrajectory(),
            stats: engine.sufficientStats()
        )
    }

    // MARK: from the capture threads

    func audio(_ buffer: AVAudioPCMBuffer, uptime: Double?) {
        guard let data = buffer.floatChannelData, buffer.format.sampleRate == 48000 else {
            lock.lock(); badAudio = true; lock.unlock()
            return
        }
        let x = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
        lock.lock()
        audio.append((uptime.map { $0 - t0 }, x))
        lock.unlock()
    }

    func accel(_ t: Double, _ x: Double, _ y: Double, _ z: Double) {
        dial.addAccel(t - t0, SIMD3(x, y, z))
        lock.lock(); accel.append((t - t0, SIMD3(x, y, z))); lock.unlock()
    }

    func gyro(_ t: Double, _ x: Double, _ y: Double, _ z: Double) {
        lock.lock(); gyro.append((t - t0, SIMD3(x, y, z))); lock.unlock()
    }

    /// One sample of iOS's device motion: attitude (x, y, z, w), rotation rate with the
    /// gyro's bias out, gravity, and the magnetometer's calibration accuracy.
    func deviceMotion(_ t: Double, attitude: Quat, rotationRate: SIMD3<Double>, gravity: SIMD3<Double>, magAccuracy: Int) {
        dial.addRate(t - t0, rotationRate)
        lock.lock(); fused.append((t - t0, attitude, rotationRate, gravity, magAccuracy)); lock.unlock()
    }

    // MARK: on the inference queue

    private func drain() -> (beliefs: [Belief], badAudio: Bool) {
        guard let engine else { return ([], false) }
        lock.lock()
        let (a, ac, gy, fu, bad) = (audio, accel, gyro, fused, badAudio)
        audio.removeAll(keepingCapacity: true); accel.removeAll(keepingCapacity: true); gyro.removeAll(keepingCapacity: true)
        fused.removeAll(keepingCapacity: true)
        lock.unlock()
        let f = engine.features
        for chunk in a { chunk.x.withUnsafeBufferPointer { f.addAudio48k($0, at: chunk.t) } }
        for s in ac { f.addAccel(s.0, s.1) }
        for s in gy { f.addGyro(s.0, s.1) }
        for s in fu { f.addDeviceMotion(s.t, attitude: s.q, rotationRate: s.rate, gravity: s.gravity, magAccuracy: s.accuracy) }
        return (engine.process(), bad)
    }

    private func pump() {
        let (beliefs, bad) = drain()
        let store = store
        if !beliefs.isEmpty || bad {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    store.publish(beliefs)
                    if bad { store.message = "Inference needs 48 kHz audio from the phone's own microphone." }
                }
            }
        }
    }
}

/// What the replay loop reads as it goes, so that pausing, changing speed and skipping
/// take effect straight away.
final class ReplayControl: @unchecked Sendable {
    enum Command { case nextStop, previousStop, restart }

    private let lock = NSLock()
    private var _paused = false
    private var _speed: Double? = 16
    private var command: Command?

    var paused: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _paused }
        set { lock.lock(); _paused = newValue; lock.unlock() }
    }

    /// Recording seconds per second; nil = as fast as it goes.
    var speed: Double? {
        get { lock.lock(); defer { lock.unlock() }; return _speed }
        set { lock.lock(); _speed = newValue; lock.unlock() }
    }

    func send(_ c: Command) { lock.lock(); command = c; lock.unlock() }
    var hasCommand: Bool { lock.lock(); defer { lock.unlock() }; return command != nil }
    func takeCommand() -> Command? { lock.lock(); defer { lock.unlock() }; let c = command; command = nil; return c }
}

/// Plays an existing recording through the same engine, at a chosen speed, to try the
/// model without being on a train.
@MainActor
@Observable
final class ReplayPlayer {
    private(set) var recording: Recording?  // what is loaded
    private(set) var paused = false
    private(set) var atEnd = false
    private(set) var position = 0  // seconds into the recording
    /// Recording seconds per second; 0 = as fast as it goes.
    var speed = 16.0 { didSet { control.speed = speed > 0 ? speed : nil } }
    let store = InferenceStore()
    private let control = ReplayControl()
    private var task: Task<Void, Never>?

    var playing: Bool { recording != nil && !paused && !atEnd }

    /// Load `recording` and play it from the beginning. `dump`: also write every second's
    /// features and belief to Documents/replay_dump/<id>.jsonl.
    func play(_ recording: Recording, dump: Bool = false) {
        exit()
        store.reset()
        self.recording = recording
        control.paused = false
        control.speed = speed > 0 ? speed : nil
        _ = control.takeCommand()
        let (control, dial) = (control, store.dial)
        task = Task.detached(priority: .utility) { [weak self] in
            do {
                try await Replay.run(recording, control: control, dump: dump, dial: dial) { update in
                    await MainActor.run {
                        guard let self, self.recording?.id == recording.id else { return }
                        if update.restarted { self.store.reset(dial: false) }
                        self.store.publish(update.beliefs)
                        self.position = update.second
                        self.atEnd = update.atEnd
                    }
                }
            } catch is CancellationError {
            } catch {
                await MainActor.run { self?.store.message = "Replay failed: \(error.localizedDescription)" }
            }
        }
    }

    /// Pause / resume; at the end, start over.
    func toggle() {
        guard recording != nil else { return }
        if atEnd {
            paused = false
            control.paused = false
            control.send(.restart)
        } else {
            paused.toggle()
            control.paused = paused
        }
    }

    /// Skip to the next stop the model finds (or the end of the recording).
    func nextStop() { control.send(.nextStop) }

    /// Back to the latest stop before now (or the beginning).
    func previousStop() { control.send(.previousStop) }

    /// Leave replay altogether.
    func exit() {
        task?.cancel()
        task = nil
        recording = nil
        (paused, atEnd, position) = (false, false, 0)
    }
}

enum Replay {
    struct Update: Sendable {
        var beliefs: [Belief]
        var second: Int
        var restarted = false  // the beliefs start over from the beginning of the recording
        var atEnd = false
    }

    private enum Target { case stops(Int), second(Int) }

    /// Runs until cancelled: plays to the end at the control's speed, obeys its commands,
    /// and at the end waits for more. The model only runs forwards, so going back means
    /// starting over and running flat out to the place (a whole ride takes a few seconds).
    static func run(_ recording: Recording, control: ReplayControl, dump: Bool, dial: LiveDial? = nil,
                    report: (Update) async -> Void) async throws {
        let model = try SharedModel.result.get()
        let source: ReplaySource = try isSample(recording.url) ? SampleRide(model: model) : FileSource(recording.url)
        let duration = source.duration

        // -causal, -exact: without what the pipeline has differently, to compare (app/compare.py)
        let arguments = ProcessInfo.processInfo.arguments
        let options: InferenceEngine.Options = arguments.contains("-exact") ? .exact : arguments.contains("-causal") ? .causal : .init()
        let out = try dump ? ReplayDump(
            folder: FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("replay_dump"),
            id: recording.id) : nil
        func makeEngine() -> InferenceEngine {
            let engine = InferenceEngine(model: model, options: options, deviceMotion: source.deviceMotion,
                                         timetable: Schedule.timetable(SharedModel.schedule, startedUnix: source.startedUnix, model: model))
            out?.attach(engine)
            if let dial {
                engine.features.onAccel = { dial.addAccel($0, $1) }
                engine.features.onRotationRate = { dial.addRate($0, $1) }
            }
            return engine
        }

        var engine = makeEngine()
        var second = 0
        var unsent: [Belief] = []
        var restarted = false
        var stops = 0  // heard so far in this pass
        var stopTimes: [Int] = []  // when each was heard, over all passes
        var target: Target?  // running flat out towards this

        func restart() {
            engine = makeEngine()
            dial?.reset()
            source.rewind()
            (second, stops) = (0, 0)
            unsent.removeAll()
            restarted = true
        }

        while true {
            try Task.checkCancellation()
            switch control.takeCommand() {
            case .nextStop: target = .stops(stops + 1)
            case .previousStop:
                let t = stopTimes.last { $0 < second - 5 } ?? 0
                restart()
                target = .second(t)
            case .restart:
                restart()
                target = nil
            case nil: break
            }
            if Double(second) >= duration {  // the end: say so, and wait for a command
                target = nil
                await report(Update(beliefs: unsent, second: second, restarted: restarted, atEnd: true))
                unsent.removeAll(); restarted = false
                while !control.hasCommand {
                    try Task.checkCancellation()
                    try await Task.sleep(nanoseconds: 100_000_000)
                }
                continue
            }
            let tick = Clock.uptime()
            source.feed(second, into: engine.features)
            // the dial shows this second's samples over the time the second is given
            dial?.play(from: Double(second), until: Double(second + 1), at: tick, speed: target == nil ? control.speed : nil)
            second += 1

            while let b = engine.processNext() {
                unsent.append(b)
                if b.stops > stops {
                    stops = b.stops
                    if b.second > (stopTimes.last ?? -1) { stopTimes.append(b.second) }
                }
                out?.write(b, engine)
            }
            var arrived = false
            switch target {
            case .stops(let k): arrived = stops >= k
            case .second(let t): arrived = second >= t
            case nil: break
            }
            if arrived { target = nil }
            let speed = control.speed
            // the screen needs no more than a few updates a second, however fast this runs
            if arrived || (target == nil && speed != nil) || second % 20 == 0 {
                await report(Update(beliefs: unsent, second: second, restarted: restarted))
                unsent.removeAll(keepingCapacity: true); restarted = false
            }
            if target == nil {
                if let speed {
                    let wait = 1 / speed - (Clock.uptime() - tick)
                    if wait > 0 { try await Task.sleep(nanoseconds: UInt64(wait * 1e9)) }
                }
                while control.paused, !control.hasCommand {
                    try Task.checkCancellation()
                    try await Task.sleep(nanoseconds: 100_000_000)
                }
            }
        }
    }

    /// Whether the recording in `dir` is the generated sample ride (its meta.json says so).
    static func isSample(_ dir: URL) -> Bool {
        guard let meta = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("meta.json")))) as? [String: Any]
        else { return false }
        return meta["sample"] as? Bool == true
    }
}
