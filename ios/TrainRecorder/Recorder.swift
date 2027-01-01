import AVFoundation
import Observation
import UIKit

/// Which car and where in it, and the trip if the rider overrode the one the model infers,
/// as typed in. Saved in meta.json; the model doesn't look at it (the stops card shows the
/// trip override in place of the inferred trip).
struct RideInfo: Equatable {
    enum Position: String, CaseIterable { case unspecified, upper, lower, vestibule }
    /// Which end of the car, along the line.
    enum End: String, CaseIterable {
        case unspecified, north, middle, south

        /// nil for unspecified.
        var label: String? {
            switch self {
            case .unspecified: nil
            case .north: "Northern side"
            case .middle: "Middle"
            case .south: "Southern side"
            }
        }
    }

    var trip: Int?
    var car: Int?
    var position: Position = .unspecified
    var end: End = .unspecified

    /// Whether the car sheet offers this level with this side: the vestibules are at the
    /// cars' ends, so it greys out Vestibule while Middle is chosen and Middle while Vestibule
    /// is. Only the sheet asks; meta.json and the API still take a middle vestibule.
    static func fits(position: Position, end: End) -> Bool {
        !(position == .vestibule && end == .middle)
    }

    /// nil when nothing is set.
    var orNil: RideInfo? { self == RideInfo() ? nil : self }

    /// What's wrong with a typed trip number, or nil.
    static func problem(trip: String) -> String? {
        let digits = !trip.isEmpty && trip.allSatisfy { $0.isASCII && $0.isNumber }
        guard digits, trip.count == 3, "134569".contains(trip.first!) else {
            return "A trip number has 3 digits and starts with 1, 3, 4, 5, 6 or 9."
        }
        return nil
    }

    /// What's wrong with a typed car number, or nil. Deliberately loose: the exact set of
    /// car numbers changes with the fleet.
    static func problem(car: String) -> String? {
        let digits = !car.isEmpty && car.allSatisfy { $0.isASCII && $0.isNumber }
        guard digits, car.count == 3 || car.count == 4, car.first == "3" else {
            return "A car number has 3 or 4 digits and starts with 3."
        }
        return nil
    }
}

/// One recording at a time: audio + motion sensors + barometer + clock log, into
/// Documents/recordings/<id>/. docs/recorder.md describes the files.
@MainActor
@Observable
final class Recorder {
    /// The version and build number, "0.1 (3)".
    static let appVersion: String = {
        let info = Bundle.main.infoDictionary ?? [:]
        return "\(info["CFBundleShortVersionString"] ?? "?") (\(info["CFBundleVersion"] ?? "?"))"
    }()

    struct Live {
        var audio = AudioCapture.Status()
        var accelSamples = 0
        var gyroSamples = 0
        var magSamples = 0
        var baroSamples = 0
        var fusedSamples = 0
        var ntp: NTPSample?
    }

    private(set) var activeID: String?
    private var startingID: String?  // while it starts: its directory is there already
    /// The recording in progress or being started, which isn't a ride yet.
    var currentID: String? { activeID ?? startingID }
    private(set) var startedAt: Date?
    private(set) var live = Live()
    private(set) var busy = false  // starting or stopping
    private(set) var stopping = false  // stopped, and saving what it inferred
    private(set) var starting = false  // asking for permissions, starting the sensors
    var error: String?
    /// Microphone access was refused: nothing can be recorded (the Measure screen says so,
    /// with a way to Settings).
    private(set) var microphoneDenied = false
    /// Car (and where in it) of the recording in progress (or, typed in before starting,
    /// of the next one). Set with `setRide`.
    private(set) var ride: RideInfo?
    /// When the rider marked the wheels starting or stopping (the Labels tab), uptime seconds,
    /// in order. Saved in meta.json at every change.
    private(set) var wheelTimes: [Double] = []
    /// What the model believes about the recording in progress (Inference/).
    let inference = InferenceStore()

    @ObservationIgnored private var dir: URL?
    @ObservationIgnored private var started = (uptime: 0.0, unix: 0.0)
    @ObservationIgnored private var audio: AudioCapture?
    @ObservationIgnored private var motion: MotionCapture?
    @ObservationIgnored private var clock: ClockLog?
    @ObservationIgnored private var poll: Timer?
    @ObservationIgnored private var live_: LiveInference?

    var isRecording: Bool { activeID != nil }

    init() {
        // Swiped away while recording: close the files properly (an .m4a that isn't
        // closed can't be played).
        NotificationCenter.default.addObserver(
            forName: UIApplication.willTerminateNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.stopNow() }
        }
    }

    func start() async {
        guard !isRecording, !busy else { return }
        (busy, starting) = (true, true)
        defer { (busy, starting, startingID) = (false, false, nil) }
        error = nil
        microphoneDenied = !(await AVAudioApplication.requestRecordPermission())
        guard !microphoneDenied else { return }
        // (no Motion & Fitness question: the barometer is opt-in, from Settings)

        let now = Clock.now()
        let id = RecordingID.make(Date(timeIntervalSince1970: now.unix))
        let dir = RideStore.root.appendingPathComponent(id)
        startingID = id
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            RideStore.root.excludeFromBackup()
            let clock = try ClockLog(dir: dir)
            let motion = try MotionCapture(dir: dir)
            let audio = AudioCapture(dir: dir)
            // the model runs alongside, fed from the same callbacks that write the files
            let inference = LiveInference(store: self.inference, startedUptime: now.uptime, startedUnix: now.unix)
            audio.onBuffer = { [inference] buffer, uptime in inference.audio(buffer, uptime: uptime) }
            motion.inference = inference
            do {
                // Off the main thread: starting the audio hardware can take a moment.
                try await Task.detached { try audio.start() }.value
            } catch {
                clock.stopNow()
                motion.stop()
                inference.stop()
                throw error
            }
            motion.start()
            (self.clock, self.motion, self.audio, self.live_) = (clock, motion, audio, inference)
        } catch {
            try? FileManager.default.removeItem(at: dir)
            self.error = "Couldn't start: \(error.localizedDescription)"
            return
        }
        self.dir = dir
        started = now
        startedAt = Date(timeIntervalSince1970: now.unix)
        activeID = id
        live = Live()
        wheelTimes = []
        writeMeta(ended: nil)  // so a recording that never gets stopped is still described

        poll = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refreshLive() }
        }
    }

    /// Looks again at what was refused, without asking: at launch, and on coming back to
    /// the app (perhaps from Settings). What hasn't been asked yet doesn't count as refused.
    func checkPermissions() {
        microphoneDenied = AVAudioApplication.shared.recordPermission == .denied
    }

    func setRide(_ ride: RideInfo?) {
        self.ride = ride?.orNil
        writeMeta(ended: nil)  // nothing happens if no recording is in progress yet
    }

    /// The wheels started or stopped at `uptime`.
    func markWheel(_ uptime: Double) {
        guard isRecording else { return }
        wheelTimes.append(uptime)
        wheelTimes.sort()
        writeMeta(ended: nil)
    }

    /// wheelTimes in seconds into the recording.
    var wheelSeconds: [Double] { wheelTimes.map { $0 - started.uptime } }

    /// Forgets wheelTimes[index].
    func deleteWheel(at index: Int) {
        guard isRecording, wheelTimes.indices.contains(index) else { return }
        wheelTimes.remove(at: index)
        writeMeta(ended: nil)
    }

    func stop() async {
        guard isRecording, !busy else { return }
        (busy, stopping) = (true, true)
        defer { (busy, stopping) = (false, false) }
        audio?.stop()
        motion?.stop()
        await clock?.stop(finalNTP: true)
        poll?.invalidate()
        let final = await live_?.finish()
        finish(final)
    }

    private func stopNow() {
        guard isRecording else { return }
        audio?.stop()
        motion?.stop()
        clock?.stopNow()
        poll?.invalidate()
        finish(live_?.finishNow())
    }

    private func finish(_ final: LiveInference.FinalSnapshot?) {
        guard isRecording else { return }
        if let belief = final?.belief { inference.publish([belief]) }
        if let id = activeID { Self.saveStats(final, id: id, dir: dir, started: started) }
        writeMeta(ended: Clock.now(), final: final)
        (poll, audio, motion, clock, dir, live_) = (nil, nil, nil, nil, nil, nil)
        activeID = nil
        startedAt = nil
        ride = nil  // the next recording is another train
        wheelTimes = []
    }

    private func refreshLive() {
        guard let audio, let motion else { return }
        live = Live(audio: audio.status, accelSamples: motion.accelCount,
                    gyroSamples: motion.gyroCount, magSamples: motion.magCount,
                    baroSamples: motion.baroCount, fusedSamples: motion.fusedCount, ntp: clock?.latestNTP)
    }

    /// Writes the final snapshot's Layer 1 sufficient statistics where the ride's sharing
    /// finds them (RideStore.posteriorURL), timed by the recording's NTP offset if it has one.
    static func saveStats(_ final: LiveInference.FinalSnapshot?, id: String, dir: URL?, started: (uptime: Double, unix: Double)) {
        guard let stats = final?.stats else { return }
        let startedUnix = dir.flatMap { Ride.ntpOffset($0) }.map { started.uptime + $0 } ?? started.unix
        try? SufficientStatsWriter.write(stats, modelHash: SharedModel.hash, startedUnix: startedUnix,
                                         to: RideStore.posteriorURL(for: id))
    }

    /// What the model believed when the recording was stopped: the stops it found, when
    /// the train stood, left, and the doors opened and closed at each (the start of each chime),
    /// its best guess at the stations and when the trip was scheduled to leave each, the
    /// 0.5 Hz smoothed trajectory, and the trip. Null if it never ran.
    private func inferred(_ final: LiveInference.FinalSnapshot?) -> Any {
        Self.inferred(final?.belief ?? inference.belief, final, started: started, tripOverride: ride?.trip)
    }

    /// meta.json's `inferred`, for a recording that started at `started`. Each stop's
    /// scheduled departure is from the trip typed in over the inferred one, if there is one
    /// (as the stops table shows it), else from the inferred trip.
    static func inferred(_ belief: Belief?, _ final: LiveInference.FinalSnapshot?,
                         started: (uptime: Double, unix: Double), tripOverride: Int?) -> Any {
        guard let belief else { return NSNull() }
        let startedUptime = started.uptime
        let schedule = tripOverride.map { SharedModel.departures(trip: $0, startedUnix: started.unix) ?? [] } ?? belief.schedule
        let scheduled = Dictionary(schedule.map { ($0.station, $0.time) }, uniquingKeysWith: { a, _ in a })
        let best = belief.stations.first
        let trajectory: Any = final?.trajectory.map { tr in
            [
                "started_uptime_s": startedUptime,
                "step_s": tr.stepS,
                "speed_mps": tr.speedMps,
                "position_m": tr.positionM ?? NSNull(),
            ] as [String: Any]
        } ?? NSNull()
        return [
            "model_hash": SharedModel.hash ?? NSNull(),
            "direction": best.map { $0.southbound ? "southbound" : "northbound" } ?? NSNull(),
            "station_confidence": best?.p ?? NSNull(),  // of the last stop's station and the direction
            "stops": belief.stopLog.map { stop in
                [
                    "station": stop.station ?? NSNull(),
                    "stopped_uptime_s": startedUptime + Double(stop.stood),
                    "left_uptime_s": stop.left.map { startedUptime + Double($0) } ?? NSNull(),
                    "doors_opened_uptime_s": stop.opened.map { startedUptime + Double($0) } ?? NSNull(),
                    "doors_closed_uptime_s": stop.closed.map { startedUptime + Double($0) } ?? NSNull(),
                    "scheduled_departure_unix_s": stop.station.flatMap { scheduled[$0] } ?? NSNull(),
                    "instance": stop.instance?.shifted(by: startedUptime).meta ?? NSNull(),
                ] as [String: Any]
            },
            "trajectory": trajectory,
            "trip": ["status": belief.trip.status, "name": belief.trip.name ?? NSNull()] as [String: Any],
        ] as [String: Any]
    }

    private func writeMeta(ended: (uptime: Double, unix: Double)?, final: LiveInference.FinalSnapshot? = nil) {
        guard let dir, let id = activeID else { return }
        var system = utsname()
        uname(&system)
        let model = withUnsafeBytes(of: &system.machine) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
        let meta: [String: Any] = [
            "format_version": 1,
            "id": id,
            "complete": ended != nil,
            "started_uptime_s": started.uptime,
            "started_unix_s": started.unix,
            "ended_uptime_s": ended?.uptime ?? NSNull(),
            "ended_unix_s": ended?.unix ?? NSNull(),
            "device_model": model,
            "ios_version": UIDevice.current.systemVersion,
            "app_version": Self.appVersion,
            "ntp_server": NTP.server,
            "audio": audio?.meta ?? [:],
            "motion": motion?.meta ?? [:],
            "inferred": ended == nil ? NSNull() : inferred(final),
            "wheel_start_stop_uptime_s": wheelTimes,
            // typed in by the rider; null if they didn't
            "ride": ride.map {
                ["trip_number": $0.trip ?? NSNull(), "car_number": $0.car ?? NSNull(), "car_position": $0.position.rawValue,
                 "car_end": $0.end.rawValue] as [String: Any]
            } ?? NSNull(),
        ]
        if let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: dir.appendingPathComponent("meta.json"), options: .atomic)
        }
    }
}
