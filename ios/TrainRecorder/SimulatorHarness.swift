import Foundation

#if targetEnvironment(simulator)
/// For trying the end of a ride in the simulator, which has no motion sensors to record
/// one: `-finishride <recording id>` takes a recording already in the app's Documents
/// (bin/ios-sim-ride copies it there) as if it had just been recorded. The engine runs over
/// it flat out (as a replay does), then the recorder's own end-of-ride steps run on what it
/// believed at the end: the sufficient statistics are written where sharing finds them, and
/// meta.json's `inferred` is rewritten (Recorder.saveStats, Recorder.inferred). The caller
/// then hands the ride to the store as the recorder would (ContentView.rideEnded), which
/// shares it if sharing is on.
///
/// Progress goes to Documents/finishride.log, one line per step, for scripts to wait on.
@MainActor
enum FinishRide {
    static func run(_ recording: Recording) async throws {
        log("start \(recording.id)")
        let model = try SharedModel.result.get()
        let dir = recording.url
        let metaURL = dir.appendingPathComponent("meta.json")
        guard var meta = try JSONSerialization.jsonObject(with: Data(contentsOf: metaURL)) as? [String: Any],
              let startedUptime = meta["started_uptime_s"] as? Double,
              let startedUnix = meta["started_unix_s"] as? Double
        else { throw ReplayFailure(errorDescription: "This recording's meta.json is incomplete.") }

        let final = try await Task.detached(priority: .userInitiated) { () throws -> LiveInference.FinalSnapshot in
            let source = try FileSource(dir)
            let engine = InferenceEngine(model: model, deviceMotion: source.deviceMotion,
                                         timetable: Schedule.timetable(SharedModel.schedule, startedUnix: source.startedUnix, model: model))
            var last: Belief?
            for second in 0..<Int(source.duration) {
                source.feed(second, into: engine.features)
                while let b = engine.processNext() { last = b }
            }
            let t = Date()
            let trajectory = engine.smoothedTrajectory()
            let t1 = Date()
            let stats = engine.sufficientStats()
            let t2 = Date()
            FinishRide.logOff("smoothing \(String(format: "%.2f", t1.timeIntervalSince(t))) s, stats \(String(format: "%.2f", t2.timeIntervalSince(t1))) s")
            return LiveInference.FinalSnapshot(belief: last, trajectory: trajectory, stats: stats)
        }.value
        log("inferred \(final.belief?.stops ?? 0) stops, trajectory \(final.trajectory?.speedMps.count ?? 0) samples, "
            + "stats \(final.stats?.steps.count ?? 0) s")

        Recorder.saveStats(final, id: recording.id, dir: dir, started: (startedUptime, startedUnix))
        meta["inferred"] = Recorder.inferred(final.belief, final, started: (startedUptime, startedUnix),
                                             tripOverride: (meta["ride"] as? [String: Any])?["trip_number"] as? Int)
        let data = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: metaURL, options: .atomic)
        let bytes = (try? RideStore.posteriorURL(for: recording.id).resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        log("saved stats \(bytes) bytes")
    }

    nonisolated static func logOff(_ line: String) { DispatchQueue.main.async { log(line) } }

    static func log(_ line: String) {
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("finishride.log")
        let text = line + "\n"
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile()
            h.write(Data(text.utf8))
            try? h.close()
        } else {
            try? Data(text.utf8).write(to: url)
        }
    }
}
#endif
