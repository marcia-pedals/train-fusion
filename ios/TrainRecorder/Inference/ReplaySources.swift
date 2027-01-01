import AVFoundation
import Foundation
import simd

struct ReplayFailure: LocalizedError { let errorDescription: String? }

/// Where a replay's sensor streams come from: a recording's files, or the sample ride.
protocol ReplaySource: AnyObject {
    /// Seconds.
    var duration: Double { get }
    /// Whether it feeds iOS's device motion (older recordings have none).
    var deviceMotion: Bool { get }
    /// When it started (Unix s), which says which trains were running; nil: not a real ride.
    var startedUnix: Double? { get }
    /// Feed one second of every stream (seconds are asked for in order from 0, and again
    /// from 0 after `rewind`).
    func feed(_ second: Int, into f: FeatureExtractor)
    func rewind()
}

/// A recording's files: its audio and the sensors' .csv.gz.
///
/// The audio is put on the recording's clock as the pipeline puts it
/// (phone-sensor-fusion/common/recording.py, audio_runs): audio_timing.csv.gz says when each
/// buffer was captured; buffers captured back to back make a run, placed at the median of
/// the times its buffers imply, and where capture stopped between runs there is silence.
final class FileSource: ReplaySource {
    let duration: Double
    var deviceMotion: Bool { !fused.isEmpty }
    let startedUnix: Double?
    private let t0: Double
    /// A run: the decoded file's frames [frame, end) go at `at` and on, in 48 kHz samples since `audioStart`.
    private struct Run { let frame: Int; let end: Int; let at: Int }
    private let runs: [Run]
    private let audioStart: Double  // recording time of the first sample fed
    private var chunk = [Float](repeating: 0, count: 48000)
    private static let assumedDelay = 2112  // frames AVAudioFile takes an AAC encoder's delay to be
    private static let jump = 0.005  // s: buffers whose timing disagrees by more than this are a new run
    private let file: AVAudioFile
    private let buffer: AVAudioPCMBuffer
    private let accel: [Double], gyro: [Double], fused: [Double]
    private var (ia, ig, ifu) = (0, 0, 0)
    private static let fusedColumns = 12

    init(_ dir: URL) throws {
        guard let meta = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("meta.json")))) as? [String: Any],
              let t0 = meta["started_uptime_s"] as? Double,
              let segment = ((meta["audio"] as? [String: Any])?["segments"] as? [[String: Any]])?.first,
              let name = segment["file"] as? String, let audioStart = segment["first_frame_uptime_s"] as? Double
        else { throw ReplayFailure(errorDescription: "This recording's meta.json is incomplete.") }
        self.t0 = t0
        startedUnix = Self.unixMinusUptime(dir).map { $0 + t0 }
        duration = ((meta["ended_uptime_s"] as? Double) ?? t0) - t0
        file = try AVAudioFile(forReading: dir.appendingPathComponent(name))
        guard file.processingFormat.sampleRate == 48000,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 48000)
        else { throw ReplayFailure(errorDescription: "Replay needs 48 kHz audio.") }
        self.buffer = buffer
        // segment, frame, frames, uptime_s: the first segment's buffers
        let latency = ((meta["audio"] as? [String: Any])?["input_latency_s"] as? Double) ?? 0
        var rows: [(frame: Int, implied: Double)] = []  // each buffer's frame, and when it implies frame 0 was
        let timing = GzipCSV.read(dir.appendingPathComponent("audio_timing.csv.gz"), columns: [0, 1, 3])
        for i in stride(from: 0, to: timing.count - 2, by: 3) where timing[i] == 0 {
            rows.append((Int(timing[i + 1]), timing[i + 2] - timing[i + 1] / 48000 - (t0 + latency)))
        }
        var found: [(frame: Int, end: Int, t: Double)] = []
        var a = 0
        while a < rows.count {
            var b = a + 1
            while b < rows.count, abs(rows[b].implied - rows[b - 1].implied) <= Self.jump { b += 1 }
            let implied = rows[a..<b].map(\.implied).sorted(), c = implied.count
            let median = c % 2 == 1 ? implied[c / 2] : (implied[c / 2 - 1] + implied[c / 2]) / 2
            found.append((rows[a].frame, b < rows.count ? rows[b].frame : Int(file.length) + 4096, median + Double(rows[a].frame) / 48000))
            a = b
        }
        if found.isEmpty { found = [(0, Int(file.length) + 4096, audioStart - t0)] }  // (no timing: as one run)
        let first = found.map(\.t).min()!
        self.audioStart = first
        // An AAC file starts with the encoder's delay, which a decoder drops: AVAudioFile drops
        // 2112 frames, whatever the encoder's delay was. Where the recorder wrote another delay
        // (encoder_delay_frames), the file's frame k is therefore the audio's frame k + skew.
        let skew = (segment["encoder_delay_frames"] as? Int).map { Self.assumedDelay - $0 } ?? 0
        let length = Int(file.length)
        runs = found.map {
            let from = max($0.frame - skew, 0)
            return Run(frame: from, end: min($0.end - skew, length),
                       at: Int((($0.t - first) * 48000).rounded()) + from + skew - $0.frame)
        }
        accel = GzipCSV.read(dir.appendingPathComponent("accel.csv.gz"), columns: [0, 1, 2, 3])
        gyro = GzipCSV.read(dir.appendingPathComponent("gyro.csv.gz"), columns: [0, 1, 2, 3])
        // time; attitude x, y, z, w; rotation rate; gravity; the magnetometer's accuracy
        fused = GzipCSV.read(dir.appendingPathComponent("device_motion.csv.gz"), columns: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17])
    }

    func rewind() {
        (ia, ig, ifu) = (0, 0, 0)
    }

    func feed(_ second: Int, into f: FeatureExtractor) {
        // the 48000 samples from 48000 * second on: silence, then each run's part of them
        // (a later run over an earlier one where their times overlap)
        let lo = 48000 * second
        let count = min(48000, (runs.map { $0.at + $0.end - $0.frame }.max() ?? 0) - lo)
        for k in 0..<48000 { chunk[k] = 0 }
        for r in runs {
            let from = max(r.at, lo), to = min(r.at + (r.end - r.frame), lo + 48000)
            guard to > from else { continue }
            file.framePosition = AVAudioFramePosition(r.frame + (from - r.at))
            buffer.frameLength = 0
            try? file.read(into: buffer, frameCount: AVAudioFrameCount(to - from))
            guard let data = buffer.floatChannelData else { continue }
            for k in 0..<Int(buffer.frameLength) { chunk[from - lo + k] = data[0][k] }
        }
        if count > 0 {
            chunk.withUnsafeBufferPointer { f.addAudio48k(UnsafeBufferPointer(rebasing: $0[0..<count]), at: second == 0 ? audioStart : nil) }
        }
        let until = t0 + Double(second + 1)
        while ia < accel.count / 4, accel[4 * ia] < until {
            f.addAccel(accel[4 * ia] - t0, SIMD3(accel[4 * ia + 1], accel[4 * ia + 2], accel[4 * ia + 3])); ia += 1
        }
        while ig < gyro.count / 4, gyro[4 * ig] < until {
            f.addGyro(gyro[4 * ig] - t0, SIMD3(gyro[4 * ig + 1], gyro[4 * ig + 2], gyro[4 * ig + 3])); ig += 1
        }
        let w = Self.fusedColumns
        while ifu < fused.count / w, fused[w * ifu] < until {
            let r = w * ifu
            f.addDeviceMotion(fused[r] - t0, attitude: Quat(fused[r + 1], fused[r + 2], fused[r + 3], fused[r + 4]),
                              rotationRate: SIMD3(fused[r + 5], fused[r + 6], fused[r + 7]),
                              gravity: SIMD3(fused[r + 8], fused[r + 9], fused[r + 10]), magAccuracy: Int(fused[r + 11].rounded()))
            ifu += 1
        }
    }
}

extension FileSource {
    /// Unix time less uptime, from clock.csv: the NTP exchange with the shortest round trip,
    /// or the phone's own clock if there was none (common/recording.py, unix_minus_uptime).
    static func unixMinusUptime(_ dir: URL) -> Double? {
        guard let text = try? String(contentsOf: dir.appendingPathComponent("clock.csv"), encoding: .utf8) else { return nil }
        // uptime_s, unix_s, ntp_offset_s, ntp_round_trip_s
        let rows = text.split(whereSeparator: \.isNewline).dropFirst().map { $0.split(separator: ",", omittingEmptySubsequences: false).map { Double($0) } }
        if let best = rows.filter({ $0.count >= 4 && $0[2] != nil && $0[3] != nil }).min(by: { $0[3]! < $1[3]! }) {
            return best[1]! + best[2]! - best[0]!
        }
        guard let first = rows.first, first.count >= 2, let up = first[0], let unix = first[1] else { return nil }
        return unix - up
    }
}

/// For checking the port (app/compare.py): what the engine made of a replay, as files.
/// <id>.jsonl: a line per second; <id>.tone.f32, <id>.accel.f32: every second's line
/// spectra, float32, one after the other (the pipeline is run on them).
final class ReplayDump {
    private let out: FileHandle, tone: FileHandle, accel: FileHandle
    private var first = true
    private var instancesWritten = 0  // of the finished ones

    init(folder: URL, id: String) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        func create(_ suffix: String) throws -> FileHandle {
            let url = folder.appendingPathComponent("\(id).\(suffix)")
            _ = FileManager.default.createFile(atPath: url.path, contents: nil)
            return try FileHandle(forWritingTo: url)
        }
        (out, tone, accel) = (try create("jsonl"), try create("tone.f32"), try create("accel.f32"))
    }

    deinit { try? out.close(); try? tone.close(); try? accel.close() }

    /// Take down this engine's line spectra as it makes them.
    func attach(_ engine: InferenceEngine) {
        engine.spectra = { [tone, accel] t, a in
            if let t { t.withUnsafeBytes { tone.write(Data($0)) } }
            if let a { a.withUnsafeBytes { accel.write(Data($0)) } }
        }
    }

    /// xx, yy, zz, xy, xz, yz.
    private static func entries(_ m: simd_double3x3) -> [Double] { [m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]] }

    /// One line: the belief the engine just gave, and the measurements behind it.
    func write(_ b: Belief, _ engine: InferenceEngine) {
        guard let f = engine.lastFrame else { return }
        var o: [String: Any] = [
            "n": b.second, "v": b.speedMean, "v_sd": b.speedSd, "mode": b.modeP, "phone": b.phoneState,
            "dist": b.distanceSinceStop, "stops": b.stops, "legs": b.legs, "p_real": b.pReal ?? NSNull(),
            "stations": b.stations.map { ["name": $0.name, "south": $0.southbound, "p": $0.p] as [String: Any] },
            "stop_log": b.stopLog.map {
                ["at": $0.at, "stood": $0.stood, "opened": $0.opened ?? NSNull(), "closed": $0.closed ?? NSNull(),
                 "station": $0.station ?? NSNull()] as [String: Any]
            },
            "open_chime": f.openChime, "close_chime": f.closeChime, "rumble_db": f.rumbleDb,
            "vib_db": f.vibDb, "gyro_rms": f.gyroRms,
            "acc_mean": [f.accMean.x, f.accMean.y, f.accMean.z],
            "acc_live": [f.accLive.x, f.accLive.y, f.accLive.z],
            "live_q": [f.liveQ.x, f.liveQ.y, f.liveQ.z, f.liveQ.w],
            "sway_cov": Self.entries(f.swayCov),
            "tone_spec": [150, 300, 475, 700].map { f.toneSpec[$0] },
        ]
        func ticks(_ x: (Frame.Tick) -> Float) -> [Float] { f.ticks.map(x) }
        o["ticks"] = ["open_p1": ticks(\.openP1), "open_p2": ticks(\.openP2), "close_p1": ticks(\.closeP1), "close_p2": ticks(\.closeP2),
                      "close_fund": ticks(\.closeFund), "rumble_db": ticks(\.rumbleDb), "vib_db": ticks(\.vibDb),
                      "sway_db_live": ticks(\.swayDb), "gyro_rms": ticks(\.gyroRms)]
        // the stop instances that may have changed: those finished since the last line, and the one going on
        let stops = engine.stopTimeline
        o["instances"] = (stops.finished[instancesWritten...] + [stops.current].compactMap { $0 }).map { e in
            ["id": e.instance.id, "station": e.isStation, "visible": e.isVisible, "start": e.instance.start, "end": e.instance.end ?? NSNull(),
             "events": e.instance.events.map { [$0.kind.rawValue, $0.t] as [Any] }] as [String: Any]
        }
        instancesWritten = stops.finished.count
        if let s = b.standing { o["standing"] = ["id": s.instance.id, "station": s.station ?? NSNull(), "p": s.confidence] as [String: Any] }
        // the settled belief (all measurements of its second) is for an earlier second
        // than the rest of the line; so are the accelerometer spectrum and the tracker's belief
        if let s = engine.lastSettled { o["settled"] = ["n": s.second, "v": s.v, "moving": s.moving] }
        if let t = engine.lastTracked {
            o["tracked"] = ["n": t.second, "u": [t.u.x, t.u.y], "known": t.known, "yaw_cross": t.yawCross ?? NSNull()] as [String: Any]
        }
        if let t = engine.lastToneSteady { o["tone_steady"] = [150, 300, 475, 700].map { t[$0] } }
        if let late = engine.lastAccelSpec {
            o["accel_n"] = late.second
            o["accel_spec"] = [100, 250, 500].map { late.spec[$0] }
            o["accel_steady"] = [100, 250, 500].map { late.steady[$0] }
        }
        if let e = b.toneEvidence { o["tone_ev"] = e }
        if let e = b.wheelEvidence { o["wheel_ev"] = e }
        if let a = b.accelReading { o["a_long"] = a }
        if let s = b.trackPositionM { o["s_mean"] = s }
        if let d = b.trainPositionMean { o["delta_mean"] = d }
        o["pattern_p"] = b.patterns.map(\.p)
        switch b.trip {
        case .trip(let name): o["trip"] = name
        case .missing: o["trip"] = "(missing)"
        case .notYetKnown: o["trip"] = "(not yet known)"
        case .unknownPattern: o["trip"] = "(unknown pattern)"
        case .noneFits: o["trip"] = "(none fits)"
        }
        if first { o["patterns"] = b.patterns.map(\.name); first = false }
        var data = (try? JSONSerialization.data(withJSONObject: o)) ?? Data()
        data.append(0x0A)
        out.write(data)
    }
}
