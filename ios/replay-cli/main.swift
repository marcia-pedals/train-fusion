import Foundation

// The app's inference as a command-line program for the Mac: replays recordings (or the
// sample ride) through the same engine as the app, flat out, and writes the dumps that
// phone-sensor-fusion/app/compare.py reads. Built and run by bin/ios-replay-cli, from
// ios/TrainRecorder/Inference/ (all but the files that need the app or zlib) plus this.
//
//   replay-cli <model.json> <recordings folder> <output folder> [-causal | -exact] <recording id | sample> ...
//
// The timetable is gtfs.json beside model.json, as in the app's bundle; without it, no stop patterns.

/// The app's reader (GzipCSV.swift) uses zlib; here the file goes through gzip(1).
enum GzipCSV {
    static func read(_ url: URL, columns: [Int]) -> [Double] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        let gzip = Process()
        gzip.executableURL = URL(fileURLWithPath: "/usr/bin/gzip")
        gzip.arguments = ["-dc", url.path]
        let pipe = Pipe()
        gzip.standardOutput = pipe
        gzip.standardError = FileHandle.nullDevice
        guard (try? gzip.run()) != nil else { return [] }
        var data = pipe.fileHandleForReading.readDataToEndOfFile()
        gzip.waitUntilExit()
        data.append(0)
        var out: [Double] = []
        let last = columns.max() ?? 0
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            var cursor = raw.bindMemory(to: CChar.self).baseAddress!
            while cursor.pointee != 0, cursor.pointee != 10 { cursor += 1 }  // the header
            while cursor.pointee != 0 {
                if cursor.pointee == 10 { cursor += 1; continue }
                var col = 0, want = 0
                while col <= last, cursor.pointee != 0, cursor.pointee != 10 {
                    var end: UnsafeMutablePointer<CChar>?
                    let v = strtod(cursor, &end)
                    guard let e = end, e != cursor else { break }
                    if want < columns.count, columns[want] == col { out.append(v); want += 1 }
                    cursor = UnsafePointer(e)
                    if cursor.pointee == 44 { cursor += 1 }
                    col += 1
                }
                if want < columns.count { out.removeLast(want) }  // a cut-off last line
                while cursor.pointee != 0, cursor.pointee != 10 { cursor += 1 }
            }
        }
        return out
    }
}

var arguments = Array(CommandLine.arguments.dropFirst())
let options: InferenceEngine.Options = arguments.contains("-exact") ? .exact : arguments.contains("-causal") ? .causal : .init()
arguments.removeAll { $0 == "-exact" || $0 == "-causal" }
guard arguments.count >= 4 else {
    FileHandle.standardError.write(Data("usage: replay-cli <model.json> <recordings folder> <output folder> [-causal | -exact] <recording id | sample> ...\n".utf8))
    exit(2)
}
let model = try JSONDecoder().decode(Model.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[0])))
let recordings = URL(fileURLWithPath: arguments[1]), folder = URL(fileURLWithPath: arguments[2])
let schedule = try? Schedule.load(URL(fileURLWithPath: arguments[0]).deletingLastPathComponent().appendingPathComponent("gtfs.json"))
for (k, id) in arguments.dropFirst(3).enumerated() {
    let source: ReplaySource = try id == "sample" ? SampleRide(model: model) : FileSource(recordings.appendingPathComponent(id))
    let engine = InferenceEngine(model: model, options: options, deviceMotion: source.deviceMotion,
                                 timetable: Schedule.timetable(schedule, startedUnix: source.startedUnix, model: model))
    let dump = try ReplayDump(folder: folder, id: id)
    dump.attach(engine)
    let started = Date()
    var stops = 0, last: Belief?
    for second in 0..<Int(source.duration) {
        source.feed(second, into: engine.features)
        while let b = engine.processNext() {
            dump.write(b, engine)
            stops = b.stops
            last = b
        }
    }
    // (no ids here: a recording's is when the ride was)
    print(String(format: "replay %d: %.0f s of recording in %.1f s, %d stops", k + 1, source.duration, Date().timeIntervalSince(started), stops),
          id == "sample" ? (last?.stopLog.map { $0.station ?? "-" }.joined(separator: " > ") ?? "") : "")
}
