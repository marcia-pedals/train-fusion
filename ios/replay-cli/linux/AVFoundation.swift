import Foundation

public typealias AVAudioFramePosition = Int64
public typealias AVAudioFrameCount = UInt32

public final class AVAudioFormat {
    public let sampleRate: Double
    public init(sampleRate: Double) { self.sampleRate = sampleRate }
}

public final class AVAudioPCMBuffer {
    public let format: AVAudioFormat
    public let frameCapacity: AVAudioFrameCount
    public var frameLength: AVAudioFrameCount = 0
    private let samples: UnsafeMutablePointer<Float>
    private let channelPtrs: UnsafeMutablePointer<UnsafeMutablePointer<Float>>

    public var floatChannelData: UnsafePointer<UnsafeMutablePointer<Float>>? {
        UnsafePointer(channelPtrs)
    }

    public init?(pcmFormat: AVAudioFormat, frameCapacity: AVAudioFrameCount) {
        self.format = pcmFormat
        self.frameCapacity = frameCapacity
        self.samples = UnsafeMutablePointer<Float>.allocate(capacity: Int(frameCapacity))
        self.samples.initialize(repeating: 0, count: Int(frameCapacity))
        self.channelPtrs = UnsafeMutablePointer<UnsafeMutablePointer<Float>>.allocate(capacity: 1)
        self.channelPtrs.initialize(to: self.samples)
    }

    deinit {
        channelPtrs.deinitialize(count: 1)
        channelPtrs.deallocate()
        samples.deinitialize(count: Int(frameCapacity))
        samples.deallocate()
    }
}

public final class AVAudioFile {
    public let processingFormat: AVAudioFormat
    public let length: AVAudioFramePosition
    public var framePosition: AVAudioFramePosition = 0
    private let pcm: [Float]

    public init(forReading url: URL) throws {
        // Normal ffmpeg honours both iTunes iTunSMPB (iOS) and MP4 edit lists (Android),
        // yielding true frame 0 first. ReplaySources.swift applies skew = 2112 - encoder_delay_frames
        // because Apple's AVAudioFile always drops 2112 frames; apply the matching shift here
        // so FileSource reads exact frame 0 on both iOS and Android recordings.
        var skew = 0
        let metaURL = url.deletingLastPathComponent().appendingPathComponent("meta.json")
        if let metaData = try? Data(contentsOf: metaURL),
           let meta = (try? JSONSerialization.jsonObject(with: metaData)) as? [String: Any],
           let segs = (meta["audio"] as? [String: Any])?["segments"] as? [[String: Any]],
           let seg = segs.first(where: { ($0["file"] as? String) == url.lastPathComponent }) ?? segs.first,
           let delay = seg["encoder_delay_frames"] as? Int {
            skew = 2112 - delay
        }

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("avaudio-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString).f32")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-i", url.path, "-f", "f32le", "-ac", "1", "-ar", "48000", tmp.path
        ]
        var env = ProcessInfo.processInfo.environment
        env.removeValue(forKey: "LD_LIBRARY_PATH")
        proc.environment = env
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw NSError(domain: "AVAudioFileShim", code: Int(proc.terminationStatus),
                          userInfo: [NSLocalizedDescriptionKey: "ffmpeg failed decoding \(url.path)"])
        }
        let data = try Data(contentsOf: tmp, options: .mappedIfSafe)
        let total = data.count / MemoryLayout<Float>.size
        let drop = max(0, min(skew, total))
        let pad = max(0, -skew)
        let kept = total - drop
        var arr = [Float](repeating: 0, count: pad + kept)
        if kept > 0 {
            data.withUnsafeBytes { raw in
                let src = raw.baseAddress!.advanced(by: drop * MemoryLayout<Float>.size)
                arr.withUnsafeMutableBytes { dst in
                    _ = memcpy(dst.baseAddress!.advanced(by: pad * MemoryLayout<Float>.size),
                               src, kept * MemoryLayout<Float>.size)
                }
            }
        }
        self.pcm = arr
        self.length = AVAudioFramePosition(arr.count)
        self.processingFormat = AVAudioFormat(sampleRate: 48000)
    }

    public func read(into buffer: AVAudioPCMBuffer, frameCount: AVAudioFrameCount) throws {
        let pos = Int(framePosition)
        guard pos >= 0, pos < pcm.count else {
            buffer.frameLength = 0
            return
        }
        let n = min(Int(frameCount), Int(buffer.frameCapacity), pcm.count - pos)
        if let ch = buffer.floatChannelData?[0] {
            pcm.withUnsafeBufferPointer { bp in
                _ = memcpy(ch, bp.baseAddress! + pos, n * MemoryLayout<Float>.size)
            }
        }
        buffer.frameLength = AVAudioFrameCount(n)
        framePosition += AVAudioFramePosition(n)
    }
}
