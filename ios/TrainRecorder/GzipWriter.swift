import Foundation
import zlib

/// Appends text to a .gz file as it arrives. Not thread-safe: use from one queue.
/// Flushed every few seconds, so a file cut short (app killed) still decompresses up to
/// the last flush (`gzip -dc` complains about the missing end but outputs the data).
final class GzipWriter {
    private var file: gzFile?
    private var lastFlush = Clock.uptime()

    init(url: URL, header: String) throws {
        guard let file = gzopen(url.path, "wb") else {
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path])
        }
        self.file = file
        write(header)
    }

    func write(_ text: String) {
        guard let file else { return }
        _ = text.withCString { gzputs(file, $0) }
        let now = Clock.uptime()
        if now - lastFlush > 5 {
            gzflush(file, Z_SYNC_FLUSH)
            lastFlush = now
        }
    }

    func close() {
        if let file { gzclose(file) }
        file = nil
    }

    deinit { close() }
}

/// Writes exact float32 Layer 1 sufficient statistics (single-line JSON header + '\n' +
/// packed little-endian float32 records) as a gzip file.
enum SufficientStatsWriter {
    static func write(_ stats: InferenceEngine.SufficientStats, modelHash: String?,
                      startedUnix: Double, to url: URL) throws {
        let fm = FileManager.default
        let dir = url.deletingLastPathComponent()
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        dir.excludeFromBackup()
        var header: [String: Any] = [
            "format": "psf_l1_stats",
            "version": 1,
            "started_unix_s": startedUnix,
            "n_seconds": stats.steps.count,
            "n_stopped": stats.nStopped,
            "n_v": stats.nV,
            "n_r": stats.nR,
            "dvs": stats.dvs,
            "real_dv_idx": stats.realDvIdx,
            "dtype": "float32",
            "endian": "little",
        ]
        if let modelHash { header["model_hash"] = modelHash }
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])

        let tmp = url.appendingPathExtension("tmp")
        try? fm.removeItem(at: tmp)
        guard let file = gzopen(tmp.path, "wb") else {
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: tmp.path])
        }
        var closed = false
        defer { if !closed { gzclose(file) } }

        func writeBytes(_ ptr: UnsafeRawPointer, _ count: Int) throws {
            guard count > 0 else { return }
            if gzwrite(file, ptr, UInt32(count)) != Int32(count) {
                throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: tmp.path])
            }
        }

        try headerData.withUnsafeBytes { buf in
            if let base = buf.baseAddress { try writeBytes(base, buf.count) }
        }
        var nl: UInt8 = 0x0A
        try writeBytes(&nl, 1)

        var floats: [UInt32] = []
        floats.reserveCapacity(stats.nStopped + stats.nV + stats.dvs.count + 2)
        for step in stats.steps {
            var flags = step.flags
            try writeBytes(&flags, 1)
            floats.removeAll(keepingCapacity: true)
            for x in step.emit { floats.append(x.bitPattern.littleEndian) }
            if let fac = step.factor {
                for x in fac { floats.append(x.bitPattern.littleEndian) }
            }
            if let y = step.arY, let sd = step.arSd {
                floats.append(y.bitPattern.littleEndian)
                floats.append(sd.bitPattern.littleEndian)
            }
            try floats.withUnsafeBytes { buf in
                if let base = buf.baseAddress { try writeBytes(base, buf.count) }
            }
        }
        closed = true
        if gzclose(file) != Z_OK {
            try? fm.removeItem(at: tmp)
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: tmp.path])
        }
        try? fm.removeItem(at: url)
        try fm.moveItem(at: tmp, to: url)
    }
}
