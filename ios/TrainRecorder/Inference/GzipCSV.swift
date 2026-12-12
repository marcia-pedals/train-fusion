import Foundation
import zlib

enum GzipCSV {
    /// The chosen columns of a numeric .csv.gz (header skipped), row after row in one flat
    /// array. A missing file gives an empty array (older recordings lack some sensors).
    static func read(_ url: URL, columns: [Int]) -> [Double] {
        guard let file = gzopen(url.path, "rb") else { return [] }
        defer { gzclose(file) }
        var out: [Double] = []
        var line = [CChar](repeating: 0, count: 1024)
        var first = true
        let last = columns.max() ?? 0
        while gzgets(file, &line, Int32(line.count)) != nil {
            if first { first = false; continue }
            line.withUnsafeBufferPointer { p in
                var cursor = p.baseAddress!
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
            }
        }
        return out
    }
}
