import Foundation

/// Where on the line the train has been since the recording started:
/// live from the belief so far, in a playback from the ride's saved trajectory.
struct Track: Sendable {
    let stepS: Double
    let positionM: [Double?]?  // m along the line at k * stepS, from the start of the recording; nil until a stop has been at a station
    let stationM: [Double]  // where each of `stations` is, on the same scale
    let stations: [String]
    let confidence: Double  // in the station

    /// The station nearest to where the train was at `t` (s into the recording), once the
    /// station is fairly sure, marked "?" until it is confident (as the stops table does);
    /// before that nil.
    func nearestStation(to t: Double) -> String? {
        guard confidence > 0.6, let positionM, let here = Self.at(t / stepS, positionM),
              let k = stationM.indices.min(by: { abs(stationM[$0] - here) < abs(stationM[$1] - here) }) else { return nil }
        return stationShortName(stations[k]) + (confidence > 0.9 ? "" : "?")
    }

    /// `x` at the (fractional) index `i`, held beyond its ends.
    private static func at(_ i: Double, _ x: [Double?]) -> Double? {
        guard !x.isEmpty else { return nil }
        let i = min(max(i, 0), Double(x.count - 1)), k = Int(i)
        guard let a = x[k] else { return nil }
        guard k + 1 < x.count, let b = x[k + 1] else { return a }
        return a + (b - a) * (i - Double(k))
    }
}

/// The names that don't fit on a small screen, shortened.
func stationShortName(_ name: String) -> String {
    [
        "San Francisco 4th & King Street": "San Francisco",
        "South San Francisco": "South SF",
        "California Avenue": "California Ave",
        "San Jose Diridon": "San Jose",
    ][name] ?? name
}
