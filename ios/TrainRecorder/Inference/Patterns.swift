import Foundation

/// One directed stop pattern the station layer weighs (model/patterns.py, StopPattern): the
/// stations a train serves, in the order it serves them, and how likely it is.
struct StopPattern: Sendable {
    let stops: [Int]  // station indices in travel order
    let direction: Int  // 0 south (index increasing), 1 north
    let prior: Double
    let pSkip: Double  // per station skipped within `stops`
    let name: String  // model/patterns.py's: "Limited SB (14 stops)", "unknown NB"
    let route: String  // "Limited", "Local Weekday/Express", ...; "Unknown" for the fallback
    let isUnknown: Bool

    /// The all-stations fallback in both directions, with all the prior (NB, then SB).
    static func unknownOnly(stations n: Int, pSkip: Double) -> [StopPattern] {
        [StopPattern(stops: Array((0..<n).reversed()), direction: 1, prior: 0.5, pSkip: pSkip, name: "unknown NB", route: "Unknown", isUnknown: true),
         StopPattern(stops: Array(0..<n), direction: 0, prior: 0.5, pSkip: pSkip, name: "unknown SB", route: "Unknown", isUnknown: true)]
    }
}

/// A static GTFS feed as app/export.py writes it (gtfs.json): every trip's service, route,
/// scheduled span and stations (indices into the track's), and the service calendar.
struct Schedule: Decodable, Sendable {
    struct Trip: Decodable, Sendable {
        let service: String
        let route: String
        let start: Int, end: Int  // s since the service day's GTFS midnight
        let direction: Int
        let stops: [Int]
    }
    struct Service: Decodable, Sendable {
        let service: String
        let days: [Bool]  // Monday first
        let start: String, end: String  // YYYY-MM-DD, inclusive
    }
    struct Exception: Decodable, Sendable { let service: String; let added: Bool }

    let feed: String
    let trips: [Trip]
    let calendar: [Service]
    let calendar_dates: [String: [Exception]]  // YYYY-MM-DD -> in the feed's order

    /// The stop patterns for a ride that started at `startedUnix` from `schedule`, if both
    /// are known; nil (the station layer then uses only the all-stations fallback) if not.
    static func patterns(_ schedule: Schedule?, startedUnix: Double?, model: Model) -> [StopPattern]? {
        guard let schedule, let startedUnix else { return nil }
        return schedule.patterns(at: startedUnix, model: model)
    }

    static func load(_ url: URL) throws -> Schedule { try JSONDecoder().decode(Schedule.self, from: Data(contentsOf: url)) }

    private static let zone = TimeZone(identifier: "America/Los_Angeles")!

    /// The stop patterns for a ride starting at `unix` (model/patterns.py, from_zip): the
    /// trips running that service day within the buffer either side, grouped by the
    /// stations they serve, each group's prior its share of those trips (all together
    /// 1 - P_UNKNOWN), and in each direction an all-stations fallback. Only the fallback
    /// when the feed has no trips then.
    func patterns(at unix: Double, model: Model) -> [StopPattern] {
        let c = model.patterns, n = model.track.stations.count
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = Self.zone
        // the service day: the local date, less a day before the cutoff (03:00)
        let local = cal.dateComponents([.year, .month, .day, .hour], from: Date(timeIntervalSince1970: unix))
        guard var noon = cal.date(from: DateComponents(year: local.year, month: local.month, day: local.day, hour: 12)) else {
            return StopPattern.unknownOnly(stations: n, pSkip: c["P_SKIP_UNKNOWN"]!)
        }
        if local.hour! < Int(c["SERVICE_DAY_CUTOFF_HOURS"]!) { noon = cal.date(byAdding: .day, value: -1, to: noon)! }
        let d = cal.dateComponents([.year, .month, .day, .weekday], from: noon)
        let day = String(format: "%04d-%02d-%02d", d.year!, d.month!, d.day!)
        let weekday = (d.weekday! + 5) % 7  // Monday 0
        let t = unix - (noon.timeIntervalSince1970 - 12 * 3600)  // GTFS time: since local noon less 12 h

        var active = Set(calendar.filter { $0.days[weekday] && $0.start <= day && day <= $0.end }.map(\.service))
        for e in calendar_dates[day] ?? [] { if e.added { active.insert(e.service) } else { active.remove(e.service) } }

        // per pattern (stations, direction), in the order first seen: its trips, and theirs per route
        struct Group { let stops: [Int]; let direction: Int; var count = 0; var routes: [(String, Int)] = [] }
        var groups: [Group] = []
        var index: [String: Int] = [:]
        let buffer = c["BUFFER_S"]!
        for trip in trips where active.contains(trip.service) && Double(trip.start) - buffer <= t && t <= Double(trip.end) + buffer {
            let key = "\(trip.direction):\(trip.stops)"
            let g = index[key] ?? { groups.append(Group(stops: trip.stops, direction: trip.direction)); index[key] = groups.count - 1; return groups.count - 1 }()
            groups[g].count += 1
            if !trip.route.isEmpty {
                if let r = groups[g].routes.firstIndex(where: { $0.0 == trip.route }) { groups[g].routes[r].1 += 1 } else { groups[g].routes.append((trip.route, 1)) }
            }
        }
        let total = groups.reduce(0) { $0 + $1.count }
        guard total > 0 else { return StopPattern.unknownOnly(stations: n, pSkip: c["P_SKIP_UNKNOWN"]!) }

        let pUnknown = c["P_UNKNOWN"]!
        var out: [StopPattern] = []
        // northbound first; within a direction by route name, then most trips, then stations; then the fallback
        for (direction, label, all) in [(1, "NB", Array((0..<n).reversed())), (0, "SB", Array(0..<n))] {
            var mine: [(route: String, count: Int, stops: [Int])] = []
            for g in groups where g.direction == direction {
                // most trips first; ties in the order first seen (a stable sort)
                let routes = g.routes.enumerated().sorted { $0.element.1 != $1.element.1 ? $0.element.1 > $1.element.1 : $0.offset < $1.offset }
                mine.append((routes.map(\.element.0).joined(separator: "/"), g.count, g.stops))
            }
            mine.sort { a, b in
                if a.route != b.route { return a.route < b.route }
                if a.count != b.count { return a.count > b.count }
                return a.stops.lexicographicallyPrecedes(b.stops)
            }
            for g in mine {
                let name = (g.route.isEmpty ? "" : g.route + " ") + "\(label) (\(g.stops.count) stops)"
                out.append(StopPattern(stops: g.stops, direction: direction, prior: (1 - pUnknown) * Double(g.count) / Double(total),
                                       pSkip: c["P_SKIP_KNOWN"]!, name: name, route: g.route, isUnknown: false))
            }
            if pUnknown > 0 {
                out.append(StopPattern(stops: all, direction: direction, prior: pUnknown / 2, pSkip: c["P_SKIP_UNKNOWN"]!,
                                       name: "unknown \(label)", route: "Unknown", isUnknown: true))
            }
        }
        return out
    }
}
