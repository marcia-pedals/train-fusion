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

/// The odds against a stop pattern (or a station), next to the most likely, at which it is
/// probably not it: 10 to 1 is "strong evidence" on Jeffreys' scale, ln 10 = 2.3 nats (3.3
/// bits) of information against it. The Belief tab shows those not in bold; the trip is
/// guessed among the rest.
let ruledOut = 10.0

extension StopPattern {
    /// The row psf-view (and the Belief tab) collapses it into: its route and direction
    /// ("Limited SB"), all the ways that route stops that way together.
    static func row(route: String, isUnknown: Bool, southbound: Bool) -> (key: String, name: String) {
        let name = (route.isEmpty ? (isUnknown ? "Unknown" : "Pattern") : route) + (southbound ? " SB" : " NB")
        return ((isUnknown ? "u:" : "k:") + name, name)
    }

    /// The rows not ruled out (`ruledOut`), of patterns and their probabilities.
    static func plausibleRows(_ items: [(row: String, p: Double)]) -> Set<String> {
        var sum: [String: Double] = [:]
        for item in items { sum[item.row, default: 0] += item.p }
        let best = sum.values.max() ?? 0
        return Set(sum.filter { $0.value * ruledOut > best }.keys)
    }
}

/// What the timetable says about one ride: the stop patterns for the station layer, and the
/// trips running then, each with its pattern and its scheduled times.
struct RideTimetable: Sendable {
    struct Trip: Sendable {
        let name: String  // what riders call it, e.g. "101"
        let pattern: Int  // index into `patterns`
        let stops: [Int]  // station indices in travel order
        let departures: [Double]  // Unix s, scheduled at each of `stops`
    }
    let patterns: [StopPattern]
    let trips: [Trip]
    let started: Double  // Unix s of the recording's second 0

    /// Late, in s, past which a train is still taken to be the trip scheduled to leave a
    /// station after the doors there closed (trains don't leave early; the doors close a
    /// little before it leaves).
    static let earlySlack = 150.0

    /// Whether the only stop patterns not ruled out (`ruledOut`, on `patternP`) are the
    /// all-stations fallbacks: a train the timetable doesn't have.
    func onlyUnknown(patternP: [Double]) -> Bool {
        let rows = zip(patterns, patternP).map { (StopPattern.row(route: $0.route, isUnknown: $0.isUnknown, southbound: $0.direction == 0).key, $1) }
        return StopPattern.plausibleRows(rows).allSatisfy { $0.hasPrefix("u:") }
    }

    /// Which trip this is: among the trips of stop patterns not ruled out (`ruledOut`, on
    /// `patternP`), those not scheduled to leave any stop of `stops` (station index, doors
    /// closed at, Unix s) more than `earlySlack` after its doors closed, and that serve
    /// every such station; of those, the one scheduled to leave the latest of them latest
    /// (the least late). nil if none.
    func trip(patternP: [Double], stops: [(station: Int, closed: Double)]) -> Trip? {
        let rows = patterns.map { StopPattern.row(route: $0.route, isUnknown: $0.isUnknown, southbound: $0.direction == 0).key }
        let plausible = StopPattern.plausibleRows(zip(rows, patternP).map { ($0, $1) })
        guard let last = stops.last else { return nil }
        var best: (trip: Trip, at: Double)?
        for trip in trips where plausible.contains(rows[trip.pattern]) {
            let fits = stops.allSatisfy { s in
                trip.stops.firstIndex(of: s.station).map { trip.departures[$0] <= s.closed + Self.earlySlack } ?? false
            }
            guard fits, let k = trip.stops.firstIndex(of: last.station) else { continue }
            if best == nil || trip.departures[k] > best!.at { best = (trip, trip.departures[k]) }
        }
        return best?.trip
    }

    /// Only the all-stations fallback, and no trips.
    static func unknown(model: Model, started: Double) -> RideTimetable {
        RideTimetable(patterns: StopPattern.unknownOnly(stations: model.track.stations.count, pSkip: model.patterns["P_SKIP_UNKNOWN"]!),
                      trips: [], started: started)
    }
}

/// A static GTFS feed as app/export.py writes it (gtfs.json): every trip's name, service,
/// route, scheduled span, stations (indices into the track's) and times, and the service
/// calendar.
struct Schedule: Decodable, Sendable {
    struct Trip: Decodable, Sendable {
        let name: String
        let service: String
        let route: String
        let start: Int, end: Int  // s since the service day's GTFS midnight
        let direction: Int
        let stops: [Int]
        let times: [Int]  // s since the service day's GTFS midnight, scheduled at each of `stops`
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

    /// The timetable for a ride that started at `startedUnix` from `schedule`, if both are
    /// known; nil (the station layer then uses only the all-stations fallback, and there is
    /// no trip to guess) if not.
    static func timetable(_ schedule: Schedule?, startedUnix: Double?, model: Model) -> RideTimetable? {
        guard let schedule, let startedUnix else { return nil }
        return schedule.timetable(at: startedUnix, model: model)
    }

    static func load(_ url: URL) throws -> Schedule { try JSONDecoder().decode(Schedule.self, from: Data(contentsOf: url)) }

    private static let zone = TimeZone(identifier: "America/Los_Angeles")!

    /// The service day of `unix` (the local date, less a day before the cutoff, 03:00): the
    /// services running that day, and its GTFS time 0 (Unix s: local noon less 12 h).
    private func serviceDay(at unix: Double, model: Model) -> (active: Set<String>, origin: Double)? {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = Self.zone
        let local = cal.dateComponents([.year, .month, .day, .hour], from: Date(timeIntervalSince1970: unix))
        guard var noon = cal.date(from: DateComponents(year: local.year, month: local.month, day: local.day, hour: 12)) else {
            return nil
        }
        if local.hour! < Int(model.patterns["SERVICE_DAY_CUTOFF_HOURS"]!) { noon = cal.date(byAdding: .day, value: -1, to: noon)! }
        let d = cal.dateComponents([.year, .month, .day, .weekday], from: noon)
        let day = String(format: "%04d-%02d-%02d", d.year!, d.month!, d.day!)
        let weekday = (d.weekday! + 5) % 7  // Monday 0
        var active = Set(calendar.filter { $0.days[weekday] && $0.start <= day && day <= $0.end }.map(\.service))
        for e in calendar_dates[day] ?? [] { if e.added { active.insert(e.service) } else { active.remove(e.service) } }
        return (active, noon.timeIntervalSince1970 - 12 * 3600)
    }

    /// The trip named `name` running on the service day of `unix`: its stations (indices
    /// into the track's) and when it is scheduled to leave each (Unix s); nil if none is.
    func trip(named name: String, at unix: Double, model: Model) -> (stops: [Int], departures: [Double])? {
        guard let (active, origin) = serviceDay(at: unix, model: model),
              let trip = trips.first(where: { $0.name == name && active.contains($0.service) }) else { return nil }
        return (trip.stops, trip.times.map { origin + Double($0) })
    }

    /// The timetable for a ride starting at `unix`. Its stop patterns are model/patterns.py's
    /// (from_zip): the trips running that service day within the buffer either side,
    /// grouped by the stations they serve, each group's prior its share of those trips (all
    /// together 1 - P_UNKNOWN), and in each direction an all-stations fallback. Only the
    /// fallback, and no trips, when the feed has no trips then.
    func timetable(at unix: Double, model: Model) -> RideTimetable {
        let c = model.patterns, n = model.track.stations.count
        guard let (active, origin) = serviceDay(at: unix, model: model) else { return .unknown(model: model, started: unix) }
        let t = unix - origin

        // per pattern (stations, direction), in the order first seen: its trips, and theirs per route
        struct Group { let stops: [Int]; let direction: Int; var count = 0; var routes: [(String, Int)] = [] }
        var groups: [Group] = []
        var index: [String: Int] = [:]
        var running: [(trip: Trip, group: Int)] = []
        let buffer = c["BUFFER_S"]!
        for trip in trips where active.contains(trip.service) && Double(trip.start) - buffer <= t && t <= Double(trip.end) + buffer {
            let key = "\(trip.direction):\(trip.stops)"
            let g = index[key] ?? { groups.append(Group(stops: trip.stops, direction: trip.direction)); index[key] = groups.count - 1; return groups.count - 1 }()
            running.append((trip, g))
            groups[g].count += 1
            if !trip.route.isEmpty {
                if let r = groups[g].routes.firstIndex(where: { $0.0 == trip.route }) { groups[g].routes[r].1 += 1 } else { groups[g].routes.append((trip.route, 1)) }
            }
        }
        let total = groups.reduce(0) { $0 + $1.count }
        guard total > 0 else { return .unknown(model: model, started: unix) }

        let pUnknown = c["P_UNKNOWN"]!
        var out: [StopPattern] = []
        var patternOf = [Int](repeating: -1, count: groups.count)  // group -> its pattern in `out`
        // northbound first; within a direction by route name, then most trips, then stations; then the fallback
        for (direction, label, all) in [(1, "NB", Array((0..<n).reversed())), (0, "SB", Array(0..<n))] {
            var mine: [(route: String, count: Int, stops: [Int], group: Int)] = []
            for (i, g) in groups.enumerated() where g.direction == direction {
                // most trips first; ties in the order first seen (a stable sort)
                let routes = g.routes.enumerated().sorted { $0.element.1 != $1.element.1 ? $0.element.1 > $1.element.1 : $0.offset < $1.offset }
                mine.append((routes.map(\.element.0).joined(separator: "/"), g.count, g.stops, i))
            }
            mine.sort { a, b in
                if a.route != b.route { return a.route < b.route }
                if a.count != b.count { return a.count > b.count }
                return a.stops.lexicographicallyPrecedes(b.stops)
            }
            for g in mine {
                let name = (g.route.isEmpty ? "" : g.route + " ") + "\(label) (\(g.stops.count) stops)"
                patternOf[g.group] = out.count
                out.append(StopPattern(stops: g.stops, direction: direction, prior: (1 - pUnknown) * Double(g.count) / Double(total),
                                       pSkip: c["P_SKIP_KNOWN"]!, name: name, route: g.route, isUnknown: false))
            }
            if pUnknown > 0 {
                out.append(StopPattern(stops: all, direction: direction, prior: pUnknown / 2, pSkip: c["P_SKIP_UNKNOWN"]!,
                                       name: "unknown \(label)", route: "Unknown", isUnknown: true))
            }
        }
        let trips = running.map { r in
            RideTimetable.Trip(name: r.trip.name, pattern: patternOf[r.group], stops: r.trip.stops,
                               departures: r.trip.times.map { origin + Double($0) })
        }
        return RideTimetable(patterns: out, trips: trips, started: unix)
    }
}
