import SwiftUI
import simd

/// What the model believes, for someone glancing at their phone on a train: what the
/// train is doing, and under it tabs: the trip (where the train is, and where it has
/// stopped), the sensors (what they measure), the localiser's belief (where the train
/// last stopped, and which stop pattern it runs, as probabilities) and, while recording,
/// the train (the car typed in, with a way to change it).
struct BeliefView: View {
    let belief: Belief?
    let start: Date?  // when the recording started, to show door times as clock times
    let message: String?
    let waiting: String
    var dial: LiveDial?  // the acceleration dial between beliefs
    /// The car typed in, and how to change it: the Train tab, shown only with onEditRide.
    var ride: RideInfo?
    var onEditRide: (() -> Void)?
    /// The trip typed in over the inferred one, and how to change it (the trip sheet).
    var tripOverride: Int?
    var onSetTrip: ((Int?) -> Void)?

    enum Tab: String, CaseIterable { case trip = "Trip", sensors = "Sensors", belief = "Belief", train = "Train" }
    @State private var tab: Tab = {  // (the flags: for screenshots)
        let args = ProcessInfo.processInfo.arguments
        return args.contains("-sensors") ? .sensors : args.contains("-belief") ? .belief
            : args.contains("-train") ? .train : .trip
    }()

    private var tabs: [Tab] { Tab.allCases.filter { $0 != .train || onEditRide != nil } }

    var body: some View {
        let b = belief ?? Belief()
        VStack(alignment: .leading, spacing: 8) {
            if let message { Text(message).font(.footnote).foregroundStyle(.red) }
            StatusCard(belief: b, waiting: belief == nil ? waiting : nil)
            Picker("View", selection: $tab) {
                ForEach(tabs, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            switch tab {
            // what doesn't fit scrolls: in the Trip tab only the stops, the rest of the screen
            // staying put
            case .trip:
                PlaceCard(belief: b)
                Divider()
                StopsCard(belief: b, start: start, tripOverride: tripOverride, onSetTrip: onSetTrip)
            case .sensors:
                ScrollView { SensorsCard(belief: b, live: dial) }
            case .belief:
                ScrollView {
                    VStack(spacing: 8) {
                        StatesChart(belief: b)
                        SpeedChart(belief: b)
                        LocaliserCard(belief: b)
                        PatternsCard(belief: b)
                    }
                }
            case .train:
                ScrollView {
                    VStack(spacing: 8) {
                        TrainCard(ride: ride, onEdit: onEditRide ?? {})
                        card {
                            Text("We can probably measure some interesting stuff about the train and show it here, but I haven't implemented that yet.")
                                .foregroundStyle(.secondary)
                                .padding(8)
                        }
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

/// The car typed in and where in it, on one line, and Edit (the sheet that asked for it).
private struct TrainCard: View {
    let ride: RideInfo?
    let onEdit: () -> Void

    var body: some View {
        HStack {
            if let ride, let car = ride.car {
                Text(([String(car), ride.position == .unspecified ? nil : ride.position.rawValue.capitalized, ride.end.label]
                    .compactMap { $0 }).joined(separator: " · "))
                    .monospacedDigit()
            } else {
                Text("No car entered").foregroundStyle(.secondary)
            }
            Spacer()
            Button(ride?.car == nil ? "Enter" : "Edit", action: onEdit)
        }
        .padding(.horizontal, 4).padding(.vertical, 8)
    }
}

/// Miles and mph, or kilometres and km/h (Settings).
struct Units {
    static let key = "metricUnits"
    let metric: Bool

    var speedName: String { metric ? "km/h" : "mph" }
    func speed(_ metresPerSecond: Double) -> Double { metresPerSecond * (metric ? 3.6 : 2.23694) }
    var distanceName: String { metric ? "km" : "mi" }
    func distance(_ metres: Double) -> String { String(format: "%.1f %@", metres / (metric ? 1000 : 1609.344), distanceName) }
}

/// A section of the Trip tab, which has no cards: its sections are on the page itself, set
/// apart by space and hairlines.
private func tripSection<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
    content()
        .padding(.horizontal, 4).padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
}

func card<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
    content()
        .padding(.horizontal, 12).padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
}

/// One line: what the train is doing right now.
private struct StatusCard: View {
    let belief: Belief
    let waiting: String?  // shown instead, before there is any belief at all
    @AppStorage(Units.key) private var metric = false

    private var mode: Int { belief.modeP.indices.max(by: { belief.modeP[$0] < belief.modeP[$1] }) ?? -1 }
    private var moving: Bool { belief.stops > 0 && mode == 0 }

    /// What the train is doing with its speed, the most likely of braking, coasting and
    /// accelerating, as an arrow.
    private var regime: (name: String, icon: String, color: Color)? {
        let p = belief.regimeP
        guard p.count == 3 else { return nil }
        let options: [(name: String, icon: String, color: Color, p: Double)] = [
            ("Braking", "arrow.down.right", .red, p[0]),
            ("Coasting", "arrow.right", .blue, p[1]),
            ("Accelerating", "arrow.up.right", .green, p[2]),
        ]
        return options.max { $0.p < $1.p }.map { ($0.name, $0.icon, $0.color) }
    }

    private var look: (text: String, icon: String, color: Color) {
        if let waiting { return (waiting, "ear", .secondary) }
        // before the first door chime (opening or closing) the model can't tell a platform from a train
        guard belief.stops > 0 else { return ("Listening for door chimes…", "ear", .secondary) }
        switch mode {
        case 0:
            // 90 % of the belief lies within 1.645 sd
            let u = Units(metric: metric)
            let v = u.speed(belief.speedMean), ci = u.speed(1.645 * belief.speedSd)
            return ("\(Int(v.rounded())) ± \(Int(ci.rounded(.up))) \(u.speedName)", "tram.fill", .blue)
        case 2: return ("Doors opening", "door.left.hand.open", .green)
        case 3: return ("Doors open", "door.left.hand.open", .green)
        case 4: return ("Doors closing", "door.left.hand.closed", .orange)
        default: return ("Train stopped", "tram.fill", .teal)
        }
    }

    var body: some View {
        card {
            HStack(spacing: 10) {
                Image(systemName: look.icon).font(.title2).foregroundStyle(look.color).frame(width: 30)
                Text(look.text).font(.title2.weight(.semibold).monospacedDigit()).lineLimit(1).minimumScaleFactor(0.6)
                Spacer(minLength: 4)
                if moving, let regime {
                    Image(systemName: regime.icon).font(.title2.weight(.semibold)).foregroundStyle(regime.color)
                        .accessibilityLabel(regime.name)
                }
            }
            .frame(height: 32)  // the same whatever it says, so nothing below jumps
        }
    }
}

/// Where the train is: the stop it last stood at, the next one, and how far along it has
/// got. How it names them depends on how sure the model is of the station:
/// - not fairly sure (or no door chime heard yet): stops are only counted, "Stop n" →
///   "Stop n+1", with the distance since stop n and none to the next;
/// - fairly sure: station names, each marked "?", with their distances;
/// - confident: station names as they are.
private struct PlaceCard: View {
    fileprivate let belief: Belief
    @AppStorage(Units.key) private var metric = false

    var body: some View {
        tripSection {
            StationBar(line: line(Units(metric: metric)), moving: belief.modeP.first.map { $0 > 0.5 } ?? false)
        }
    }
}

/// How the position card draws the line: on the way between two stations (which includes
/// pulling in: the train at the leg's far end until the stop is counted); or standing at
/// a station, shown between the one before and the one after.
private enum PlacePhase { case between, station }

/// What the position card shows: the stops at the ends of the line, as labelled, and
/// where the train is between them.
private struct Line {
    struct End {
        let id: String  // what it is, for animating a change of phase
        let name: String
        var distance: String?  // from `last`, to `next`
    }
    var previous: End?  // the stop before `last`, shown when standing at `last`
    var last: End
    var next: End?  // nil at the end of the line
    var progress: Double  // 0 at `last` ... 1 at `next`
    var phase = PlacePhase.between
}

extension PlaceCard {
    fileprivate func line(_ u: Units) -> Line {
        guard let p = belief.place, p.confidence > 0.6 else { return counted(u) }
        let mark = p.confidence > 0.9 ? "" : "?"
        func end(_ station: String, _ metres: Double? = nil) -> Line.End {
            Line.End(id: station, name: stationShortName(station) + mark, distance: metres.map(u.distance))
        }
        return Line(previous: previous(p).map { end($0) },
                    last: end(p.last, p.metresFromLast),
                    next: p.next.map { end($0, p.metresToNext ?? 0) },
                    progress: p.next == nil ? 0 : p.progress, phase: phase(p))
    }

    /// Stop n and stop n + 1, n the stops counted so far (the first door chime is stop 1;
    /// before it the train is taken to stand at stop 1). With no idea how long the leg is,
    /// the train goes half way in its first 2 km, half the rest in the next 2 km, and so on.
    private func counted(_ u: Units) -> Line {
        let n = max(belief.stops, 1)
        let metres = belief.stops > 0 ? belief.distanceSinceStop : 0
        return Line(last: Line.End(id: "stop \(n)", name: "Stop \(n)", distance: u.distance(metres)),
                    next: Line.End(id: "stop \(n + 1)", name: "Stop \(n + 1)", distance: "? \(u.distanceName)"),
                    progress: 1 - exp2(-metres / 2000))
    }

    /// The station of the real stop before the last one, if it can stand on the line next
    /// to the others.
    private func previous(_ p: Belief.Place) -> String? {
        let real = belief.stopLog.compactMap(\.station)
        guard real.count >= 2, real.last == p.last else { return nil }
        let name = real[real.count - 2]
        return name != p.last && name != p.next ? name : nil
    }

    private func phase(_ p: Belief.Place) -> PlacePhase {
        guard previous(p) != nil, !belief.modeP.isEmpty else { return .between }
        // Only once the latest stop has been counted (the train has stood for 10 s or so)
        // and taken to be at this station: until then `p` is still the leg being finished.
        guard belief.stopLog.last?.station == p.last, belief.distanceSinceStop < 50 else { return .between }
        // standing, and after that until the train is clearly moving
        return belief.modeP[0] < 0.8 ? .station : .between
    }
}

/// The line with its stops and the train. Stops are placed along it by a number:
/// 0 the left end, 1 the right end, outside that off the card. The two phases differ
/// only in those numbers, so a change of phase slides the stops to their new places.
private struct StationBar: View {
    let line: Line
    let moving: Bool
    @ScaledMetric(relativeTo: .subheadline) private var nameHeight: CGFloat = 20
    @ScaledMetric(relativeTo: .footnote) private var distanceHeight: CGFloat = 18

    private var phase: PlacePhase { line.phase }

    private struct Node: Identifiable {
        let id: String
        let name: String
        let x: CGFloat
        var distance: String?
        var visible: Bool { x >= 0 && x <= 1 }
    }

    private var nodes: [Node] {
        var out: [Node] = []
        switch phase {
        case .between:
            if let p = line.previous { out.append(Node(id: p.id, name: p.name, x: -1)) }
            out.append(Node(id: line.last.id, name: line.last.name, x: 0, distance: line.last.distance))
            if let n = line.next { out.append(Node(id: n.id, name: n.name, x: 1, distance: n.distance)) }
        case .station:
            if let p = line.previous { out.append(Node(id: p.id, name: p.name, x: 0)) }
            out.append(Node(id: line.last.id, name: line.last.name, x: 0.5))
            if let n = line.next { out.append(Node(id: n.id, name: n.name, x: 1)) }
        }
        return out
    }

    private var trainX: CGFloat {
        switch phase {
        case .between: CGFloat(line.progress)
        case .station: 0.5
        }
    }

    var body: some View {
        VStack(spacing: 4) {
            // the names above the line, the distances to them under it
            labels(height: nameHeight) { node, side in
                Text(node.name)
                    .font(side ? .footnote : .subheadline.weight(.semibold))
                    .foregroundStyle(side ? .secondary : .primary)
                    .minimumScaleFactor(0.6)
            }
            GeometryReader { g in
                let w = g.size.width - 28
                ZStack(alignment: .leading) {
                    Capsule().fill(Color(.systemGray4)).frame(height: 6).padding(.horizontal, 14)
                    Capsule().fill(.blue).frame(width: max(w * trainX, 0), height: 6).padding(.leading, 14)
                    ForEach(nodes) { node in
                        Group {
                            if node.x <= trainX {
                                Circle().fill(.blue)
                            } else {
                                Circle().strokeBorder(Color(.systemGray2), lineWidth: 3).background(Circle().fill(Color(.systemBackground)))
                            }
                        }
                        .frame(width: 12, height: 12)
                        .offset(x: 8 + w * node.x)
                        .opacity(node.visible ? 1 : 0)
                    }
                    Image(systemName: "tram.fill")
                        .font(.system(size: 15))
                        .foregroundStyle(.white)
                        .frame(width: 28, height: 28)
                        .background(moving ? Color.blue : .teal, in: Circle())
                        .offset(x: w * trainX)
                }
                .frame(height: 28)
            }
            .frame(height: 28)
            labels(height: distanceHeight) { node, _ in
                if let d = node.distance { distance(d) }
            }
            .overlay(alignment: .trailing) {
                if line.next == nil, phase == .between {
                    Text("end of the line").font(.subheadline).foregroundStyle(.secondary)
                }
            }
        }
        // only a change of phase is animated: the train's own progress, or a jump to
        // another station, is not
        .animation(.easeInOut(duration: 0.7), value: phase)
    }

    /// A row of labels, one for each station on the line, each under (or over) its place.
    private func labels<Label: View>(height: CGFloat, @ViewBuilder _ label: @escaping (Node, Bool) -> Label) -> some View {
        GeometryReader { g in
            ZStack(alignment: .topLeading) {
                ForEach(nodes) { node in
                    let side = phase == .station && node.x != 0.5
                    let edge = min(max(node.x, 0), 1)
                    let align: HorizontalAlignment = edge == 0 ? .leading : edge == 1 ? .trailing : .center
                    label(node, side)
                        .lineLimit(1)
                        // each station gets its own share of the width, so labels never overlap
                        .frame(width: g.size.width * labelShare(node) - 4, alignment: Alignment(horizontal: align, vertical: .top))
                        // left-aligned at 0, centred at 0.5, right-aligned at 1
                        // (a station off the card is laid out at the edge and then pushed out
                        // with an offset: laid out beyond the edge it would shift all the others)
                        .alignmentGuide(.leading) { d in -edge * (g.size.width - d.width) }
                        .offset(x: (node.x - edge) * g.size.width * 0.5)
                        .opacity(node.visible ? 1 : 0)
                }
            }
            .frame(width: g.size.width, height: height, alignment: .topLeading)
        }
        .frame(height: height)
    }

    /// How much of the card's width a station's label may take: half each for the two ends
    /// of a leg, and when standing at a station a little more for it than for its neighbours.
    private func labelShare(_ node: Node) -> CGFloat {
        phase == .station ? (node.x == 0.5 ? 0.4 : 0.3) : 0.5
    }

    private func distance(_ text: String) -> some View {
        Text(text).font(.footnote.monospacedDigit()).foregroundStyle(.secondary).transition(.opacity)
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

/// The stops, in order: those so far, then, once the trip is known, the stops still to come
/// on its schedule. Like the position card, the stops so far are counted ("Stop 1", "Stop
/// 2", ...) until the station is fairly sure, then named, each marked "?" until it is
/// confident. Before the first door chime the train is taken to stand at stop 1. A stop the
/// model takes to be somewhere other than a station (a hold at a signal) says so; stations
/// where no doors were heard are in grey.
///
/// Columns: when the train left (departure, a clock time as the phone shows them), how far that was off the schedule (delay; only with a
/// trip) and how long it stood with its doors open (dwell), as `Timing` makes them. A stop
/// still to come shows only when it is scheduled to leave, in grey. The trip
/// (Belief.Trip.short, or the override) heads the stops' column, with onSetTrip a button to
/// the trip sheet.
///
/// A trip override replaces the inferred trip: its schedule is the GTFS trip of that name on
/// the ride's service day, or, if there is none, no schedule (no delays, no stops to come).
///
/// Shown live (from the belief), and for a ride in History (from what its `Ride` kept of the
/// final belief: `init(ride:)`).
struct StopsCard: View {
    /// The belief's stopLog, how sure it is of the last station (Place.confidence), the
    /// second it is about, its trip and that trip's schedule.
    let stopLog: [Belief.Stop]
    let confidence: Double
    let second: Int
    let trip: Belief.Trip
    let schedule: [(station: String, time: Double)]
    let start: Date?
    let tripOverride: Int?
    let onSetTrip: ((Int?) -> Void)?
    /// Only the stops the model found: no stops still to come, and no "Stop 1" before the
    /// first (for a finished ride).
    var observedOnly = false
    @State private var editingTrip = ProcessInfo.processInfo.arguments.contains("-edittrip")  // (for screenshots)

    init(stopLog: [Belief.Stop], confidence: Double, second: Int, trip: Belief.Trip,
         schedule: [(station: String, time: Double)], start: Date?, tripOverride: Int?, onSetTrip: ((Int?) -> Void)?,
         observedOnly: Bool = false) {
        (self.stopLog, self.confidence, self.second, self.trip, self.schedule) = (stopLog, confidence, second, trip, schedule)
        (self.start, self.tripOverride, self.onSetTrip, self.observedOnly) = (start, tripOverride, onSetTrip, observedOnly)
    }

    init(belief: Belief, start: Date?, tripOverride: Int?, onSetTrip: ((Int?) -> Void)?) {
        self.init(stopLog: belief.stopLog, confidence: belief.place?.confidence ?? 0, second: belief.second,
                  trip: belief.trip, schedule: belief.schedule, start: start, tripOverride: tripOverride, onSetTrip: onSetTrip)
    }

    /// The GTFS trip named `trip` on the service day of `start`: its stations and when it is
    /// scheduled to leave each (Unix s), in travel order; nil if there is none.
    static func scheduled(_ trip: Int, start: Date?) -> [(station: String, time: Double)]? {
        guard let start, let schedule = SharedModel.schedule, case .success(let model) = SharedModel.result,
              let t = schedule.trip(named: String(trip), at: start.timeIntervalSince1970, model: model) else { return nil }
        return zip(t.stops, t.departures).map { (model.track.stations[$0], $1) }
    }
    /// From the table's right edge to the screen's: the page's margin and the section's.
    private static let toEdge: CGFloat = 20

    /// Clock times with seconds, in 12 or 24 hours as the phone is set.
    private static let clock: DateFormatter = {
        let f = DateFormatter()
        f.setLocalizedDateFormatFromTemplate("jmmss")
        return f
    }()

    private enum Row: Identifiable {
        case observed(Int, Belief.Stop?)  // the n-th stop (1 first); nil: stop 1, before any door chime
        case upcoming(Int, String, Double)  // its place in the trip, its station, scheduled Unix s
        var id: String {
            switch self {
            case .observed(let n, _): "o\(n)"
            case .upcoming(let k, _, _): "u\(k)"
            }
        }
    }

    /// A stop's departure and dwell, in seconds into the recording, each marked when it is
    /// a guess from when the train stood and moved rather than from the door chimes:
    ///  - doors heard closing: it left then; it dwelt from the doors opening (else, a guess,
    ///    from when it stopped);
    ///  - still there, the doors not heard closing: as if it left now, so the times count up;
    ///  - gone, the doors not heard closing: it left (a guess) when it was first moving, and
    ///    dwelt (a guess) from the doors opening, else from when it stopped.
    private struct Timing {
        var dep: Int
        var depGuess: Bool
        var dwell: Int
        var dwellGuess: Bool
    }

    private func timing(_ stop: Belief.Stop) -> Timing {
        if let closed = stop.closed {
            return Timing(dep: closed, depGuess: false, dwell: closed - (stop.opened ?? stop.stood), dwellGuess: stop.opened == nil)
        }
        guard let left = stop.left else {  // still there
            let now = max(second, stop.stood)
            return Timing(dep: now, depGuess: false, dwell: now - (stop.opened ?? stop.stood), dwellGuess: stop.opened == nil)
        }
        return Timing(dep: left, depGuess: true, dwell: left - (stop.opened ?? stop.stood), dwellGuess: true)
    }

    /// The widest each column's value can be: the columns are as wide as these (whatever
    /// the text size), so they don't change width as the ride goes on. (A delay of 10
    /// minutes or more runs a little into the gap before it.)
    private static let depTemplate: String = {  // the widest clock time: 10:00:00 PM, or 22:00:00
        let late = Calendar.current.date(from: DateComponents(hour: 22, minute: 58, second: 58)) ?? Date()
        return String(clock.string(from: late).map { $0.isNumber ? "0" : $0 })
    }()
    private static let delayTemplate = "+0:00", dwellTemplate = "0:00"

    /// A cell of a fixed width (that of `template`, in the cell's font, and a "?"), its
    /// value against the right edge and the "?" after it when `guess`, so values line up
    /// whether marked or not.
    private func cell<Content: View>(_ template: String, guess: Bool = false, @ViewBuilder _ content: () -> Content) -> some View {
        HStack(spacing: 0) {
            Text(template).hidden().overlay(alignment: .trailing) { content().fixedSize() }
            Text("?").opacity(guess ? 1 : 0)
        }
    }

    private func clockTime(_ second: Int) -> String {
        guard let start else { return String(format: "%d:%02d", second / 60, second % 60) }
        return Self.clock.string(from: start.addingTimeInterval(Double(second)))
    }

    private func delay(_ seconds: Double) -> String {
        let s = Int(seconds.rounded()), a = abs(s), sign = s < 0 ? "-" : "+"
        return a < 60 ? "\(sign)\(a)" : String(format: "%@%d:%02d", sign, a / 60, a % 60)
    }

    /// The three cells of a row: dep, delay and dwell.
    @ViewBuilder
    private func cells(dep: String?, depGuess: Bool = false, depGrey: Bool = false,
                       delay: String? = nil, dwell: String? = nil, dwellGuess: Bool = false) -> some View {
        cell(Self.depTemplate, guess: depGuess) {
            Text(dep ?? "–").foregroundStyle(depGrey || dep == nil ? .secondary : .primary)
        }
        .padding(.leading, 6)
        cell(Self.delayTemplate, guess: depGuess) { if let delay { Text(delay) } }
            .font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
        cell(Self.dwellTemplate, guess: dwellGuess) { if let dwell { Text(dwell) } }
            .font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
            .padding(.leading, 6)
    }

    @ViewBuilder
    private func observedCells(_ stop: Belief.Stop?, scheduled: Double?) -> some View {
        if let stop {
            let t = timing(stop)
            let at = start.map { $0.timeIntervalSince1970 + Double(t.dep) }
            cells(dep: clockTime(t.dep), depGuess: t.depGuess,
                  delay: at.flatMap { a in scheduled.map { delay(a - $0) } },
                  dwell: String(format: "%d:%02d", t.dwell / 60, t.dwell % 60), dwellGuess: t.dwellGuess)
        } else {
            cells(dep: nil)
        }
    }

    private var tripName: some View {
        Text(tripOverride.map { "Trip \($0)" } ?? trip.short).fontWeight(.semibold)
    }

    var body: some View {
        let named = confidence > 0.6, mark = confidence > 0.9 ? "" : "?"
        let schedule = tripOverride.map { Self.scheduled($0, start: start) ?? [] } ?? self.schedule
        let when = Dictionary(schedule.map { ($0.station, $0.time) }, uniquingKeysWith: { a, _ in a })
        var rows: [Row] = stopLog.isEmpty
            ? (observedOnly ? [] : [.observed(1, nil)])
            : stopLog.enumerated().map { .observed($0.offset + 1, $0.element) }
        // the trip's stops after the last one seen
        if !observedOnly, let seen = stopLog.last(where: { $0.station.map { when[$0] != nil } ?? false })?.station,
           let k = schedule.firstIndex(where: { $0.station == seen }) {
            rows += schedule.indices.dropFirst(k + 1).map { .upcoming($0, schedule[$0].station, schedule[$0].time) }
        }
        return tripSection {
            VStack(spacing: 8) {
                // the trip over the stops, the columns' names over theirs
                HStack(spacing: 3) {
                    // (a button to the trip sheet only where the trip can be changed)
                    Group {
                        if onSetTrip != nil {
                            Button { editingTrip = true } label: {
                                HStack(spacing: 4) {
                                    tripName
                                    Image(systemName: "chevron.up.chevron.down")  // iOS's sign for a choice
                                        .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                                }
                            }
                            .buttonStyle(.plain)
                        } else {
                            tripName
                        }
                    }
                    .font(.subheadline)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    // (each label in the header's size, over a column as wide as the rows')
                    Group {
                        cell(Self.depTemplate) { Text("departure").font(.subheadline) }.font(.subheadline.monospacedDigit()).padding(.leading, 6)
                        cell(Self.delayTemplate) { Text("delay").font(.subheadline) }.font(.footnote.monospacedDigit())
                        cell(Self.dwellTemplate) { Text("dwell").font(.subheadline) }.font(.footnote.monospacedDigit()).padding(.leading, 6)
                    }
                    .foregroundStyle(.secondary)
                }
                Divider()
                // only the rows scroll, under the header
                ScrollView {
                    Grid(alignment: .leading, horizontalSpacing: 3, verticalSpacing: 8) {
                        ForEach(rows) { row in
                            GridRow {
                                switch row {
                                case .observed(let n, let stop):
                                    let heard = stop?.opened != nil || stop?.closed != nil
                                    Group {
                                        if !named || stop == nil {
                                            Text("Stop \(n)").font(.subheadline.weight(.semibold))
                                        } else if let station = stop?.station {
                                            Text(stationShortName(station) + mark).font(.subheadline.weight(.semibold))
                                                .foregroundStyle(heard ? .primary : .secondary)
                                                .lineLimit(1).minimumScaleFactor(0.7)
                                        } else {
                                            Text("Not a station" + mark).font(.subheadline).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.7)
                                        }
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    observedCells(stop, scheduled: stop?.station.flatMap { when[$0] })
                                case .upcoming(_, let station, let time):
                                    Text(stationShortName(station)).font(.subheadline.weight(.semibold)).foregroundStyle(.secondary)
                                        .lineLimit(1).minimumScaleFactor(0.7)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                    cells(dep: Self.clock.string(from: Date(timeIntervalSince1970: time)), depGrey: true)
                                }
                            }
                            .font(.subheadline.monospacedDigit())
                            .frame(height: 20)
                        }
                    }
                    .padding(.trailing, Self.toEdge)
                }
                // out to the screen's edge, so the scroll bar runs in the margin, not over the times
                .padding(.trailing, -Self.toEdge)
                .scrollBounceBehavior(.basedOnSize)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .sheet(isPresented: $editingTrip) {
            TripSheet(trip: trip, override: tripOverride, known: { Self.scheduled($0, start: start) != nil }, onSave: onSetTrip)
        }
    }
}

extension Belief.Trip {
    /// For the stops card's header: the trip's name, "---" until it can be known, "–" when
    /// it can't be.
    var short: String {
        switch self {
        case .trip(let name): "Trip \(name)"
        case .notYetKnown: "Trip ---"
        case .missing, .unknownPattern, .noneFits: "Trip –"
        }
    }

    /// What the engine makes of the trip, in full.
    var long: String {
        switch self {
        case .trip(let name): name
        case .notYetKnown: "not yet known"
        case .unknownPattern: "not available - unknown stop pattern"
        case .noneFits: "no scheduled trip fits"
        case .missing: "not available - schedule data missing"
        }
    }
}

/// The trip, behind the stops card's edit button: what the engine makes of it, and (with
/// onSave) an override. Save refuses a malformed trip number, and warns of, but takes, one
/// that isn't a GTFS trip on the ride's service day (`known`); empty, it clears the override.
private struct TripSheet: View {
    let trip: Belief.Trip
    let known: (Int) -> Bool
    let onSave: ((Int?) -> Void)?
    @State private var text: String
    @State private var problem: String?
    @Environment(\.dismiss) private var dismiss

    init(trip: Belief.Trip, override: Int?, known: @escaping (Int) -> Bool, onSave: ((Int?) -> Void)?) {
        (self.trip, self.known, self.onSave) = (trip, known, onSave)
        _text = State(initialValue: override.map(String.init) ?? "")
    }

    private var typed: String { text.trimmingCharacters(in: .whitespaces) }

    /// A well-formed trip number that no GTFS trip that day has.
    private var unknown: Bool {
        RideInfo.problem(trip: typed) == nil && Int(typed).map { !known($0) } ?? false
    }

    private func save() {
        if typed.isEmpty {
            onSave?(nil)
        } else {
            problem = RideInfo.problem(trip: typed)
            guard problem == nil, let t = Int(typed) else { return }
            onSave?(t)
        }
        dismiss()
    }

    var body: some View {
        NavigationStack {
            Form {
                LabeledContent("Inferred", value: trip.long)
                if onSave != nil {
                    Section {
                        LabeledContent("Override") {
                            HStack(spacing: 8) {
                                TextField("123", text: $text).keyboardType(.numberPad).multilineTextAlignment(.trailing)
                                // iOS's clear button (UITextField's, which SwiftUI's field lacks)
                                if !text.isEmpty {
                                    Button { text = "" } label: {
                                        Image(systemName: "xmark.circle.fill").foregroundStyle(Color(.tertiaryLabel))
                                    }
                                    .buttonStyle(.plain)
                                    .accessibilityLabel("Clear")
                                }
                            }
                        }
                    } footer: {
                        VStack(alignment: .leading, spacing: 6) {
                            if let problem {
                                Text(problem).foregroundStyle(.red)
                            } else if unknown {
                                Text("Trip does not match known GTFS trips.").foregroundStyle(.orange)
                            }
                            Text("The app tries to figure out your trip, but please override it if it's wrong.")
                        }
                    }
                }
            }
            .navigationTitle("Trip")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                if onSave != nil {
                    ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                    ToolbarItem(placement: .confirmationAction) { Button("Save", action: save) }
                } else {
                    ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
                }
            }
            .onChange(of: text) { problem = nil }
        }
        .presentationDetents([.medium])
    }
}

/// What the acceleration's tracker believes (AccelDial), drawn as if the screen were a
/// window onto the floor: every direction on it is that direction in the train, however the
/// phone is turned.
///  - the rim: how likely each direction is the train's front. An even glow: nothing
///    known; two opposite arcs: the axis, but not which end is the front; one arc: known;
///  - the line: the train's axis, dashed until its front is known;
///  - the patch at the centre: where zero acceleration may be (two standard deviations);
///  - the two vectors from the centre, a dot at each one's head: the acceleration now,
///    along the train's axis and across it (one vector, while there is no axis).
/// The belief changes once a second; between beliefs the dial follows the phone's turning
/// and the accelerometer (LiveDial), drawn 30 times a second.
private struct AccelDialView: View {
    let dial: AccelDial
    let live: LiveDial?

    private static let full = 1.5  // m/s^2 at the rim
    static let size: CGFloat = 200

    private func draw(_ g: inout GraphicsContext, _ size: CGSize, _ belief: [Double], _ on: AccelDial.Screen, _ reading: SIMD2<Double>) {
        let c = CGPoint(x: size.width / 2, y: size.height / 2), R = min(size.width, size.height) / 2
        let inner = R * 0.86, k = inner / Self.full
        func at(_ r: SIMD2<Double>, _ scale: Double) -> CGPoint { CGPoint(x: c.x + r.x * scale, y: c.y - r.y * scale) }
        func point(_ r: SIMD2<Double>) -> CGPoint {
            let length = simd_length(r)
            return at(length > Self.full ? r * (Self.full / length) : r, k)
        }
        let disc = Path(ellipseIn: CGRect(x: c.x - inner, y: c.y - inner, width: 2 * inner, height: 2 * inner))
        g.fill(disc, with: .color(Color(.systemBackground)))
        for ring in [0.5, 1.0] {
            g.stroke(Path(ellipseIn: CGRect(x: c.x - ring * k, y: c.y - ring * k, width: 2 * ring * k, height: 2 * ring * k)),
                     with: .color(.secondary.opacity(0.25)), lineWidth: 0.5)
        }
        // the rim: one arc per direction
        let n = belief.count
        for (i, p) in belief.enumerated() {
            let mid = -(on.first + on.sense * 2 * Double.pi * Double(i) / Double(n)), half = Double.pi / Double(n) * 1.03
            var arc = Path()
            arc.addArc(center: c, radius: (R + inner) / 2 + 1, startAngle: .radians(mid - half), endAngle: .radians(mid + half), clockwise: false)
            g.stroke(arc, with: .color(.blue.opacity(min(1, 0.1 + p * Double(n) / 8))), lineWidth: R - inner - 2)
        }
        // the train's axis
        let axis = on.forward ?? on.axis
        if let axis {
            var line = Path()
            line.move(to: at(-axis, inner)); line.addLine(to: at(axis, inner))
            g.stroke(line, with: .color(.blue.opacity(0.45)), style: StrokeStyle(lineWidth: 1, dash: on.forward == nil ? [3, 3] : []))
        }
        // where zero may be: two standard deviations, inside the disc
        let (a, b, d) = (on.zero.x, on.zero.y, on.zero.z)
        let l11 = max(a, 0).squareRoot(), l21 = l11 > 0 ? b / l11 : 0, l22 = max(d - l21 * l21, 0).squareRoot()
        var patch = Path()
        for i in 0..<48 {
            let ang = 2 * Double.pi * Double(i) / 48
            let to = at(2 * SIMD2(l11 * cos(ang), l21 * cos(ang) + l22 * sin(ang)), k)
            if i == 0 { patch.move(to: to) } else { patch.addLine(to: to) }
        }
        patch.closeSubpath()
        g.drawLayer { layer in
            layer.clip(to: disc)
            layer.fill(patch, with: .color(.orange.opacity(0.25)))
            layer.stroke(patch, with: .color(.orange.opacity(0.7)), lineWidth: 1)
        }
        // the reading: along the axis and across it
        func vector(_ r: SIMD2<Double>, _ color: Color) {
            var line = Path()
            line.move(to: c); line.addLine(to: point(r))
            g.stroke(line, with: .color(color), style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
            let head = point(r)
            g.fill(Path(ellipseIn: CGRect(x: head.x - 3.5, y: head.y - 3.5, width: 7, height: 7)), with: .color(color))
        }
        if let axis {
            let across = SIMD2(-axis.y, axis.x)
            vector(simd_dot(reading, across) * across, .teal)
            vector(simd_dot(reading, axis) * axis, .primary)
        } else {
            vector(reading, .primary)
        }
    }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30)) { _ in
            // between beliefs: the phone's attitude and the reading as they are now
            let now = live?.shown(at: Clock.uptime())
            let d = now?.dial ?? dial
            let on = d.screen(attitude: now?.attitude ?? d.attitude)
            let reading = on.m * (now?.reading ?? d.reading)
            Canvas { g, size in draw(&g, size, d.belief, on, reading) }
        }
        .frame(width: Self.size, height: Self.size)
        .accessibilityHidden(true)
    }
}

/// What the sensors measure: the acceleration dial (once its tracker runs), and beside it
/// the accelerometer's vibration level and the audio's rumble, each in a card; then the two line spectra the combs read: the motor tone's (audio)
/// and the wheel lines' (accelerometer).
private struct SensorsCard: View {
    let belief: Belief
    let live: LiveDial?
    @AppStorage("rawSpectra") private var raw = true

    var body: some View {
        VStack(spacing: 8) {
            // three cards in a row: the dial, the accelerometer's level, the audio's rumble
            HStack(spacing: 8) {
                Group {
                    if let dial = belief.accelDial {
                        AccelDialView(dial: dial, live: live)
                    } else {
                        Text("Waiting for the accelerometer…").font(.subheadline).foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                            .frame(width: AccelDialView.size, height: AccelDialView.size)
                    }
                }
                .padding(8)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
                .layoutPriority(1)
                levelCard(belief.levels.filter { $0.name != "Rumble" })
                levelCard(belief.levels.filter { $0.name == "Rumble" })
            }
            // the spectra as the combs read them, or before the steady lines were taken out
            Picker("Spectra", selection: $raw) {
                Text("Raw").tag(true)
                Text("Cleaned").tag(false)
            }
            .pickerStyle(.segmented)
            CombChart(title: "Sound", spectrum: belief.tone, maxHz: 2400, tickHz: 500,
                      unused: "not weighed", pool: 4, raw: raw)
            CombChart(title: "Vibrations", spectrum: belief.wheel, maxHz: 50, tickHz: 10,
                      unused: "not weighed: phone handled", pool: 4, raw: raw)
        }
    }

    private func levelCard(_ levels: [Belief.Level]) -> some View {
        LevelBars(levels: levels)
            .padding(.vertical, 10).padding(.horizontal, 6)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
    }
}


/// The Belief tab's cards say nothing until a leg has been run: at the first stop all they
/// have is the prior (any station, the timetable's patterns).
private func waitingForLeg(_ belief: Belief) -> Bool { belief.stops < 2 }

private func waitingText() -> some View {
    Text("Waiting for at least 1 leg").font(.subheadline).foregroundStyle(.secondary)
}

/// The localiser's top hypotheses: the station of the last real stop and the direction of
/// travel ("Millbrae SB"), each with its probability, most probable first; those the most likely beats by
/// `ruledOut` to 1 or more not in bold.
private struct LocaliserCard: View {
    let belief: Belief

    var body: some View {
        let best = belief.stations.map(\.p).max() ?? 0
        return probabilityTable("Last stop", waiting: waitingForLeg(belief) || belief.stations.isEmpty,
                                rows: belief.stations.map { s in
                                    (s.id, stationShortName(s.name) + (s.southbound ? " SB" : " NB"), s.p, s.p * ruledOut > best)
                                })
    }
}

/// A card listing things and their probabilities: the name on the left (bold unless
/// ruled out), the probability against the right edge, so neither moves with what is in
/// it; under the header, while `waiting`, the waiting line instead.
private func probabilityTable(_ title: String, waiting: Bool, rows: [(id: String, name: String, p: Double, bold: Bool)]) -> some View {
    card {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(title)
                Spacer()
                Text("Probability")
            }
            .font(.caption.weight(.medium)).foregroundStyle(.secondary)
            if waiting {
                waitingText()
            } else {
                ForEach(rows, id: \.id) { r in
                    HStack {
                        Text(r.name).font(.subheadline.weight(r.bold ? .semibold : .regular)).lineLimit(1).minimumScaleFactor(0.7)
                        Spacer(minLength: 12)
                        Text(String(format: "%.1f %%", r.p * 100)).font(.subheadline.monospacedDigit())
                    }
                    .frame(height: 20)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// How likely each stop pattern is, given the stops so far, collapsed as psf-view does: patterns of the same route and direction
/// (however many ways of stopping it has) make one row, their probabilities added.
/// Northbound first; within a direction, routes in alphabetical order, then Unknown (the
/// all-stations fallback, for a train the timetable doesn't have). A row the most likely
/// one beats by `ruledOut` to 1 or more is probably not it, and is not in bold.
private struct PatternsCard: View {
    let belief: Belief

    private struct Row: Identifiable {
        let id: String
        let name: String
        let unknown: Bool
        let northbound: Bool
        var p = 0.0
    }

    private var rows: [Row] {
        var out: [Row] = []
        for pat in belief.patterns {
            let name = (pat.route.isEmpty ? (pat.isUnknown ? "Unknown" : "Pattern") : pat.route) + (pat.southbound ? " SB" : " NB")
            let id = (pat.isUnknown ? "u:" : "k:") + name
            if let i = out.firstIndex(where: { $0.id == id }) {
                out[i].p += pat.p
            } else {
                out.append(Row(id: id, name: name, unknown: pat.isUnknown, northbound: !pat.southbound, p: pat.p))
            }
        }
        return out.sorted { a, b in
            if a.northbound != b.northbound { return a.northbound }
            if a.unknown != b.unknown { return !a.unknown }
            return a.name.localizedCompare(b.name) == .orderedAscending
        }
    }

    var body: some View {
        let rows = rows, best = rows.map(\.p).max() ?? 0
        return probabilityTable("Stop pattern", waiting: waitingForLeg(belief) || belief.patterns.isEmpty,
                                rows: rows.map { ($0.id, $0.name, $0.p, $0.p * ruledOut > best) })
    }
}
