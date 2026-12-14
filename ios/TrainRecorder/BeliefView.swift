import SwiftUI
import simd

/// What the model believes, for someone glancing at their phone on a train: what the
/// train is doing, where it is, how good the measurements behind that are, and where it
/// has stopped.
///
/// Every card keeps its size whether or not it has anything to show yet (a greyed-out
/// skeleton stands in), so the screen doesn't jump as fixes arrive.
struct BeliefView: View {
    let belief: Belief?
    let start: Date?  // when the recording started, to show door times as clock times
    let message: String?
    let waiting: String
    var dial: LiveDial?  // the acceleration dial between beliefs

    var body: some View {
        let b = belief ?? Belief()
        VStack(alignment: .leading, spacing: 8) {
            if let message { Text(message).font(.footnote).foregroundStyle(.red) }
            StatusCard(belief: b, waiting: belief == nil ? waiting : nil)
            PlaceCard(belief: b)
            SensorRow(belief: b, live: dial)
            StopsCard(belief: b, start: start)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Miles and mph, or kilometres and km/h (Settings).
struct Units {
    static let key = "metricUnits"
    let metric: Bool

    var speedName: String { metric ? "km/h" : "mph" }
    func speed(_ metresPerSecond: Double) -> Double { metresPerSecond * (metric ? 3.6 : 2.23694) }
    func distance(_ metres: Double) -> String { String(format: "%.1f %@", metres / (metric ? 1000 : 1609.344), metric ? "km" : "mi") }
}

private func card<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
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
    /// accelerating (at part or full traction alike), as an arrow.
    private var regime: (name: String, icon: String, color: Color)? {
        let p = belief.regimeP
        guard p.count == 4 else { return nil }
        let options: [(name: String, icon: String, color: Color, p: Double)] = [
            ("Braking", "arrow.down.right", .red, p[0]),
            ("Coasting", "arrow.right", .blue, p[1]),
            ("Accelerating", "arrow.up.right", .green, p[2] + p[3]),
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

/// Where the train is: the last station, the next one, and how far along it has got.
private struct PlaceCard: View {
    fileprivate let belief: Belief
    @AppStorage(Units.key) private var metric = false
    @ScaledMetric(relativeTo: .subheadline) private var labelHeight: CGFloat = 38  // as in StationBar

    var body: some View {
        let u = Units(metric: metric)
        let p = belief.place
        return card {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    if let p {
                        Text(p.southbound ? "Southbound" : "Northbound").font(.subheadline.weight(.medium))
                        Spacer(minLength: 6)
                        if let other = p.alternative, p.confidence <= 0.9 {
                            Text("or \(stationShortName(other))").font(.caption).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.6)
                        }
                        Text(p.confidence > 0.9 ? "confident" : p.confidence > 0.6 ? "fairly sure" : "a guess")
                            .font(.caption.weight(.medium))
                            .padding(.horizontal, 8).padding(.vertical, 2)
                            .background((p.confidence > 0.9 ? Color.green : p.confidence > 0.6 ? .yellow : .orange).opacity(0.25), in: Capsule())
                    } else {
                        Label("Waiting for position fix…", systemImage: "location.magnifyingglass")
                            .font(.subheadline.weight(.medium)).foregroundStyle(.secondary)
                        Spacer()
                    }
                }
                .frame(height: 22)
                if let p {
                    StationBar(place: p, previous: previous(p), phase: phase(p),
                               moving: belief.modeP.first.map { $0 > 0.5 } ?? false, units: u)
                } else {
                    SegmentBar(progress: 0, moving: false, skeleton: true)
                    // the same two lines as the station bar's labels
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 1) {
                            Text("Station name").font(.subheadline.weight(.semibold))
                            Text(u.distance(0)).font(.footnote)
                        }
                        Spacer(minLength: 8)
                        VStack(alignment: .trailing, spacing: 1) {
                            Text("Station name").font(.subheadline.weight(.semibold))
                            Text(u.distance(0)).font(.footnote)
                        }
                    }
                    .lineLimit(1)
                    .frame(height: labelHeight, alignment: .top)
                    .redacted(reason: .placeholder)
                }
            }
        }
    }
}

/// How the position card draws the line: on the way between two stations (which includes
/// pulling in: the train at the leg's far end until the stop is counted); or standing at
/// a station, shown between the one before and the one after.
private enum PlacePhase { case between, station }

extension PlaceCard {
    /// The station of the real stop before the last one, if it can stand on the line next
    /// to the others.
    fileprivate func previous(_ p: Belief.Place) -> String? {
        let real = belief.stopLog.compactMap(\.station)
        guard real.count >= 2, real.last == p.last else { return nil }
        let name = real[real.count - 2]
        return name != p.last && name != p.next ? name : nil
    }

    fileprivate func phase(_ p: Belief.Place) -> PlacePhase {
        guard previous(p) != nil, !belief.modeP.isEmpty else { return .between }
        // Only once the latest stop has been counted (the train has stood for 10 s or so)
        // and taken to be at this station: until then `p` is still the leg being finished.
        guard belief.stopLog.last?.station == p.last, belief.distanceSinceStop < 50 else { return .between }
        // standing, and after that until the train is clearly moving
        return belief.modeP[0] < 0.8 ? .station : .between
    }
}

/// The line with its stations and the train. Stations are placed along it by a number:
/// 0 the left end, 1 the right end, outside that off the card. The three phases differ
/// only in those numbers, so a change of phase slides the stations to their new places.
private struct StationBar: View {
    let place: Belief.Place
    let previous: String?
    let phase: PlacePhase
    let moving: Bool
    let units: Units
    @ScaledMetric(relativeTo: .subheadline) private var labelHeight: CGFloat = 38  // a name, a distance under it

    private struct Node: Identifiable {
        let id: String  // the station's name
        let x: CGFloat
        var distance: String?
        var visible: Bool { x >= 0 && x <= 1 }
    }

    private var nodes: [Node] {
        var out: [Node] = []
        switch phase {
        case .between:
            if let previous { out.append(Node(id: previous, x: -1)) }
            out.append(Node(id: place.last, x: 0, distance: units.distance(place.metresFromLast)))
            if let next = place.next { out.append(Node(id: next, x: 1, distance: units.distance(place.metresToNext ?? 0))) }
        case .station:
            if let previous { out.append(Node(id: previous, x: 0)) }
            out.append(Node(id: place.last, x: 0.5))
            if let next = place.next { out.append(Node(id: next, x: 1)) }
        }
        return out
    }

    private var trainX: CGFloat {
        switch phase {
        case .between: place.next == nil ? 0 : CGFloat(place.progress)
        case .station: 0.5
        }
    }

    var body: some View {
        VStack(spacing: 6) {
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
            GeometryReader { g in
                ZStack(alignment: .topLeading) {
                    ForEach(nodes) { node in
                        let side = phase == .station && node.x != 0.5
                        let edge = min(max(node.x, 0), 1)
                        let align: HorizontalAlignment = edge == 0 ? .leading : edge == 1 ? .trailing : .center
                        // the name, and under it the distance to it
                        VStack(alignment: align, spacing: 1) {
                            Text(stationShortName(node.id))
                                .font(side ? .footnote : .subheadline.weight(.semibold))
                                .foregroundStyle(side ? .secondary : .primary)
                                .minimumScaleFactor(0.6)
                            if let d = node.distance { distance(d) }
                        }
                        .lineLimit(1)
                        // each station gets its own share of the width, so names never overlap
                        .frame(width: g.size.width * labelShare(node) - 4, alignment: Alignment(horizontal: align, vertical: .top))
                        // left-aligned at 0, centred at 0.5, right-aligned at 1
                        // (a station off the card is laid out at the edge and then pushed out
                        // with an offset: laid out beyond the edge it would shift all the others)
                        .alignmentGuide(.leading) { d in -edge * (g.size.width - d.width) }
                        .offset(x: (node.x - edge) * g.size.width * 0.5)
                        .opacity(node.visible ? 1 : 0)
                    }
                    if place.next == nil, phase == .between {
                        Text("end of the line").font(.subheadline).foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .trailing)
                    }
                }
                .frame(width: g.size.width, height: labelHeight, alignment: .topLeading)
            }
            .frame(height: labelHeight)
        }
        // only a change of phase is animated: the train's own progress, or a jump to
        // another station, is not
        .animation(.easeInOut(duration: 0.7), value: phase)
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

/// The stops so far: when the doors opened and closed at each (the start of each chime;
/// a dash where none was heard). The latest few, newest first; rows not yet filled are
/// greyed out. A stop the model takes to be somewhere other than a station (a hold at a
/// signal) says so.
private struct StopsCard: View {
    let belief: Belief
    let start: Date?
    private static let rows = 4

    private func time(_ second: Int?) -> String {
        guard let second else { return "–" }
        guard let start else { return String(format: "%d:%02d", second / 60, second % 60) }
        return start.addingTimeInterval(Double(second)).formatted(date: .omitted, time: .standard)
    }

    var body: some View {
        // station names are only worth showing once the fix is confident
        let confident = (belief.place?.confidence ?? 0) > 0.9
        let stops = confident ? Array(belief.stopLog.suffix(Self.rows).reversed()) : []
        return card {
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 5) {
                GridRow {
                    Text("Station")
                    Text("Doors opened").gridColumnAlignment(.trailing)
                    Text("Doors closed").gridColumnAlignment(.trailing)
                }
                .font(.caption.weight(.medium)).foregroundStyle(.secondary)
                ForEach(0..<Self.rows, id: \.self) { k in
                    GridRow {
                        if k < stops.count {
                            if let station = stops[k].station {
                                Text(stationShortName(station)).font(.subheadline.weight(.semibold)).lineLimit(1).minimumScaleFactor(0.7)
                            } else {
                                Text("Not a station").font(.subheadline).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.7)
                            }
                            Text(time(stops[k].opened))
                            Text(time(stops[k].closed))
                        } else {
                            Group {
                                Text("Station name").font(.subheadline.weight(.semibold))
                                Text("0:00:00 PM")
                                Text("0:00:00 PM")
                            }
                            .redacted(reason: .placeholder).opacity(0.5)
                        }
                    }
                    .font(.subheadline.monospacedDigit())
                    .frame(height: 20)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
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
        .frame(width: 132, height: 132)
        .frame(maxWidth: .infinity)
        .accessibilityHidden(true)
    }
}

/// How good each source of information is right now, as three coloured icons; tap for a
/// line of explanation each. Green good, yellow fair, red missing, grey not in play.
private struct SensorRow: View {
    let belief: Belief
    let live: LiveDial?
    @State private var expanded = ProcessInfo.processInfo.arguments.contains("-expandsensors")  // (the flag: for screenshots)

    private struct Item: Identifiable {
        let id: String  // the name shown
        let icon: String  // "wheel" and "spring" are our own drawings
        let color: Color
        let state: String
        var number: String?
    }

    private static func pen(_ size: CGFloat) -> StrokeStyle {
        StrokeStyle(lineWidth: size * 0.055, lineCap: .round, lineJoin: .round)
    }

    /// Every sensor looks the same: a disc tinted with its status colour, and on it a plain
    /// glyph of one weight and size in that colour. The glyph says which sensor; the colour
    /// alone says how it is doing.
    private func badge(_ item: Item, size: CGFloat) -> some View {
        ZStack {
            Circle().fill(item.color.opacity(item.color == .gray ? 0.15 : 0.2))
            if item.icon == "wheel" || item.icon == "spring" {
                Group {
                    if item.icon == "wheel" { TrainWheel().stroke(item.color, style: Self.pen(size)) } else { MassOnSpring().stroke(item.color, style: Self.pen(size)) }
                }
                .frame(width: size * 0.64, height: size * 0.5)
            } else {
                Image(systemName: item.icon).font(.system(size: size * 0.46, weight: .semibold)).foregroundStyle(item.color)
            }
        }
        .frame(width: size, height: size)
    }

    /// Evidence is a log likelihood ratio: how many times likelier this measurement makes
    /// the believed speed than an average speed. Shown as that factor.
    private static func grade(_ evidence: Double) -> (Color, String, String) {
        let factor = exp(evidence)
        let number = factor >= 10 ? String(format: "%.0f×", factor) : String(format: "%.1f×", factor)
        return evidence >= 1.5 ? (.green, "clear", number) : evidence >= 0.6 ? (.yellow, "faint", number) : (.red, "not found", number)
    }

    private var items: [Item] {
        let b = belief
        guard b.phoneP.count == 3 else {  // nothing measured yet
            return [("Steadiness", "iphone"), ("Acceleration", "spring"), ("Motor tone", "waveform"),
                    ("Wheel vibration", "wheel")].map { Item(id: $0.0, icon: $0.1, color: .gray, state: "waiting") }
        }
        let phone = b.phoneP.indices.max { b.phoneP[$0] < b.phoneP[$1] } ?? 2
        let moving = b.stops > 0 && (b.modeP.first ?? 0) > 0.5
        var out = [Item(id: "Steadiness", icon: "iphone", color: [.green, .yellow, .red][phone],
                        state: ["lying still", "held", "moving"][phone],
                        number: String(format: "%.0f %%", b.phoneP[phone] * 100))]

        let idle = b.stops > 0 ? "stopped" : "waiting"
        if let a = b.accelReading {
            out.append(Item(id: "Acceleration", icon: "spring", color: .green, state: "in use",
                            number: String(format: "%+.2f m/s²", a)))
        } else {
            out.append(Item(id: "Acceleration", icon: "spring", color: .yellow, state: "calibrating"))
        }

        if !moving {
            out.append(Item(id: "Motor tone", icon: "waveform", color: .gray, state: idle))
        } else if b.speedMean < 10 {
            out.append(Item(id: "Motor tone", icon: "waveform", color: .gray, state: "too slow"))
        } else if let e = b.toneEvidence {
            let (c, word, number) = Self.grade(e)
            out.append(Item(id: "Motor tone", icon: "waveform", color: c, state: word, number: number))
        }

        if !moving {
            out.append(Item(id: "Wheel vibration", icon: "wheel", color: .gray, state: idle))
        } else if phone == 2 {
            out.append(Item(id: "Wheel vibration", icon: "wheel", color: .gray, state: "phone moving"))
        } else if let e = b.wheelEvidence {
            let (c, word, number) = Self.grade(e)
            out.append(Item(id: "Wheel vibration", icon: "wheel", color: c, state: word, number: number))
        } else {
            out.append(Item(id: "Wheel vibration", icon: "wheel", color: .gray, state: "no reading yet"))
        }
        return out
    }

    var body: some View {
        card {
            VStack(alignment: .leading, spacing: 8) {
                Button { withAnimation(.easeInOut(duration: 0.15)) { expanded.toggle() } } label: {
                    HStack(spacing: 0) {
                        ForEach(items) { item in
                            badge(item, size: 34)
                            .frame(maxWidth: .infinity)
                            .accessibilityElement(children: .ignore)
                            .accessibilityLabel("\(item.id): \(item.state)")
                        }
                        Image(systemName: "chevron.down").font(.footnote.weight(.semibold)).foregroundStyle(.secondary)
                            .rotationEffect(.degrees(expanded ? 180 : 0))
                            .frame(width: 24)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                if expanded {
                    ForEach(items) { item in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Circle().fill(item.color).frame(width: 8, height: 8).alignmentGuide(.firstTextBaseline) { $0[.bottom] }
                            Text("**\(item.id)**: \(item.state)").font(.footnote)
                            Spacer(minLength: 6)
                            if let number = item.number {
                                Text(number).font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
                            }
                        }
                    }
                    if let dial = belief.accelDial {
                        Divider().padding(.vertical, 2)
                        AccelDialView(dial: dial, live: live)
                    }
                }
            }
        }
    }
}

/// A railway wheel on its rail, shaking: one ring for the tyre, a hub, the rail, and
/// vibration marks to either side. Drawn in the manner of the system's symbols.
private struct TrainWheel: Shape {
    func path(in r: CGRect) -> Path {
        var p = Path()
        let railY = r.maxY
        let radius = r.height / 2 * 0.72
        let c = CGPoint(x: r.midX, y: railY - radius - r.height * 0.07)
        p.addEllipse(in: CGRect(x: c.x - radius, y: c.y - radius, width: 2 * radius, height: 2 * radius))
        p.addEllipse(in: CGRect(x: c.x - radius * 0.28, y: c.y - radius * 0.28, width: 0.56 * radius, height: 0.56 * radius))
        p.move(to: CGPoint(x: r.minX, y: railY))
        p.addLine(to: CGPoint(x: r.maxX, y: railY))
        // vibration: two short arcs off each side of the tyre, the outer one shorter
        let arcs: [(reach: CGFloat, half: Double)] = [(1.4, 30), (1.8, 20)]
        for side in [180.0, 0.0] {
            for (reach, half) in arcs {
                let a0 = CGFloat((side - half) * Double.pi / 180)
                p.move(to: CGPoint(x: c.x + radius * reach * CGFloat(cos(Double(a0))), y: c.y + radius * reach * CGFloat(sin(Double(a0)))))
                p.addArc(center: c, radius: radius * reach, startAngle: .degrees(side - half), endAngle: .degrees(side + half), clockwise: false)
            }
        }
        return p
    }
}

/// A mass on a spring, fixed to a wall on the left: what an accelerometer is.
private struct MassOnSpring: Shape {
    func path(in r: CGRect) -> Path {
        var p = Path()
        let y = r.midY
        // the wall
        p.move(to: CGPoint(x: r.minX, y: r.minY + r.height * 0.12))
        p.addLine(to: CGPoint(x: r.minX, y: r.maxY - r.height * 0.12))
        // the spring: a zigzag
        let x0 = r.minX, x1 = r.minX + r.width * 0.6, amp = r.height * 0.2
        let lead = r.width * 0.07, n = 4
        p.move(to: CGPoint(x: x0, y: y))
        p.addLine(to: CGPoint(x: x0 + lead, y: y))
        for k in 0..<n {
            let x = x0 + lead + (x1 - x0 - 2 * lead) * (CGFloat(k) + 0.5) / CGFloat(n)
            p.addLine(to: CGPoint(x: x, y: y + (k % 2 == 0 ? -amp : amp)))
        }
        p.addLine(to: CGPoint(x: x1 - lead, y: y))
        p.addLine(to: CGPoint(x: x1, y: y))
        // the mass
        let side = r.height * 0.56
        p.addRoundedRect(in: CGRect(x: x1, y: y - side / 2, width: min(side, r.maxX - x1), height: side),
                         cornerSize: CGSize(width: side * 0.18, height: side * 0.18))
        return p
    }
}

/// A line from the last station to the next with the train on it.
private struct SegmentBar: View {
    let progress: Double
    let moving: Bool
    var skeleton = false  // no train, no progress: just the line

    var body: some View {
        GeometryReader { g in
            let w = g.size.width - 28
            ZStack(alignment: .leading) {
                Capsule().fill(Color(.systemGray4)).frame(height: 6).padding(.horizontal, 14)
                Capsule().fill(.blue).frame(width: max(w * progress, 0), height: 6).padding(.leading, 14)
                Circle().fill(skeleton ? Color(.systemGray4) : .blue).frame(width: 12, height: 12).offset(x: 8)
                Circle().strokeBorder(Color(.systemGray2), lineWidth: 3).background(Circle().fill(Color(.systemBackground)))
                    .frame(width: 12, height: 12).offset(x: g.size.width - 20)
                if !skeleton {
                Image(systemName: "tram.fill")
                    .font(.system(size: 15))
                    .foregroundStyle(.white)
                    .frame(width: 28, height: 28)
                    .background(moving ? Color.blue : .teal, in: Circle())
                    .offset(x: w * progress)  // (not animated: a jump to another station shouldn't slide)
                }
            }
            .frame(height: 28)
        }
        .frame(height: 28)
    }
}
