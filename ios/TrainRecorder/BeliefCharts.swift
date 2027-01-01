import SwiftUI

// The charts of the Sensors and Belief tabs: the filter's marginals (its states and its
// speed), the level measurements, and the line spectra the combs read.

/// A card's title line: what it shows, and on the right a short note.
private func chartHeader(_ title: String, _ note: String? = nil) -> some View {
    HStack {
        Text(title)
        Spacer()
        if let note { Text(note).monospacedDigit() }
    }
    .font(.caption.weight(.medium)).foregroundStyle(.secondary)
}

// MARK: Belief tab

/// Shared perceptual heatmap palette: card track -> blue -> purple -> pink -> orange.
private struct HeatmapStops {
    let track, blue, purple, pink, orange: Color.Resolved

    init(_ env: EnvironmentValues) {
        track = Color(.systemGray5).resolve(in: env)
        blue = Color.blue.resolve(in: env)
        purple = Color.purple.resolve(in: env)
        pink = Color.pink.resolve(in: env)
        orange = Color.orange.resolve(in: env)
    }

    func color(_ intensity: Double) -> Color {
        let x = Float(min(max(intensity, 0), 1))
        if x <= 0.002 { return Color(track) }
        func lerp(_ a: Color.Resolved, _ b: Color.Resolved, _ t: Float) -> Color {
            Color(Color.Resolved(
                red: a.red + (b.red - a.red) * t,
                green: a.green + (b.green - a.green) * t,
                blue: a.blue + (b.blue - a.blue) * t,
                opacity: a.opacity + (b.opacity - a.opacity) * t
            ))
        }
        if x < 0.28 { return lerp(track, blue, x / 0.28) }
        if x < 0.55 { return lerp(blue, purple, (x - 0.28) / 0.27) }
        if x < 0.80 { return lerp(purple, pink, (x - 0.55) / 0.25) }
        return lerp(pink, orange, (x - 0.80) / 0.20)
    }
}

/// P(state) and P(speed) on one horizontal axis as a colored heatmap row: the four discrete
/// standing states on the left (opening, open, closing, closed) and all moving speeds on the
/// right, with their icons and speed ticks directly under the row.
struct StateSpeedChart: View {
    let belief: Belief
    @AppStorage(Units.key) private var metric = false
    @Environment(\.self) private var env

    private struct DiscreteState {
        let name: String
        let icon: String
        let p: Double
        let color: Color
    }

    private var discreteStates: [DiscreteState] {
        let m = belief.modeP
        guard m.count >= 5 else { return [] }
        let closed = m[1] + (m.count > 5 ? m[5] : 0)
        return [
            DiscreteState(name: "Doors opening", icon: "arrow.left.and.line.vertical.and.arrow.right", p: m[2], color: .green),
            DiscreteState(name: "Doors open", icon: "door.left.hand.open", p: m[3], color: .green),
            DiscreteState(name: "Doors closing", icon: "arrow.right.and.line.vertical.and.arrow.left", p: m[4], color: .orange),
            DiscreteState(name: "Doors closed", icon: "door.left.hand.closed", p: closed, color: .teal),
        ]
    }

    private static let discreteFraction: CGFloat = 0.24
    private static let gap: CGFloat = 6
    private static let rowHeight: CGFloat = 24

    var body: some View {
        let u = Units(metric: metric)
        let states = discreteStates
        let p = belief.speedP
        let movingCount = max(p.count - 1, 0)
        let maxV = belief.speedStep * Double(max(movingCount, 1))
        let stops = HeatmapStops(env)
        card {
            VStack(alignment: .leading, spacing: 6) {
                chartHeader("State & speed", u.speedName)
                if states.isEmpty || movingCount == 0 {
                    waitingText("Waiting for the first second…").frame(height: 52)
                } else {
                    VStack(spacing: 0) {
                        Canvas { g, size in
                            let discW = size.width * Self.discreteFraction
                            let speedX = discW + Self.gap
                            let speedW = max(size.width - speedX, 1)
                            let h = size.height

                            // Left strip: 4 discrete stopped states
                            let discRect = CGRect(x: 0, y: 0, width: discW, height: h)
                            g.drawLayer { layer in
                                layer.clip(to: Path(roundedRect: discRect, cornerRadius: 5))
                                let cw = discW / CGFloat(states.count)
                                for (k, st) in states.enumerated() {
                                    let intensity = pow(min(max(st.p, 0), 1), 0.55)
                                    let cell = CGRect(x: CGFloat(k) * cw, y: 0, width: cw + 0.5, height: h)
                                    layer.fill(Path(cell), with: .color(stops.color(intensity)))
                                    if k > 0 {
                                        var sep = Path()
                                        sep.move(to: CGPoint(x: CGFloat(k) * cw, y: 0))
                                        sep.addLine(to: CGPoint(x: CGFloat(k) * cw, y: h))
                                        layer.stroke(sep, with: .color(Color(.secondarySystemBackground).opacity(0.6)), lineWidth: 1)
                                    }
                                }
                            }

                            // Right strip: continuous moving speeds (density scaled so sharp peaks glow hot)
                            let speedRect = CGRect(x: speedX, y: 0, width: speedW, height: h)
                            let dv = max(belief.speedStep, 1e-6)
                            g.drawLayer { layer in
                                layer.clip(to: Path(roundedRect: speedRect, cornerRadius: 5))
                                layer.fill(Path(speedRect), with: .color(stops.color(0)))
                                let bw = speedW / CGFloat(movingCount)
                                for j in 0..<movingCount {
                                    let prob = p[j + 1]
                                    if prob <= 1e-5 { continue }
                                    let density = prob / dv
                                    let intensity = pow(min(max(density * 2.0, 0), 1), 0.55)
                                    let rect = CGRect(x: speedX + CGFloat(j) * bw, y: 0, width: bw + 0.5, height: h)
                                    layer.fill(Path(rect), with: .color(stops.color(intensity)))
                                }
                            }
                        }
                        .frame(height: Self.rowHeight)

                        axis(u: u, states: states, maxV: maxV)
                    }
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("State and speed belief")
    }

    private func axis(u: Units, states: [DiscreteState], maxV: Double) -> some View {
        GeometryReader { g in
            let w = g.size.width
            let discW = w * Self.discreteFraction
            let speedX = discW + Self.gap
            let speedW = max(w - speedX, 1)
            let cw = discW / CGFloat(states.count)
            let maxShown = u.speed(maxV)

            // Axis baseline and tick marks
            Path { path in
                path.move(to: CGPoint(x: 0, y: 1.5))
                path.addLine(to: CGPoint(x: discW, y: 1.5))
                path.move(to: CGPoint(x: speedX, y: 1.5))
                path.addLine(to: CGPoint(x: w, y: 1.5))
                for s in stride(from: 0.0, through: maxShown, by: 20.0) {
                    let x = speedX + speedW * CGFloat(s / maxShown)
                    path.move(to: CGPoint(x: x, y: 1.5))
                    path.addLine(to: CGPoint(x: x, y: 5))
                }
            }
            .stroke(Color.secondary.opacity(0.4), lineWidth: 1)

            // Discrete state icons under their cells
            ForEach(Array(states.enumerated()), id: \.offset) { k, st in
                Image(systemName: st.icon)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(st.color.opacity(0.45 + 0.55 * min(st.p * 4, 1)))
                    .position(x: (CGFloat(k) + 0.5) * cw, y: 14)
            }

            // Speed ticks every 20 mph or km/h
            ForEach(Array(stride(from: 0.0, through: maxShown, by: 20.0)), id: \.self) { s in
                let x = speedX + speedW * CGFloat(s / maxShown)
                Text(verbatim: "\(Int(s))")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .fixedSize()
                    .position(x: min(max(x, speedX + 4), w - 10), y: 14)
            }
        }
        .frame(height: 24)
    }
}

/// P(position along the train) from the 1 Hz particle filter: a colored heatmap row across
/// the 7-car consist (Rear -> Middle -> Front) with car boundaries on the axis below.
struct TrainPositionChart: View {
    let belief: Belief
    @Environment(\.self) private var env

    private static let rowHeight: CGFloat = 24
    private static let cars = 7

    var body: some View {
        let hist = belief.trainPositionP
        let stops = HeatmapStops(env)
        card {
            VStack(alignment: .leading, spacing: 6) {
                chartHeader("Position along train")
                if hist.isEmpty {
                    waitingText("Waiting for the first stop…").frame(height: 44)
                } else {
                    VStack(spacing: 0) {
                        Canvas { g, size in
                            let rect = CGRect(origin: .zero, size: size)
                            let n = hist.count
                            let bw = size.width / CGFloat(n)
                            g.drawLayer { layer in
                                layer.clip(to: Path(roundedRect: rect, cornerRadius: 5))
                                layer.fill(Path(rect), with: .color(stops.color(0)))
                                for (k, p) in hist.enumerated() {
                                    // Scaled relative to uniform: 1x uniform -> gentle blue, 7x (1-car lock) -> hot peak
                                    let ratio = p * Double(n)
                                    let intensity = pow(min(max(ratio / Double(Self.cars), 0), 1), 0.6)
                                    let cell = CGRect(x: CGFloat(k) * bw, y: 0, width: bw + 0.5, height: size.height)
                                    layer.fill(Path(cell), with: .color(stops.color(intensity)))
                                }
                                // Subtle car dividers across the 7-car consist
                                for c in 1..<Self.cars {
                                    let x = size.width * CGFloat(c) / CGFloat(Self.cars)
                                    var sep = Path()
                                    sep.move(to: CGPoint(x: x, y: 0))
                                    sep.addLine(to: CGPoint(x: x, y: size.height))
                                    layer.stroke(sep, with: .color(Color(.secondarySystemBackground).opacity(0.45)), lineWidth: 1)
                                }
                            }
                        }
                        .frame(height: Self.rowHeight)

                        GeometryReader { g in
                            let w = g.size.width
                            Path { path in
                                path.move(to: CGPoint(x: 0, y: 1.5))
                                path.addLine(to: CGPoint(x: w, y: 1.5))
                                for c in 0...Self.cars {
                                    let x = min(max(w * CGFloat(c) / CGFloat(Self.cars), 0.5), w - 0.5)
                                    path.move(to: CGPoint(x: x, y: 1.5))
                                    path.addLine(to: CGPoint(x: x, y: 5))
                                }
                            }
                            .stroke(Color.secondary.opacity(0.4), lineWidth: 1)

                            HStack {
                                Text("Rear")
                                Spacer()
                                Text("Middle")
                                Spacer()
                                Text("Front")
                            }
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .padding(.top, 7)
                        }
                        .frame(height: 22)
                    }
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Position along train belief")
    }
}

private func waitingText(_ text: String) -> some View {
    Text(text).font(.subheadline).foregroundStyle(.secondary)
}

// MARK: Sensors tab

/// The latest second's level measurements as vertical bars (filled up to the reading),
/// each with a line where the belief expects it and a band of one sd about that line. A
/// bar the filter didn't weigh this second is greyed out (the vibration level counts only
/// while the phone rests; the rumble only once its offset has locked on, and then has no
/// expectation before that).
struct LevelBars: View {
    let levels: [Belief.Level]

    var body: some View {
        HStack(alignment: .bottom, spacing: 6) {
            ForEach(levels, id: \.name) { l in
                VStack(spacing: 4) {
                    Text(l.name).font(.caption2.weight(.medium)).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.5)
                    bar(l)
                    Text(String(format: "%.0f", l.x)).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
                .opacity(l.used ? 1 : 0.4)
            }
        }
    }

    private func bar(_ l: Belief.Level) -> some View {
        GeometryReader { g in
            let h = g.size.height
            let y = { (db: Double) -> CGFloat in
                let f = (db - l.range.lowerBound) / (l.range.upperBound - l.range.lowerBound)
                return h * (1 - CGFloat(min(max(f, 0), 1)))
            }
            ZStack(alignment: .bottom) {
                RoundedRectangle(cornerRadius: 4).fill(Color(.systemGray5))
                RoundedRectangle(cornerRadius: 4).fill(Color.blue).frame(height: h - y(l.x))
                if let e = l.expected {
                    // one sd either side of the expectation, then the expectation itself
                    Rectangle().fill(Color.orange.opacity(0.25))
                        .frame(height: max(y(e - l.sd) - y(e + l.sd), 1))
                        .position(x: g.size.width / 2, y: (y(e - l.sd) + y(e + l.sd)) / 2)
                    Path { p in p.move(to: CGPoint(x: -3, y: y(e))); p.addLine(to: CGPoint(x: g.size.width + 3, y: y(e))) }
                        .stroke(Color.orange, style: StrokeStyle(lineWidth: 2.5, dash: [4, 3]))  // (dashed like the combs' lines)
                }
            }
        }
        .frame(width: 18)
    }
}

/// A line spectrum the filter read (dB over the floor, the steady lines taken out; or with
/// `raw`, the power spectrum it was made from), drawn in bins of `pool` of its own,
/// with a dashed line where its comb expects each of its lines at the speed believed for
/// the second the spectrum describes (none while the train more likely stands there).
/// The x axis runs to where the comb's lines can reach.
struct CombChart: View {
    let title: String
    let spectrum: Belief.Spectrum?
    let maxHz: Double
    let tickHz: Double
    let unused: String  // what it says when the spectrum wasn't weighed
    let pool: Int  // bins of the spectrum drawn as one (their maximum, so peaks stay as tall)
    let raw: Bool  // the power spectrum it was made from instead (absolute dB)

    private var note: String? {
        guard let s = spectrum else { return nil }
        guard s.used else { return unused }
        return nil  // (standing shows as no lines)
    }

    var body: some View {
        card {
            VStack(alignment: .leading, spacing: 6) {
                if let note { chartHeader(title, note) } else { HStack { chartHeader(title); legend } }
                if let s = spectrum {
                    plot(s).frame(height: 120)
                    axis.frame(height: 16).padding(.leading, Self.gutter)
                } else {
                    waitingText("Waiting for the first spectrum…").frame(height: 136, alignment: .center)
                        .frame(maxWidth: .infinity)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title + " spectrum")
    }

    private func plot(_ s: Belief.Spectrum) -> some View {
        Canvas { g, size in
            let n = min(s.db.count, s.raw.count, Int(maxHz / s.hzPerBin) + 1)
            let width = Double(pool) * s.hzPerBin  // Hz per drawn bin
            let db = raw ? s.raw : s.db
            let bins = stride(from: 0, to: n, by: pool).map { Double(db[$0..<min($0 + pool, n)].max()!) }
            guard !bins.isEmpty else { return }
            // the scale, out to whole steps: cleaned, from 0 to at least 12 dB, else the tallest
            // peak shown; raw, the bins shown. A gridline and a label at every step.
            let lo = raw ? bins.min()! : 0, hi = raw ? bins.max()! : max(12, bins.max()!)
            let step: Double = raw ? (hi - lo > 60 ? 20 : 10) : (hi > 36 ? 12 : 6)
            let bottom = (lo / step).rounded(.down) * step
            let top = max((hi / step).rounded(.up) * step, bottom + step)
            let w = size.width - Self.gutter  // the plot, right of the labels
            func x(_ hz: Double) -> CGFloat { Self.gutter + w * CGFloat(hz / maxHz) }
            func y(_ db: Double) -> CGFloat { size.height * (1 - CGFloat(min(max((db - bottom) / (top - bottom), 0), 1))) }
            for db in stride(from: bottom, through: top, by: step) {
                if db > bottom {
                    var grid = Path()
                    grid.move(to: CGPoint(x: Self.gutter, y: y(db))); grid.addLine(to: CGPoint(x: size.width, y: y(db)))
                    g.stroke(grid, with: .color(.secondary.opacity(0.15)), lineWidth: 0.5)
                }
                g.draw(Text(verbatim: "\(Int(db))").font(.caption2.monospacedDigit()).foregroundStyle(.secondary),
                       at: CGPoint(x: Self.gutter - 4, y: min(max(y(db), 6), size.height - 6)), anchor: .trailing)
            }
            // the spectrum, one bar per drawn bin (each centred on its first bin's frequency)
            var bars = Path()
            for (k, db) in bins.enumerated() where db > bottom {
                let x0 = x(Double(k) * width - s.hzPerBin / 2), x1 = x(Double(k + 1) * width - s.hzPerBin / 2)
                bars.addRect(CGRect(x: x0, y: y(db), width: max(x1 - x0, 1), height: size.height - y(db)))
            }
            g.fill(bars, with: .color(.blue.opacity(s.used ? 1 : 0.35)))
            // where the comb expects the lines at the filter's speed
            if s.used, s.moving >= 0.5 {
                for hz in s.lines where hz <= maxHz {
                    var rule = Path()
                    rule.move(to: CGPoint(x: x(hz), y: 0)); rule.addLine(to: CGPoint(x: x(hz), y: size.height))
                    g.stroke(rule, with: .color(.orange), style: StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
                }
            }
            // baseline
            var base = Path()
            base.move(to: CGPoint(x: Self.gutter, y: size.height - 0.5)); base.addLine(to: CGPoint(x: size.width, y: size.height - 0.5))
            g.stroke(base, with: .color(.secondary.opacity(0.4)), lineWidth: 1)
        }
    }

    /// What the dashed orange lines are: the filter's.
    private var legend: some View {
        HStack(spacing: 4) {
            Path { p in p.move(to: CGPoint(x: 0, y: 4)); p.addLine(to: CGPoint(x: 14, y: 4)) }
                .stroke(Color.orange, style: StrokeStyle(lineWidth: 2, dash: [4, 3]))
                .frame(width: 14, height: 8)
            Text("filter")
        }
        .font(.caption2).foregroundStyle(.secondary)
    }

    /// The width left of the plot for the dB labels.
    private static let gutter: CGFloat = 28

    private var axis: some View {
        GeometryReader { g in
            ForEach(Array(stride(from: 0, through: maxHz, by: tickHz)), id: \.self) { hz in
                let x = g.size.width * CGFloat(hz / maxHz)
                Text(verbatim: hz + tickHz > maxHz ? "\(Int(hz)) Hz" : "\(Int(hz))")
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary).fixedSize()
                    .position(x: min(max(x, 6), g.size.width - 18), y: 8)
            }
        }
    }
}
