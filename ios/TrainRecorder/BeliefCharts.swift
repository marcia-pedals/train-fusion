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

/// P(state): the stop cycle's five states, then the three ways of moving (accelerating at
/// part and at full traction together), one vertical bar each on a fixed scale of 0 to 1,
/// with the state's icon under it.
struct StatesChart: View {
    let belief: Belief

    private struct State: Identifiable {
        let name: String  // for VoiceOver
        let icon: String
        let p: Double
        let color: Color
        var id: String { name }
    }

    private var states: [State] {
        let m = belief.modeP, r = belief.regimeP
        guard m.count == 6, r.count == 4 else { return [] }
        return [
            State(name: "Stopped", icon: "pause.fill", p: m[1], color: .teal),
            State(name: "Doors opening", icon: "arrow.left.and.line.vertical.and.arrow.right", p: m[2], color: .green),
            State(name: "Doors open", icon: "door.left.hand.open", p: m[3], color: .green),
            State(name: "Doors closing", icon: "arrow.right.and.line.vertical.and.arrow.left", p: m[4], color: .orange),
            State(name: "Doors closed", icon: "door.left.hand.closed", p: m[5], color: .teal),
            State(name: "Accelerating", icon: "arrow.up.right", p: m[0] * (r[2] + r[3]), color: .green),
            State(name: "Cruising", icon: "arrow.right", p: m[0] * r[1], color: .blue),
            State(name: "Braking", icon: "arrow.down.right", p: m[0] * r[0], color: .red),
        ]
    }

    var body: some View {
        let states = states
        card {
            VStack(alignment: .leading, spacing: 6) {
                chartHeader("State")
                if states.isEmpty {
                    waitingText("Waiting for the first second…").frame(height: 150)
                } else {
                    HStack(alignment: .bottom, spacing: 4) {
                        ForEach(Array(states.enumerated()), id: \.element.id) { k, state in
                            if k == 5 { Divider().frame(height: 120).padding(.horizontal, 2) }  // standing | moving
                            column(state)
                        }
                    }
                }
            }
        }
    }

    private func column(_ state: State) -> some View {
        VStack(spacing: 4) {
            GeometryReader { g in
                ZStack(alignment: .bottom) {
                    RoundedRectangle(cornerRadius: 4).fill(Color(.systemGray5))
                    RoundedRectangle(cornerRadius: 4).fill(state.color)
                        .frame(height: g.size.height * CGFloat(min(max(state.p, 0), 1)))
                }
            }
            .frame(width: 14, height: 100)
            Image(systemName: state.icon).font(.footnote.weight(.semibold)).foregroundStyle(state.color)
                .frame(height: 20)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(state.name)
        .accessibilityValue(String(format: "%.0f percent", state.p * 100))
    }
}

/// P(speed), at the filter's own resolution (`speedStep`); standing is the bar at 0, in teal.
/// On a fixed scale of 0 to 1, a faint line at each half (unlabelled).
struct SpeedChart: View {
    let belief: Belief
    @AppStorage(Units.key) private var metric = false

    var body: some View {
        let u = Units(metric: metric)
        let p = belief.speedP
        let maxV = belief.speedStep * Double(max(p.count - 1, 1))
        card {
            VStack(alignment: .leading, spacing: 6) {
                chartHeader("Speed")
                if p.isEmpty {
                    waitingText("Waiting for the first second…").frame(height: 110)
                } else {
                    Canvas { g, size in
                        let w = size.width / CGFloat(p.count)
                        let plot = size.height - 1  // over the baseline
                        for level in [0.5, 1.0] {
                            var grid = Path()
                            let y = plot * (1 - level)
                            grid.move(to: CGPoint(x: 0, y: y)); grid.addLine(to: CGPoint(x: size.width, y: y))
                            g.stroke(grid, with: .color(.secondary.opacity(0.15)), lineWidth: 0.5)
                        }
                        var base = Path()
                        base.move(to: CGPoint(x: 0, y: size.height - 0.5)); base.addLine(to: CGPoint(x: size.width, y: size.height - 0.5))
                        g.stroke(base, with: .color(.secondary.opacity(0.4)), lineWidth: 1)
                        for (k, x) in p.enumerated() where x > 0 {
                            let h = CGFloat(min(x, 1)) * plot
                            guard h >= 0.5 else { continue }
                            let rect = CGRect(x: CGFloat(k) * w, y: size.height - 1 - h, width: max(w - 0.5, 1), height: h)
                            g.fill(Path(rect), with: .color(k == 0 ? .teal : .blue))
                        }
                    }
                    .frame(height: 110)
                    speedAxis(u, maxV: maxV)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Speed belief")
    }

    /// Tick labels under the bars, every 20 mph or km/h.
    private func speedAxis(_ u: Units, maxV: Double) -> some View {
        GeometryReader { g in
            let maxShown = u.speed(maxV)
            ForEach(Array(stride(from: 0, through: maxShown, by: 20)), id: \.self) { s in
                let x = g.size.width * CGFloat(s / maxShown)
                Text(verbatim: "\(Int(s))").font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                    .fixedSize()
                    .position(x: min(max(x, 6), g.size.width - 10), y: 7)
            }
            Text(u.speedName).font(.caption2).foregroundStyle(.secondary).fixedSize()
                .position(x: g.size.width - 12, y: 21)
        }
        .frame(height: 28)
    }
}

private func waitingText(_ text: String) -> some View {
    Text(text).font(.subheadline).foregroundStyle(.secondary)
}

// MARK: Sensors tab

/// The latest second's level measurements as vertical bars (filled up to the reading),
/// each with a line where the belief expects it and a band of one sd about that line. A
/// bar the filter didn't weigh this second is greyed out (the vibration levels count only
/// while the phone rests; the rumble only once its offset has locked on, and then has no
/// expectation before that).
struct LevelBars: View {
    let levels: [Belief.Level]

    var body: some View {
        HStack(alignment: .bottom, spacing: 6) {
            ForEach(levels, id: \.name) { l in
                VStack(spacing: 4) {
                    Text(l.name).font(.caption2.weight(.medium)).foregroundStyle(.secondary).lineLimit(1).fixedSize()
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
/// the second the spectrum describes (none while the train more likely stands there), and
/// a solid one where it expects them at the speed the spectrum alone backs most.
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
            // where the spectrum alone puts the lines (faint when it backs no speed much)
            if s.used, s.ownStrength > Self.ownMin {
                let opacity = min(1, 0.3 + 0.7 * (s.ownStrength - Self.ownMin) / (Self.ownFull - Self.ownMin))
                for hz in s.ownLines where hz <= maxHz {
                    var rule = Path()
                    rule.move(to: CGPoint(x: x(hz), y: 0)); rule.addLine(to: CGPoint(x: x(hz), y: size.height))
                    g.stroke(rule, with: .color(Self.ownColor.opacity(opacity)), lineWidth: 1.5)
                }
            }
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

    /// The spectrum's own lines: drawn once its likelihood backs a speed by more than
    /// `ownMin` (log, over the average across speeds), in full from `ownFull`.
    private static let ownMin = 0.5, ownFull = 3.0
    private static let ownColor = Color.purple

    /// Which lines are which: the filter's (dashed orange), the spectrum's own (purple).
    private var legend: some View {
        HStack(spacing: 10) {
            legendItem("filter") {
                Path { p in p.move(to: CGPoint(x: 0, y: 4)); p.addLine(to: CGPoint(x: 14, y: 4)) }
                    .stroke(Color.orange, style: StrokeStyle(lineWidth: 2, dash: [4, 3]))
            }
            legendItem("spectrum") {
                Path { p in p.move(to: CGPoint(x: 0, y: 4)); p.addLine(to: CGPoint(x: 14, y: 4)) }
                    .stroke(Self.ownColor, lineWidth: 2)
            }
        }
        .font(.caption2).foregroundStyle(.secondary)
    }

    private func legendItem<Mark: View>(_ name: String, @ViewBuilder _ mark: () -> Mark) -> some View {
        HStack(spacing: 4) {
            mark().frame(width: 14, height: 8)
            Text(name)
        }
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
