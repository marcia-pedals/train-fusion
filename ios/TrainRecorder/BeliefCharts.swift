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

/// The heatmap rows' colours: from the bars' grey track to blue.
private struct HeatmapColors {
    let track, blue: Color.Resolved

    init(_ env: EnvironmentValues) {
        track = Color(.systemGray5).resolve(in: env)
        blue = Color.blue.resolve(in: env)
    }

    func color(_ intensity: Double) -> Color {
        let t = Float(min(max(intensity, 0), 1))
        func lerp(_ a: Float, _ b: Float) -> Float { a + (b - a) * t }
        return Color(Color.Resolved(red: lerp(track.red, blue.red), green: lerp(track.green, blue.green),
                                    blue: lerp(track.blue, blue.blue), opacity: lerp(track.opacity, blue.opacity)))
    }

    /// Evenly spaced bins' intensities across `rect`, blended from each bin's middle to the next's.
    func shading(_ intensities: [Double], in rect: CGRect) -> GraphicsContext.Shading {
        let n = Double(intensities.count)
        let stops = intensities.enumerated().map { Gradient.Stop(color: color($1), location: (Double($0) + 0.5) / n) }
        return .linearGradient(Gradient(stops: stops), startPoint: CGPoint(x: rect.minX, y: rect.midY),
                               endPoint: CGPoint(x: rect.maxX, y: rect.midY))
    }
}

/// P(state) and P(speed) on one horizontal axis as a heatmap row: the four discrete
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
        let colors = HeatmapColors(env)
        card {
            VStack(alignment: .leading, spacing: 6) {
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
                                    layer.fill(Path(cell), with: .color(colors.color(intensity)))
                                }
                            }

                            // Right strip: continuous moving speeds (density scaled so sharp peaks are full blue)
                            let speedRect = CGRect(x: speedX, y: 0, width: speedW, height: h)
                            let dv = max(belief.speedStep, 1e-6)
                            let intensities = p.dropFirst().map { pow(min(max($0 / dv * 2.0, 0), 1), 0.55) }
                            g.fill(Path(roundedRect: speedRect, cornerRadius: 5), with: colors.shading(intensities, in: speedRect))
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

/// P(position along the train) from the 1 Hz particle filter: a heatmap row along
/// the 7-car consist from its north end to its south end, with a simplified diagram of the
/// Caltrain EMU cars underneath (North cab "N", five intermediate cars, South cab "S").
/// Until the first stop starts the filter, what it will start from: anywhere along the train alike.
struct TrainPositionChart: View {
    let belief: Belief
    @Environment(\.self) private var env

    private static let rowHeight: CGFloat = 24
    private static let diagramHeight: CGFloat = 20
    private static let cars = 7

    var body: some View {
        let hist = belief.trainPositionP.isEmpty
            ? [Double](repeating: 1 / Double(Self.cars), count: Self.cars) : belief.trainPositionP
        let colors = HeatmapColors(env)
        card {
            VStack(spacing: 4) {
                Canvas { g, size in
                    let rect = CGRect(origin: .zero, size: size)
                    // Relative to uniform: full blue at 7x (all of it within one car)
                    let intensities = hist.map { pow(min(max($0 * Double(hist.count) / Double(Self.cars), 0), 1), 0.6) }
                    g.fill(Path(roundedRect: rect, cornerRadius: 5), with: colors.shading(intensities, in: rect))
                }
                .frame(height: Self.rowHeight)

                Canvas { g, size in
                    drawEMU(&g, size: size)
                }
                .frame(height: Self.diagramHeight)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Position along train belief")
    }

    private func drawEMU(_ g: inout GraphicsContext, size: CGSize) {
        let w = size.width, h = size.height
        let slot = w / CGFloat(Self.cars)
        let gap: CGFloat = 2.4
        let wheelR: CGFloat = 1.8
        let yRail = h - 0.5
        let wheelY = yRail - wheelR
        let yTop: CGFloat = 1.0
        let yBot = yRail - 2 * wheelR
        let bodyH = max(yBot - yTop, 4)

        let fillColor = Color.secondary.opacity(0.20)
        let strokeColor = Color.secondary.opacity(0.90)
        let couplerColor = Color.secondary.opacity(0.55)
        let railColor = Color.secondary.opacity(0.45)
        let labelColor = Color.primary.opacity(0.72)
        let strokeStyle = StrokeStyle(lineWidth: 1.1, lineCap: .round, lineJoin: .round)

        // Rail line
        var rail = Path()
        rail.move(to: CGPoint(x: 0, y: yRail))
        rail.addLine(to: CGPoint(x: w, y: yRail))
        g.stroke(rail, with: .color(railColor), style: StrokeStyle(lineWidth: 0.9, lineCap: .round))

        // Gangways / couplers between adjacent cars
        for c in 1..<Self.cars {
            let cx = CGFloat(c) * slot
            let rect = CGRect(x: cx - gap / 2 - 0.3, y: yTop + 0.24 * bodyH, width: gap + 0.6, height: 0.52 * bodyH)
            g.fill(Path(rect), with: .color(couplerColor))
        }

        for c in 0..<Self.cars {
            let x0 = CGFloat(c) * slot + (c == 0 ? 0.5 : gap / 2)
            let x1 = CGFloat(c + 1) * slot - (c == Self.cars - 1 ? 0.5 : gap / 2)
            let cw = max(x1 - x0, 2)

            // Two bogie wheel pairs per car
            let bogies: [CGFloat] = c == 0 ? [0.28, 0.76] : (c == Self.cars - 1 ? [0.24, 0.72] : [0.23, 0.77])
            for bf in bogies {
                let bx = x0 + bf * cw
                for dx in [-2.6 as CGFloat, 2.6] {
                    let wr = CGRect(x: bx + dx - wheelR, y: wheelY - wheelR, width: 2 * wheelR, height: 2 * wheelR)
                    g.fill(Path(ellipseIn: wr), with: .color(strokeColor))
                }
            }

            if c == 0 || c == Self.cars - 1 {
                let noseLeft = c == 0
                let cab = cabPath(x0: x0, x1: x1, yTop: yTop, yBot: yBot, noseLeft: noseLeft)
                g.fill(cab, with: .color(fillColor))
                g.stroke(cab, with: .color(strokeColor), style: strokeStyle)

                let tx = x0 + (noseLeft ? 0.57 : 0.43) * cw
                g.draw(
                    Text(verbatim: noseLeft ? "N" : "S")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(labelColor),
                    at: CGPoint(x: tx, y: (yTop + yBot) / 2),
                    anchor: .center
                )
            } else {
                let body = Path(roundedRect: CGRect(x: x0, y: yTop, width: cw, height: bodyH), cornerRadius: 1.4)
                g.fill(body, with: .color(fillColor))
                g.stroke(body, with: .color(strokeColor), style: strokeStyle)
            }
        }
    }

    private func cabPath(x0: CGFloat, x1: CGFloat, yTop: CGFloat, yBot: CGFloat, noseLeft: Bool) -> Path {
        let w = x1 - x0, h = yBot - yTop, r: CGFloat = 1.4
        var p = Path()
        if noseLeft {
            p.move(to: CGPoint(x: x1 - r, y: yTop))
            p.addLine(to: CGPoint(x: x0 + 0.30 * w, y: yTop))
            p.addCurve(to: CGPoint(x: x0, y: yBot - 0.22 * h),
                       control1: CGPoint(x: x0 + 0.15 * w, y: yTop),
                       control2: CGPoint(x: x0 + 0.03 * w, y: yTop + 0.38 * h))
            p.addQuadCurve(to: CGPoint(x: x0 + 0.07 * w, y: yBot),
                           control: CGPoint(x: x0, y: yBot - 0.03 * h))
            p.addLine(to: CGPoint(x: x1 - r, y: yBot))
            p.addQuadCurve(to: CGPoint(x: x1, y: yBot - r), control: CGPoint(x: x1, y: yBot))
            p.addLine(to: CGPoint(x: x1, y: yTop + r))
            p.addQuadCurve(to: CGPoint(x: x1 - r, y: yTop), control: CGPoint(x: x1, y: yTop))
        } else {
            p.move(to: CGPoint(x: x0 + r, y: yTop))
            p.addLine(to: CGPoint(x: x1 - 0.30 * w, y: yTop))
            p.addCurve(to: CGPoint(x: x1, y: yBot - 0.22 * h),
                       control1: CGPoint(x: x1 - 0.15 * w, y: yTop),
                       control2: CGPoint(x: x1 - 0.03 * w, y: yTop + 0.38 * h))
            p.addQuadCurve(to: CGPoint(x: x1 - 0.07 * w, y: yBot),
                           control: CGPoint(x: x1, y: yBot - 0.03 * h))
            p.addLine(to: CGPoint(x: x0 + r, y: yBot))
            p.addQuadCurve(to: CGPoint(x: x0, y: yBot - r), control: CGPoint(x: x0, y: yBot))
            p.addLine(to: CGPoint(x: x0, y: yTop + r))
            p.addQuadCurve(to: CGPoint(x: x0 + r, y: yTop), control: CGPoint(x: x0, y: yTop))
        }
        p.closeSubpath()
        return p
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
