import SwiftUI

/// A stop at a station as it unfolds (docs/stop-timeline.md), in the place and the size of the
/// Trip tab's line between two stations (StationBar): the station's name; a bar of time from
/// the wheels stopping, with a tick where the wheels stopped or started, where the doors'
/// chimes began (their icons under the ticks, and the bar coloured while they sounded) and at
/// the scheduled departure (a clock under it); and how long the train has stood.
struct StopWidget: View {
    let name: String
    let instance: StopInstance
    /// In the instance's time: how far it is known (for one that hasn't ended), and when the
    /// trip is scheduled to leave.
    let now: Double
    let scheduled: Double?

    @ScaledMetric(relativeTo: .subheadline) private var nameHeight: CGFloat = 20
    @ScaledMetric(relativeTo: .footnote) private var iconHeight: CGFloat = 18
    @ScaledMetric(relativeTo: .footnote) private var iconGap: CGFloat = 17  // between two icons' middles, at least

    private static let barInset: CGFloat = 8

    private struct Mark: Identifiable {
        let id: Int
        let t: Double  // since the stop's start
        var icon: (name: String, color: Color, label: String)?
    }

    private struct Span: Identifiable {
        let id: Int
        let from: Double, to: Double
        let color: Color
    }

    private var elapsed: Double { max((instance.end ?? now) - instance.start, 0) }
    /// Since the stop's start; nil if the trip should have left before it.
    private var due: Double? { scheduled.map { $0 - instance.start }.flatMap { $0 >= 0 ? $0 : nil } }
    /// The time the bar's whole width stands for: it only grows once the stop outlasts it.
    private var width: Double { max(60, (due ?? 0) + 15, elapsed) }

    private var marks: [Mark] {
        var out = [Mark(id: -1, t: 0)]
        for (i, e) in instance.events.enumerated() {
            let t = e.t - instance.start
            switch e.kind {
            case .wheelStop, .wheelStart: if t > 0 { out.append(Mark(id: i, t: t)) }
            case .openStart: out.append(Mark(id: i, t: t, icon: ("door.left.hand.open", .green, "Doors opening")))
            case .closeStart: out.append(Mark(id: i, t: t, icon: ("door.left.hand.closed", .orange, "Doors closing")))
            case .openEnd, .closeEnd: break
            }
        }
        if let due { out.append(Mark(id: -2, t: due, icon: ("clock", .secondary, "Scheduled departure"))) }
        return out.sorted { $0.t < $1.t }
    }

    /// From each chime's start to its end, or so far.
    private var spans: [Span] {
        instance.events.enumerated().compactMap { i, e in
            guard e.kind == .openStart || e.kind == .closeStart else { return nil }
            let ending: StopInstance.Kind = e.kind == .openStart ? .openEnd : .closeEnd
            let to = instance.events[(i + 1)...].first { $0.kind == ending }?.t ?? instance.start + elapsed
            return Span(id: i, from: e.t - instance.start, to: to - instance.start, color: e.kind == .openStart ? .green : .orange)
        }
    }

    var body: some View {
        VStack(spacing: 4) {
            Text(name)
                .font(.subheadline.weight(.semibold)).lineLimit(1).minimumScaleFactor(0.6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .frame(height: nameHeight, alignment: .top)
            // the bar and the icons under it share a column, the time beside the bar
            HStack(alignment: .top, spacing: 6) {
                GeometryReader { g in
                    let w = g.size.width - 2 * Self.barInset
                    let x = { (t: Double) in Self.barInset + w * min(max(t / width, 0), 1) }
                    ZStack(alignment: .topLeading) {
                        Group {
                            Capsule().fill(Color(.systemGray4)).frame(width: w, height: 6).offset(x: Self.barInset)
                            Capsule().fill(.teal).frame(width: x(elapsed) - Self.barInset, height: 6).offset(x: Self.barInset)
                            ForEach(spans) { s in
                                Rectangle().fill(s.color).frame(width: max(x(s.to) - x(s.from), 2), height: 10).offset(x: x(s.from))
                            }
                            ForEach(marks) { m in
                                Capsule().fill(.primary).frame(width: 2, height: 18).offset(x: x(m.t) - 1)
                            }
                        }
                        .frame(height: 28)
                        ForEach(icons(x, within: g.size.width), id: \.mark.id) { i in
                            if let icon = i.mark.icon {
                                Image(systemName: icon.name).font(.footnote).foregroundStyle(icon.color)
                                    .accessibilityLabel(icon.label)
                                    .frame(width: iconGap, height: iconHeight)
                                    .offset(x: i.x - iconGap / 2, y: 28 + 4)
                            }
                        }
                    }
                }
                .frame(height: 28 + 4 + iconHeight)
                Text(String(format: "%d:%02d", Int(elapsed) / 60, Int(elapsed) % 60))
                    .font(.subheadline.weight(.semibold).monospacedDigit())
                    .fixedSize()
                    .frame(height: 28)
            }
        }
    }

    /// The marks with icons, and where those go: under their ticks, moved apart where they
    /// would overlap.
    private func icons(_ x: (Double) -> CGFloat, within total: CGFloat) -> [(mark: Mark, x: CGFloat)] {
        var out = marks.filter { $0.icon != nil }.map { (mark: $0, x: x($0.t)) }
        for i in out.indices.dropFirst() { out[i].x = max(out[i].x, out[i - 1].x + iconGap) }
        var limit = total - iconGap / 2
        for i in out.indices.reversed() {
            out[i].x = min(out[i].x, limit)
            limit = out[i].x - iconGap
        }
        return out
    }
}

/// A stop's widget on its own, behind its row in the stops table.
struct StopSheet: View {
    let widget: StopWidget
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            widget
                .padding(.horizontal, 20).padding(.top, 8)
                .frame(maxHeight: .infinity, alignment: .top)
                .navigationTitle("Stop")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
        .presentationDetents([.height(190)])
    }
}
