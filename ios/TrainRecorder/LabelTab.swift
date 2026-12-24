import SwiftUI

/// How the Labels tab changes a recording in progress. A playback has none: its labels are
/// only shown.
struct Labelling {
    let editRide: () -> Void
    let markWheel: (Double) -> Void  // the wheels started or stopped at this uptime
    let deleteWheel: (Int) -> Void  // the index in wheelTimes
}

/// What the rider says about the ride: the car, and when the wheels started or stopped
/// turning (a button to tap as they do, over a table of the times tapped, newest first,
/// each with the station nearest to where the train was).
struct LabelTab: View {
    let start: Date?
    let ride: RideInfo?
    let wheelTimes: [Double]  // seconds into the recording, in order
    let track: Track?  // what says which station each was nearest to
    let labelling: Labelling?
    /// The one being deleted, once confirmed: its index, and what the table says of it.
    @State private var deleting: Row?

    private struct Row: Identifiable {
        let id: Int  // the index in wheelTimes
        let time: String
        let station: String
    }

    /// Clock times to the millisecond, in 12 or 24 hours as the phone is set.
    private static let clock: DateFormatter = {
        let f = DateFormatter()
        f.setLocalizedDateFormatFromTemplate("jmmssSSS")
        return f
    }()

    private var rows: [Row] {
        wheelTimes.enumerated().reversed().map { i, t in
            Row(id: i, time: start.map { Self.clock.string(from: $0.addingTimeInterval(t)) } ?? String(format: "%.3f s", t),
                       station: track?.nearestStation(to: t) ?? "–")
        }
    }

    var body: some View {
        VStack(spacing: 8) {
            CarRow(ride: ride, onEdit: labelling?.editRide)
            // (not in what scrolls: a scroll view holds touches back for a moment)
            if let labelling { WheelButton(onTap: labelling.markWheel) }
            table
        }
        .alert("Delete this wheel start/stop?", isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
               presenting: deleting) { row in
            Button("Delete", role: .destructive) { labelling?.deleteWheel(row.id) }
            Button("Cancel", role: .cancel) {}
        } message: { row in
            Text("\(row.time) · \(row.station)")
        }
    }

    private var table: some View {
        VStack(spacing: 0) {
            HStack {
                Text("wheel start/stop").frame(maxWidth: .infinity, alignment: .leading)
                Text("closest station").frame(maxWidth: .infinity, alignment: .leading)
                if labelling != nil { Color.clear.frame(width: 44, height: 1) }
            }
            .font(.subheadline).foregroundStyle(.secondary)
            .padding(.vertical, 8)
            Divider()
            ScrollView {
                LazyVStack(spacing: 0) {
                    if wheelTimes.isEmpty {
                        Text("None marked").font(.subheadline).foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 12)
                    }
                    ForEach(rows) { row in
                        HStack {
                            Text(row.time).monospacedDigit().frame(maxWidth: .infinity, alignment: .leading)
                            Text(row.station).fontWeight(.semibold).frame(maxWidth: .infinity, alignment: .leading)
                            if labelling != nil {
                                Button { deleting = row } label: {
                                    Image(systemName: "trash").foregroundStyle(.red).frame(width: 44, height: 44).contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel("Delete \(row.time)")
                            }
                        }
                        .font(.subheadline)
                        .lineLimit(1).minimumScaleFactor(0.7)
                        .frame(height: 44)
                        Divider()
                    }
                }
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .padding(.horizontal, 4)
    }
}

/// The car typed in and where in it, on one line, and Edit (the sheet that asked for it).
private struct CarRow: View {
    let ride: RideInfo?
    let onEdit: (() -> Void)?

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
            if let onEdit { Button(ride?.car == nil ? "Enter" : "Edit", action: onEdit) }
        }
        .padding(.horizontal, 4).padding(.vertical, 8)
    }
}

/// The time given is when the finger came down, not when it was lifted.
private struct WheelButton: View {
    let onTap: (Double) -> Void
    @State private var pressed: Double?

    private struct Style: ButtonStyle {
        let onPress: () -> Void

        func makeBody(configuration: Configuration) -> some View {
            configuration.label
                .font(.title3.weight(.semibold))
                .foregroundStyle(.white)
                .frame(maxWidth: .infinity, minHeight: 64)
                .background(Color.accentColor.opacity(configuration.isPressed ? 0.6 : 1), in: RoundedRectangle(cornerRadius: 14))
                .onChange(of: configuration.isPressed) { _, isPressed in if isPressed { onPress() } }
        }
    }

    var body: some View {
        Button("Wheel start/stop") {
            let now = Clock.uptime()
            // (VoiceOver taps without pressing: then a press remembered is an old one, let go elsewhere)
            onTap(pressed.flatMap { now - $0 < 5 ? $0 : nil } ?? now)
            pressed = nil
        }
        .buttonStyle(Style { pressed = Clock.uptime() })
    }
}

extension Ride {
    /// wheelStartStop in seconds into the recording.
    var wheelSeconds: [Double] { started.map { s in (wheelStartStop ?? []).map { $0 - s } } ?? [] }

    /// Where the train was, from the whole ride (nil without a saved trajectory).
    var track: Track? {
        guard let trajectory, let model = try? SharedModel.result.get() else { return nil }
        return Track(stepS: trajectory.stepS, positionM: trajectory.positionM,
                     stationM: model.track.stationM(southbound: direction != "northbound"), stations: model.track.stations,
                     confidence: stationConfidence ?? 0)
    }
}

extension RideInfo {
    init(_ train: Ride.Train) {
        self.init(trip: train.trip, car: train.car, position: Position(rawValue: train.position) ?? .unspecified,
                  end: train.end.flatMap(End.init(rawValue:)) ?? .unspecified)
    }
}
