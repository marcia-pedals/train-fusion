import Foundation

/// The fitted model and the track, as exported by phone-sensor-fusion/app/export.py
/// (model.json in the app bundle). Everything that could be precomputed already is:
/// this file only describes the JSON.
struct Model: Decodable {
    struct Chime: Decodable { let log_in: [Double]; let log_out: [Double] }
    struct Partial: Decodable {
        let ratio: Double
        let bin: [Int]  // per speed state: spectrum bin to read, -1 = off the end
        let band: [Int]  // per speed state: row of `table`
        let table: [[Double]]  // [speed band][prominence bin] log-likelihood ratio
        let extra: Int  // extra max-pooling (bins each side) before the lookup
    }
    struct Comb: Decodable { let partials: [Partial]; let z_edges: [Double] }
    struct Level: Decodable {
        let mu: [Double]  // per state
        let sd: Double; let weight: Double
        // an AR(1) residual (the rumble): coefficient, innovation sd, weight
        let ar_phi: Double?; let ar_sd: Double?; let ar_weight: Double?
    }
    struct Accel: Decodable { let outlier: Double; let sd_outlier: Double }
    struct PowerGates: Decodable {
        let wheel_vib_db: [Double]
        let wheel_sway_db: [Double]
        let tone_rumble_db: [Double]
    }
    struct PF: Decodable {
        let N_TOTAL: Double; let K_INIT: Double; let K_MAX_CLUSTER: Double
        let CLUSTER_PRUNE_NATS: Double; let ONLINE_CHILD_PRUNE_NATS: Double
        let ESS_RATIO: Double; let PF_P_SKIP_KNOWN: Double
        let DELTA_MAX_M: Double; let DELTA_RESAMPLE_JITTER_M: Double; let DELTA_HANDLED_WALK_SD_M: Double
        let POS_STEP_NOISE_M: Double; let SCALE_SD: Double; let SCALE_TAU_S: Double; let VSD_POS_FACTOR: Double
        let MIN_LEG_M: Double; let PASS_MARGIN_M: Double; let SPOT_SNAP_SD_M: Double
        let STOP_CORE_WEIGHT: Double; let STOP_CORE_MIN_SD_M: Double; let STOP_CORE_REL_SD: Double
        let STOP_TAIL_MIN_B_M: Double; let STOP_TAIL_REL_B: Double
        let P_CHIME_OFF_STATION: Double; let P_UNEXPLAINED_STOP: Double; let P_UNSERVED_STOP: Double
        let SILENT_STOP_MIN_S: Double; let SILENT_STOP_TOL_M: Double; let P_SILENT_STOP: Double
        let TERMINUS_OVERSHOOT_M: Double; let REWIND_DELAY_S: Double
        let YAW_SPREAD_SCALE: Double; let YAW_SD: Double; let YAW_CROSS_SD: Double
        let YAW_OUTLIER: Double; let YAW_OUTLIER_SD: Double
        let YAW_WEIGHT: Double; let YAW_CROSS_WEIGHT: Double
        let YAW_FEEDBACK_MIN_CURV: Double; let MIN_YAW_CROSS_V: Double
        let MIN_MAG_ACCURACY: Double; let HEADING_SD: Double; let HEADING_P_BAD: Double
        let HEADING_VS_ANY: Double; let HEADING_EMA_MAX_N: Double
        let sigma_levels_m: [Double]
    }
    /// The phone's state from each second's log10 gyro RMS: resting below `resting_max`,
    /// held below `held_max`, else handled (features/phone_state.py).
    struct Phone: Decodable { let resting_max: Double; let held_max: Double }
    struct Bins: Decodable { let `in`: [Int]; let side: [Int] }
    struct ChimeDSP: Decodable {
        let nwin: Int; let hop: Int; let db: Float; let min_partials: Int
        let window: [Float]; let open: [Bins]; let close: [Bins]
        let open_veto: [Bins]  // a door-open frame doesn't count if all of these are present too
        let close_fundamental: Bins  // a door-close frame counts only if this is `fundamental_db` up
        let fundamental_db: Float
    }
    /// What is taken out of a line spectrum before the tables see it: per bin, a
    /// percentile of the excess power over the `window` seconds ending `gap` before.
    struct Steady: Decodable { let window: Int; let gap: Int; let percentile: Double }
    struct LineDSP: Decodable {
        let nwin: Int; let nfft: Int; let hop: Int?; let bins: Int; let median: Int; let pool: Int; let window: [Float]
    }
    struct DSP: Decodable {
        let fs: Int
        let decimate_taps: [Float]
        let chime: ChimeDSP
        let tone: LineDSP
        let accel: LineDSP
        let rumble_sos: [[Double]]
        let vib_sos: [[Double]]
        let gyro_sos: [[Double]]  // the low-pass before the gyro's level
        let sway_sos: [[Double]]  // the carbody's sway, in the gyro frame
    }
    /// One track of one section of the line. Positions on it are metres into the section
    /// along this track, increasing southwards; not comparable with another track's.
    struct Profile: Decodable {
        let section: String; let track: String
        let station_s: [Double]  // where a train stands at each station
        let step: Double; let curvature: [Double]; let heading_south: [Double]
    }
    struct Track: Decodable {
        let stations: [String]  // north to south
        let profiles: [Profile]
        /// Where a train of a direction stands at each of `stations`, on its usual track.
        func stationM(southbound: Bool) -> [Double] { profiles[southbound ? south : north].station_s }
        let south: Int; let north: Int  // in profiles: the track a train of each direction runs on
        let declination: Double
    }

    /// The 10 Hz stop-event HMM (model/stop_events.py) and the constants of the stop
    /// instances made from it (model/stop_timeline.py).
    struct StopEvents: Decodable {
        struct Gauss: Decodable { let mu: [Double]; let sd: [Double] }  // per group of states
        struct Constants: Decodable {
            let W_OPEN_CHIME: Double; let W_CLOSE_CHIME: Double; let W_ACCEL: Double; let W_DA: Double; let W_HMAG: Double
            let W_VIB: Double; let W_SWAY: Double; let W_RUMBLE: Double
            let W_FAST_VETO: Double; let W_CHIME_FAST: Double; let W_STOP_CTX: Double
            let V_FAST: Double; let V_CHIME_FAST: Double; let ACCEL_TURN_GATE: Double
            let ACCEL_OUTLIER_EPS: Double; let ACCEL_OUTLIER_SD: Double
            let LEVEL_OUTLIER_EPS: Double; let LEVEL_OUTLIER_FLOOR: Double
            let SETTLE_LAG_TICKS: Double; let LOOKBACK: Double; let HOLD_CONFIRM_S: Double
            let STATION_TOL_M: Double; let STATION_P_MIN: Double; let STATION_CHIME_MAX_M: Double
            let FORCE_CLOSE_V: Double; let FORCE_CLOSE_S: Double; let FORCE_CLOSE_SLOW_V: Double; let FORCE_CLOSE_MIN_AGE_S: Double
            let MERGE_DIST_M: Double; let MERGE_MAX_V: Double
        }
        let transitions: [[Double]]  // [from, to, probability]
        let prior: [Double]
        let mode: [Int]  // mode of every state, as in `Model.mode`
        // lists of states
        let open_chime: [Int]; let close_chime: [Int]; let close_gap: [Int]
        let fast_vetoed: [Int]; let chime_fast_vetoed: [Int]; let stop_penalized: [Int]
        // log-likelihood ratios of a chime, by the bins of its partials' prominences (dB)
        let open_edges: [[Double]]; let open_llr: [[Double]]
        let close_edges: [[Double]]; let close_llr: [[[Double]]]
        let accel_group: [Int]; let accel: Gauss; let da: Gauss; let hmag: Gauss
        let level_group: [Int]; let vib: Gauss; let sway_rest: Gauss; let sway_held: Gauss; let rumble: Gauss
        let constants: Constants
    }

    let n_stopped: Int
    let n_v: Int
    let n_r: Int  // regimes: moving states are n_stopped + regime * n_v + speed index
    let dv: Double
    let v: [Double]  // speed of every state
    let mode: [Int]  // mode of every state (0 moving, 1...5 the stop cycle)
    let prior: [Double]
    /// [from, to, probability], without the re-anchor: into a second where a door-open
    /// chime is heard, every state also goes straight to that chime's state with
    /// probability `p_reanchor` (and everything else is scaled by 1 - p_reanchor).
    let transitions: [[Double]]
    let p_reanchor: Double
    let open_chime_state: Int
    let close_chime_state: Int
    let open_state: Int  // doors open
    let chime: [String: Chime]
    let chime_edges: [Double]
    let tone: Comb
    let steady: [String: Steady]  // "tone", "accel"
    let wheel: Comb?
    let level: [String: Level?]
    let level_outlier: Double
    let level_floor: Double
    let power_gates: PowerGates
    let rumble_live: [String: Double]  // model/emissions.py's RUMBLE_LIVE_*
    let accel: Accel
    let along: [String: Double]  // model/along.py's constants
    let reproject_min_t: Int  // no re-projection at a stop before this second (model/infer.py)
    let motion: [String: Double]  // features/motion.py's and frames.py's
    let phone: Phone
    let dsp: DSP
    let track: Track
    let stations: [String: Double]  // the station layer's constants, and the rule for its stops
    let patterns: [String: Double]  // model/patterns.py's: turning a schedule into stop patterns
    let pf: PF  // model/pf.py's 1 Hz Rao-Blackwellized particle filter constants
    let stop_events: StopEvents

    var n: Int { n_stopped + n_r * n_v }

    static func load() throws -> Model {
        guard let url = Bundle.main.url(forResource: "model", withExtension: "json") else {
            throw CocoaError(.fileNoSuchFile, userInfo: [NSLocalizedDescriptionKey: "model.json is not in the app bundle"])
        }
        return try JSONDecoder().decode(Model.self, from: Data(contentsOf: url))
    }
}

/// What the app shows: the model's belief about one second, using only the past.
struct Belief: Sendable {
    struct Station: Sendable, Identifiable {
        let name: String
        let southbound: Bool
        let p: Double
        var id: String { name + (southbound ? "S" : "N") }
    }

    /// Where the train is, in the terms a rider thinks in: the station it last stopped at,
    /// the next one along, and how far between them it has got.
    struct Place: Sendable {
        let last: String
        let next: String?  // nil at the end of the line
        let southbound: Bool
        let confidence: Double  // probability of (last station, direction)
        let progress: Double  // 0 at `last` ... 1 at `next`
        let metresFromLast: Double
        let metresToNext: Double?
        let alternative: String?  // the runner-up, as "last → next", when it is a real contender
    }

    /// One stop the station layer was given: the first door chime heard, then each stand
    /// after a run. Times are seconds into the recording.
    struct Stop: Sendable, Identifiable {
        let at: Int  // when it was counted (the train had stood for a while by then)
        let stood: Int  // when the train started standing
        var opened: Int?  // the leading edge of the door-open chime, if one was heard
        var closed: Int?  // ... and of the door-close chime
        var station: String?  // in the most likely explanation of the stops so far; nil: not at a station
        var left: Int? = nil  // when the train was first moving again after it; nil while still there
        var instance: StopInstance? = nil  // the same stop at 10 Hz, if it was found there too
        var id: Int { at }
    }

    /// The stop at a station the train is standing at, or has just left.
    struct Standing: Sendable {
        let instance: StopInstance
        let station: String?  // the likeliest; nil before there is any idea
        let confidence: Double  // its probability
        let number: Int  // which stop of the ride it is, 1 first
    }

    var stopLog: [Stop] = []  // oldest first
    var standing: Standing?  // from the wheels stopping at a station to 10 s after they start
    var track: Track?  // where on the line it has been
    var place: Place?  // nil until the first stop, and while no station is likely enough
    var second = 0  // recording time this belief is about: the latest second that is complete
    var speedMean = 0.0  // m/s
    var speedSd = 0.0
    var regimeP: [Double] = []  // braking, coasting, accelerating: P(regime | moving)
    var speedHist: [Float] = []  // P(speed in [k, k+1) m/s), moving states only
    var pStanding = 0.0
    var modeP: [Double] = []  // moving, stopped before doors, door-open chime, doors open, door-close chime, stopped after doors
    var phoneState = 0  // resting, held, handled (phoneNames)
    var distanceSinceStop = 0.0  // m, since the latest stop (any, real or not)
    var stops = 0  // 0 until a door chime has been heard: before that nothing is shown
    var legs: [Double] = []  // m, distance into each stop after the first, as measured when it was counted
    var pReal: Double?  // how likely the latest stop was at a station, given the stops so far
    var stations: [Station] = []  // where the train last stopped at a station, most probable first; empty before the first stop
    /// One of the station layer's stop patterns (StopPattern) and P(it | the stops so far).
    struct Pattern: Sendable {
        let name: String  // model/patterns.py's
        let route: String
        let southbound: Bool
        let isUnknown: Bool
        let p: Double
    }
    var patterns: [Pattern] = []  // the station layer's order; before the first stop, the priors
    /// Which scheduled trip the train is (RideTimetable.trip), once the position is confident.
    enum Trip: Sendable, Equatable, Codable {
        case missing  // the timetable has no trips for when the ride started
        case notYetKnown  // the position isn't confident yet
        case unknownPattern  // confident, but only the all-stations fallback is a likely stop pattern
        case noneFits  // confident, but no trip of a likely stop pattern fits the door times
        case trip(String)  // its name, e.g. "101"
    }
    var trip: Trip = .notYetKnown
    /// The trip's stations and when it is scheduled to leave each (Unix s), in travel
    /// order, once there is a trip; else empty.
    var schedule: [(station: String, time: Double)] = []
    var accelInUse = false  // the direction the train accelerates in is known right now
    var accelReading: Double?  // m/s^2 along the track as the accelerometer has it (direction and zero applied), when in use
    var accelDial: AccelDial?  // what the acceleration's tracker believes, once it runs
    /// How strongly the motor tone / the wheel-rotation lines back the believed speed: log
    /// likelihood there relative to the average over speeds, averaged over the last few
    /// seconds. nil = that measurement isn't being read (wheel lines: phone being handled).
    var toneEvidence: Double?
    var wheelEvidence: Double?
    /// P(speed = k dv), standing at k = 0 (with nothing moving that slowly).
    var speedP: [Double] = []
    var speedStep = 0.25  // m/s between entries of speedP
    var speedMoving = 0.0  // m/s, mean speed given moving
    /// Belief over where along the train the phone is, from its north end to its south end
    /// (+-trainPositionMaxM m about its middle), binned into equal-width cells summing to 1 once
    /// the particle filter is active.
    var trainPositionP: [Double] = []
    var trainPositionMean: Double?  // m towards the front, posterior mean car offset (nil before active)
    var trainPositionSd: Double?  // m, posterior sd
    var trainPositionMaxM = 85.0
    var trackPositionM: Double?  // m along track (PF s_mean, nil before active)

    /// A level measurement of the latest second (dB) and the level the belief expects.
    struct Level: Sendable {
        let name: String
        let x: Double
        let expected: Double?  // nil: no expectation (the rumble before its offset has locked on)
        let sd: Double
        let used: Bool  // whether the filter weighed it this second
        let range: ClosedRange<Double>  // what a bar of it spans
    }
    var levels: [Level] = []  // the vibration (2..10 Hz), the rumble

    /// A line spectrum the filter weighed (dB over the floor, steady lines out) and where
    /// the comb expects its lines at the speed believed for the second it describes.
    struct Spectrum: Sendable {
        let second: Int
        let db: [Float]
        let raw: [Float]  // the power spectrum it was made from (dB), before the floor and the steady lines were taken out
        let hzPerBin: Double
        let lines: [Double]  // Hz
        let speed: Double  // m/s, given moving, that the lines are for
        let moving: Double  // P(moving) in that second
        let used: Bool  // false: not weighed (the wheel lines while the phone is handled)
    }
    var tone: Spectrum?
    var wheel: Spectrum?
}

let modeNames = ["moving", "stopped, before doors", "door-open chime", "doors open", "door-close chime", "stopped, after doors"]
let phoneNames = ["resting", "held", "handled"]

extension Belief.Trip {
    /// meta.json's `inferred.trip`: `status`, and `name` with "found".
    var status: String {
        switch self {
        case .trip: "found"
        case .missing: "missing"
        case .notYetKnown: "not_yet_known"
        case .unknownPattern: "unknown_pattern"
        case .noneFits: "none_fits"
        }
    }

    var name: String? {
        if case .trip(let name) = self { return name }
        return nil
    }

    init?(status: String?, name: String?) {
        switch status {
        case "found": guard let name else { return nil }; self = .trip(name)
        case "missing": self = .missing
        case "not_yet_known": self = .notYetKnown
        case "unknown_pattern": self = .unknownPattern
        case "none_fits": self = .noneFits
        default: return nil
        }
    }
}
