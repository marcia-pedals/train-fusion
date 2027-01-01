@file:Suppress("PropertyName")  // the JSON's own names

package io.github.danielkarp.trainfusion.core.inference

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.io.InputStream

/**
 * The fitted model and the track, as exported by phone-sensor-fusion/app/export.py
 * (model.json: the build copies ../ios/TrainRecorder/model.json into the app). Everything
 * that could be precomputed already is: this file only describes the JSON.
 * A port of ios/TrainRecorder/Inference/Model.swift.
 */
@Serializable
class Model(
    val n_stopped: Int,
    val n_v: Int,
    val n_r: Int,  // regimes: moving states are n_stopped + regime * n_v + speed index
    val dv: Double,
    val v: DoubleArray,  // speed of every state
    val mode: IntArray,  // mode of every state (0 moving, 1...5 the stop cycle)
    val prior: DoubleArray,
    /**
     * [from, to, probability], without the re-anchor: into a second where a door-open
     * chime is heard, every state also goes straight to that chime's state with
     * probability `p_reanchor` (and everything else is scaled by 1 - p_reanchor).
     */
    val transitions: List<DoubleArray>,
    val p_reanchor: Double,
    val open_chime_state: Int,
    val close_chime_state: Int,
    val open_state: Int,  // doors open
    val chime: Map<String, Chime>,
    val chime_edges: DoubleArray,
    val tone: Comb,
    val steady: Map<String, Steady>,  // "tone", "accel"
    val wheel: Comb?,
    val level: Map<String, Level?>,
    val level_outlier: Double,
    val level_floor: Double,
    val power_gates: PowerGates,
    val rumble_live: Map<String, Double>,  // model/emissions.py's RUMBLE_LIVE_*
    val accel: Accel,
    val along: Map<String, Double>,  // model/along.py's constants
    val reproject_min_t: Int,  // no re-projection at a stop before this second (model/infer.py)
    val motion: Map<String, Double>,  // features/motion.py's and frames.py's
    val phone: Phone,
    val dsp: DSP,
    val track: Track,
    val stations: Map<String, Double>,  // the station layer's constants, and the rule for its stops
    val patterns: Map<String, Double>,  // model/patterns.py's: turning a schedule into stop patterns
    val pf: PF,  // model/pf.py's 1 Hz Rao-Blackwellized particle filter constants
    val stop_events: StopEvents,
) {
    /**
     * The 10 Hz stop-event HMM (model/stop_events.py) and the constants of the stop instances
     * made from it (model/stop_timeline.py).
     */
    @Serializable
    class StopEvents(
        val transitions: List<DoubleArray>,  // [from, to, probability]
        val prior: DoubleArray,
        val mode: IntArray,  // mode of every state, as in `Model.mode`
        // lists of states
        val open_chime: IntArray, val close_chime: IntArray, val close_gap: IntArray,
        val fast_vetoed: IntArray, val chime_fast_vetoed: IntArray, val stop_penalized: IntArray,
        // log-likelihood ratios of a chime, by the bins of its partials' prominences (dB)
        val open_edges: List<DoubleArray>, val open_llr: List<DoubleArray>,
        val close_edges: List<DoubleArray>, val close_llr: List<List<DoubleArray>>,
        val accel_group: IntArray, val accel: Gauss, val da: Gauss, val hmag: Gauss,
        val level_group: IntArray, val vib: Gauss, val sway_rest: Gauss, val sway_held: Gauss, val rumble: Gauss,
        val constants: Constants,
    ) {
        @Serializable class Gauss(val mu: DoubleArray, val sd: DoubleArray)  // per group of states

        @Serializable
        class Constants(
            val W_OPEN_CHIME: Double, val W_CLOSE_CHIME: Double, val W_ACCEL: Double, val W_DA: Double, val W_HMAG: Double,
            val W_VIB: Double, val W_SWAY: Double, val W_RUMBLE: Double,
            val W_FAST_VETO: Double, val W_CHIME_FAST: Double, val W_STOP_CTX: Double,
            val V_FAST: Double, val V_CHIME_FAST: Double, val ACCEL_TURN_GATE: Double,
            val ACCEL_OUTLIER_EPS: Double, val ACCEL_OUTLIER_SD: Double,
            val LEVEL_OUTLIER_EPS: Double, val LEVEL_OUTLIER_FLOOR: Double,
            val SETTLE_LAG_TICKS: Double, val LOOKBACK: Double, val HOLD_CONFIRM_S: Double,
            val STATION_TOL_M: Double, val STATION_P_MIN: Double, val STATION_CHIME_MAX_M: Double,
            val FORCE_CLOSE_V: Double, val FORCE_CLOSE_S: Double, val FORCE_CLOSE_SLOW_V: Double, val FORCE_CLOSE_MIN_AGE_S: Double,
            val MERGE_DIST_M: Double, val MERGE_MAX_V: Double,
        )
    }

    @Serializable class Chime(val log_in: DoubleArray, val log_out: DoubleArray)

    @Serializable
    class Partial(
        val ratio: Double,
        val bin: IntArray,  // per speed state: spectrum bin to read, -1 = off the end
        val band: IntArray,  // per speed state: row of `table`
        val table: List<DoubleArray>,  // [speed band][prominence bin] log-likelihood ratio
        val extra: Int,  // extra max-pooling (bins each side) before the lookup
    )

    @Serializable class Comb(val partials: List<Partial>, val z_edges: DoubleArray)

    @Serializable
    class Level(
        val mu: DoubleArray,  // per state
        val sd: Double, val weight: Double,
        // an AR(1) residual (the rumble): coefficient, innovation sd, weight
        val ar_phi: Double? = null, val ar_sd: Double? = null, val ar_weight: Double? = null,
    )

    @Serializable class Accel(val outlier: Double, val sd_outlier: Double)

    @Serializable
    class PowerGates(
        val wheel_vib_db: DoubleArray,
        val wheel_sway_db: DoubleArray,
        val tone_rumble_db: DoubleArray,
    )

    @Serializable
    class PF(
        val N_TOTAL: Double, val K_INIT: Double, val K_MAX_CLUSTER: Double,
        val CLUSTER_PRUNE_NATS: Double, val ONLINE_CHILD_PRUNE_NATS: Double,
        val ESS_RATIO: Double, val PF_P_SKIP_KNOWN: Double,
        val DELTA_MAX_M: Double, val DELTA_RESAMPLE_JITTER_M: Double, val DELTA_HANDLED_WALK_SD_M: Double,
        val POS_STEP_NOISE_M: Double, val SCALE_SD: Double, val SCALE_TAU_S: Double, val VSD_POS_FACTOR: Double,
        val MIN_LEG_M: Double, val PASS_MARGIN_M: Double, val SPOT_SNAP_SD_M: Double,
        val STOP_CORE_WEIGHT: Double, val STOP_CORE_MIN_SD_M: Double, val STOP_CORE_REL_SD: Double,
        val STOP_TAIL_MIN_B_M: Double, val STOP_TAIL_REL_B: Double,
        val P_CHIME_OFF_STATION: Double, val P_UNEXPLAINED_STOP: Double, val P_UNSERVED_STOP: Double,
        val SILENT_STOP_MIN_S: Double, val SILENT_STOP_TOL_M: Double, val P_SILENT_STOP: Double,
        val TERMINUS_OVERSHOOT_M: Double, val REWIND_DELAY_S: Double,
        val YAW_SPREAD_SCALE: Double, val YAW_SD: Double, val YAW_CROSS_SD: Double,
        val YAW_OUTLIER: Double, val YAW_OUTLIER_SD: Double,
        val YAW_WEIGHT: Double, val YAW_CROSS_WEIGHT: Double,
        val YAW_FEEDBACK_MIN_CURV: Double, val MIN_YAW_CROSS_V: Double,
        val MIN_MAG_ACCURACY: Double, val HEADING_SD: Double, val HEADING_P_BAD: Double,
        val HEADING_VS_ANY: Double, val HEADING_EMA_MAX_N: Double,
        val sigma_levels_m: DoubleArray,
    )

    /**
     * The phone's state from each second's log10 gyro RMS: resting below `resting_max`,
     * held below `held_max`, else handled (features/phone_state.py).
     */
    @Serializable
    class Phone(val resting_max: Double, val held_max: Double)

    @Serializable class Bins(val `in`: IntArray, val side: IntArray)

    @Serializable
    class ChimeDSP(
        val nwin: Int, val hop: Int, val db: Float, val min_partials: Int,
        val window: FloatArray, val open: List<Bins>, val close: List<Bins>,
        val open_veto: List<Bins>,  // a door-open frame doesn't count if all of these are present too
        val close_fundamental: Bins,  // a door-close frame counts only if this is `fundamental_db` up
        val fundamental_db: Float,
    )

    /**
     * What is taken out of a line spectrum before the tables see it: per bin, a
     * percentile of the excess power over the `window` seconds ending `gap` before.
     */
    @Serializable class Steady(val window: Int, val gap: Int, val percentile: Double)

    @Serializable
    class LineDSP(
        val nwin: Int, val nfft: Int, val hop: Int? = null, val bins: Int, val median: Int, val pool: Int,
        val window: FloatArray,
    )

    @Serializable
    class DSP(
        val fs: Int,
        val decimate_taps: FloatArray,
        val chime: ChimeDSP,
        val tone: LineDSP,
        val accel: LineDSP,
        val rumble_sos: List<DoubleArray>,
        val vib_sos: List<DoubleArray>,
        val gyro_sos: List<DoubleArray>,  // the low-pass before the gyro's level
        val sway_sos: List<DoubleArray>,  // the carbody's sway, in the gyro frame
    )

    /**
     * One track of one section of the line. Positions on it are metres into the section along
     * this track, increasing southwards; not comparable with another track's.
     */
    @Serializable
    class Profile(
        val section: String, val track: String,
        val station_s: DoubleArray,  // where a train stands at each station
        val step: Double, val curvature: DoubleArray, val heading_south: DoubleArray,
    )

    @Serializable
    class Track(
        val stations: List<String>,  // north to south
        val profiles: List<Profile>,
        val south: Int, val north: Int,  // in profiles: the track a train of each direction runs on
        val declination: Double,
    ) {
        /** Where a train of a direction stands at each of `stations`, on its usual track. */
        fun stationM(southbound: Boolean): List<Double> = profiles[if (southbound) south else north].station_s.toList()
    }

    val n: Int get() = n_stopped + n_r * n_v

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        fun load(stream: InputStream): Model = stream.use { json.decodeFromString(serializer(), it.reader().readText()) }
        fun load(file: File): Model = load(file.inputStream())
    }
}

/** What the app shows: the model's belief about one second, using only the past. */
data class Belief(
    var stopLog: List<Stop> = emptyList(),  // oldest first
    var standing: Standing? = null,  // from the wheels stopping at a station to 10 s after they start
    var track: Track? = null,  // where on the line it has been
    var place: Place? = null,  // null until the first stop, and while no station is likely enough
    var second: Int = 0,  // recording time this belief is about: the latest second that is complete
    var speedMean: Double = 0.0,  // m/s
    var speedSd: Double = 0.0,
    var regimeP: DoubleArray = DoubleArray(0),  // braking, coasting, accelerating: P(regime | moving)
    var speedHist: FloatArray = FloatArray(0),  // P(speed in [k, k+1) m/s), moving states only
    var pStanding: Double = 0.0,
    var modeP: DoubleArray = DoubleArray(0),  // moving, stopped before doors, door-open chime, doors open, door-close chime, stopped after doors
    var phoneState: Int = 0,  // resting, held, handled (phoneNames)
    var distanceSinceStop: Double = 0.0,  // m, since the latest stop (any, real or not)
    var stops: Int = 0,  // 0 until a door chime has been heard: before that nothing is shown
    var legs: List<Double> = emptyList(),  // m, distance into each stop after the first, as measured when it was counted
    var pReal: Double? = null,  // how likely the latest stop was at a station, given the stops so far
    var stations: List<Station> = emptyList(),  // where the train last stopped at a station, most probable first; empty before the first stop
    var patterns: List<Pattern> = emptyList(),  // the station layer's order; before the first stop, the priors
    var trip: Trip = Trip.NotYetKnown,
    /**
     * The trip's stations and when it is scheduled to leave each (Unix s), in travel order,
     * once there is a trip; else empty.
     */
    var schedule: List<Scheduled> = emptyList(),
    var accelInUse: Boolean = false,  // the direction the train accelerates in is known right now
    var accelReading: Double? = null,  // m/s^2 along the track as the accelerometer has it (direction and zero applied), when in use
    var accelDial: AccelDial? = null,  // what the acceleration's tracker believes, once it runs
    /**
     * How strongly the motor tone / the wheel-rotation lines back the believed speed: log
     * likelihood there relative to the average over speeds, averaged over the last few
     * seconds. null = that measurement isn't being read (wheel lines: phone being handled).
     */
    var toneEvidence: Double? = null,
    var wheelEvidence: Double? = null,
    var speedP: DoubleArray = DoubleArray(0),  // P(speed = k dv), standing at k = 0 (with nothing moving that slowly)
    var speedStep: Double = 0.25,  // m/s between entries of speedP
    var speedMoving: Double = 0.0,  // m/s, mean speed given moving
    /** Belief over where along the train the phone is, from its north end to its south end (+-trainPositionMaxM m about its middle). */
    var trainPositionP: DoubleArray = DoubleArray(0),
    var trainPositionMean: Double? = null, // m towards the front
    var trainPositionSd: Double? = null,
    var trainPositionMaxM: Double = 85.0,
    var trackPositionM: Double? = null,  // m along track (PF s_mean, null before active)
    var levels: List<Level> = emptyList(),  // Vib, Sway, Rumble
    var tone: Spectrum? = null,
    var wheel: Spectrum? = null,
) {
    /** A level measurement of the latest second (dB) and the level the belief expects. */
    data class Level(
        val name: String,
        val x: Double,
        val expected: Double?,  // null: no expectation (the rumble before its offset has locked on)
        val sd: Double,
        val used: Boolean,  // whether the filter weighed it this second
        val range: ClosedFloatingPointRange<Double>,  // what a bar of it spans
    )

    /**
     * A line spectrum the filter weighed (dB over the floor, steady lines out) and where the
     * comb expects its lines at the speed believed for the second it describes.
     */
    class Spectrum(
        val second: Int,
        val db: FloatArray,
        val raw: FloatArray,  // the power spectrum it was made from (dB), before the floor and the steady lines were taken out
        val hzPerBin: Double,
        val lines: List<Double>,  // Hz
        val speed: Double,  // m/s, given moving, that the lines are for
        val moving: Double,  // P(moving) in that second
        val used: Boolean,  // false: not weighed (the wheel lines while the phone is handled)
    )

    data class Station(val name: String, val southbound: Boolean, val p: Double) {
        val id: String get() = name + if (southbound) "S" else "N"
    }

    /**
     * Where the train is, in the terms a rider thinks in: the station it last stopped at, the
     * next one along, and how far between them it has got.
     */
    data class Place(
        val last: String,
        val next: String?,  // null at the end of the line
        val southbound: Boolean,
        val confidence: Double,  // probability of (last station, direction)
        val progress: Double,  // 0 at `last` ... 1 at `next`
        val metresFromLast: Double,
        val metresToNext: Double?,
        val alternative: String?,  // the runner-up, as "last → next", when it is a real contender
    )

    /**
     * One stop the station layer was given: the first door chime heard, then each stand
     * after a run. Times are seconds into the recording.
     */
    data class Stop(
        val at: Int,  // when it was counted (the train had stood for a while by then)
        val stood: Int,  // when the train started standing
        var opened: Int? = null,  // the leading edge of the door-open chime, if one was heard
        var closed: Int? = null,  // ... and of the door-close chime
        var station: String? = null,  // in the most likely explanation of the stops so far; null: not at a station
        var left: Int? = null,  // when the train was first moving again after it; null while still there
        var instance: StopInstance? = null,  // the same stop at 10 Hz, if it was found there too
    ) {
        val id: Int get() = at
    }

    /** The stop at a station the train is standing at, or has just left. */
    data class Standing(
        val instance: StopInstance,
        val station: String?,  // the likeliest; null before there is any idea
        val confidence: Double,  // its probability
        val number: Int,  // which stop of the ride it is, 1 first
    )

    /** One of the station layer's stop patterns ([StopPattern]) and P(it | the stops so far). */
    data class Pattern(
        val name: String,  // model/patterns.py's
        val route: String,
        val southbound: Boolean,
        val isUnknown: Boolean,
        val p: Double,
    )

    /** Which scheduled trip the train is ([RideTimetable.trip]), once the position is confident. */
    sealed interface Trip {
        data object Missing : Trip  // the timetable has no trips for when the ride started
        data object NotYetKnown : Trip  // the position isn't confident yet
        data object UnknownPattern : Trip  // confident, but only the all-stations fallback is a likely stop pattern
        data object NoneFits : Trip  // confident, but no trip of a likely stop pattern fits the door times
        data class Named(override val name: String) : Trip  // its name, e.g. "101"

        /** meta.json's `inferred.trip`: `status`, and `name` with "found". */
        val status: String
            get() = when (this) {
                is Named -> "found"
                Missing -> "missing"
                NotYetKnown -> "not_yet_known"
                UnknownPattern -> "unknown_pattern"
                NoneFits -> "none_fits"
            }

        val name: String? get() = null  // (Named's own)

        companion object {
            fun from(status: String?, name: String?): Trip? = when (status) {
                "found" -> name?.let { Named(it) }
                "missing" -> Missing
                "not_yet_known" -> NotYetKnown
                "unknown_pattern" -> UnknownPattern
                "none_fits" -> NoneFits
                else -> null
            }
        }
    }

    /** A station of the trip and when it is scheduled to leave it (Unix s). */
    data class Scheduled(val station: String, val time: Double)
}

val modeNames = listOf("moving", "stopped, before doors", "door-open chime", "doors open", "door-close chime", "stopped, after doors")
val phoneNames = listOf("resting", "held", "handled")
