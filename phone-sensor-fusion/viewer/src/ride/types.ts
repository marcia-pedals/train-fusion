// What model/ride_view.py writes per ride and run (eval/runs/<run>/rides/<id>/meta.json).

export interface Raster { file: string; fps: number; bins: number; frames: number; fmax: number }

export interface DoorEvent {
  t: number;
  kind: "open" | "open_end" | "close" | "close_end";
  station: string | null;
}

export interface LabelStop {
  station: string;
  t_arrive: number | null;
  t_open: number | null;
  t_open_end?: number | null;
  t_close: number | null;
  t_close_end?: number | null;
  t_depart: number | null;
  t_arrive_manual?: number | null;
  t_depart_manual?: number | null;
}

export interface LabelHold {
  t_start: number;
  t_end: number;
  leg: string;
}

export type DetectedStopEventKind =
  | "wheel_stop" | "open_start" | "open_end"
  | "close_start" | "close_end" | "wheel_start";

export interface DetectedStopEvent {
  k: DetectedStopEventKind;
  t: number;   // estimated event timestamp (s)
  td: number;  // causal detection timestamp (s; == t for smooth)
}

export interface StopInstanceView {
  id: number;
  kind: "station" | "hold";
  status: "paired" | "fp" | "outside";
  place: string;
  lo: number | null;
  hi: number | null;
  t_start_filt: number | null;
  t_start_detect: number | null;
  t_start_settled: number | null;
  t_end_filt: number | null;
  t_end_detect: number | null;
  t_end_settled: number | null;
  start_source: string;
  end_source: string;
  has_chime: boolean;
  dist_m: number | null;
  merges: number;
  start_err_filt: number | null;
  start_err_settled: number | null;
  end_err_filt: number | null;
  end_err_settled: number | null;
  events: DetectedStopEvent[];
}

/** A level the model expects to follow speed (model/emissions.py _level_ll): mean at each
 *  speed knot (knots[0] = 0 is standing), sd, and the weight its log-likelihood gets. */
export interface LevelCurve {
  knots: number[];
  mean: number[];
  sd: number;
  weight: number;
  stopped_mean?: number[];
  ar_phi?: number;
  ar_sd?: number;
  ar_weight?: number;
}

export interface RideMeta {
  id: string;
  T: number;
  audio: {file: string; t0: number};
  spec: Raster;
  accel: Raster;
  speed_post: {filt: string; smooth: string; bins: number; dv: number};
  comb: {tone: string; wheel: string; ll_max: number};  // same layout as speed_post
  levels: {
    rumble: {x: (number | null)[]; curve: LevelCurve | null; offset?: number | null; offset_live?: (number | null)[]};
    vib?: {x: (number | null)[]; curve: LevelCurve | null};
    sway?: {x: (number | null)[]; curve: LevelCurve | null; curve_held?: LevelCurve | null};
  };
  phone_states: string[];  // resting, held, handled
  mode_names: string[];
  regime_names?: string[];  // states.REGIMES; absent in older runs
  stops: LabelStop[];
  holds?: LabelHold[];  // verified non-station holds (holds.csv); absent in older runs
  events: DoorEvent[];
  // cross-validated detected stop events keyed by method ("1hz_filt", "1hz_smooth",
  // "10hz_filt", "10hz_lag1s", "10hz_lag2s", "10hz_lag3s", "10hz_smooth"); absent in older runs
  stop_events?: Record<string, DetectedStopEvent[]>;
  // cross-validated real-time stop-timeline widget instances (model/stop_timeline.py); absent in older runs
  stop_instances?: StopInstanceView[];
  series: {
    v_smooth: (number | null)[]; v_smooth_sd: (number | null)[];
    v_filt: (number | null)[]; v_filt_sd: (number | null)[];
    v_filt_lo: number[]; v_filt_hi: number[];  // the central 95 % of the belief
    v_smooth_lo: number[]; v_smooth_hi: number[];
    v_label: (number | null)[]; v_label_confident: number[];
    v_label_source?: string[];  // "dwell", "hold", "accel", "tone", ""; absent in older runs
    mode_filt: number[][]; mode_smooth: number[][]; mode_label: number[];
    mode_path?: number[];  // the most likely (Viterbi) path's mode; absent in older runs
    v_path?: number[];  // the most likely path's speed, m/s; absent in older runs
    // P(standing, then each regime), filtered and smoothed, and the most likely path's
    // (0 standing, r + 1 regime r); absent in older runs
    regime_filt?: number[][]; regime_smooth?: number[][]; regime_path?: number[];
    loc_p_true: number[]; loc_p_best: number[];
    loc_p_wrong?: number[];  // the most probable (station, direction) that isn't the truth; absent in older runs
    phone: number[];  // the most likely phone state (index into phone_states)
    // fraction of each second the door-open / door-close chime is heard (features/frames.py); absent in older runs
    open_chime?: number[]; close_chime?: number[];
  };
  chime_edges?: number[];  // where the model cuts the chime fractions into categories (fit.CHIME_EDGES)
  // the stops the live localiser is given (stations.stops, from the filtered modes); older
  // runs have loc_openings instead (door openings, as it was then given)
  loc_stops?: number[]; loc_openings?: number[];
  loc_stops_hindsight?: number[];  // ... and the hindsight one's (from the smoothed modes); absent in older runs
  // the distance (m) each is given between each two stops in a row (between k and k + 1
  // at k); absent in older runs
  loc_stops_m?: number[]; loc_stops_hindsight_m?: number[];
  // the stops the labels make under the same rule, with the distance (m) from the one
  // before (map distance between labelled stops, else the labelled speed summed; null: the
  // first, or unknown); absent in older runs
  true_stops?: {t: number; m: number | null}[];
  // the live localiser's best guess through the ride: stretches [t0, t1) of one guess and
  // one status (confident: confidently wrong); absent in older runs
  loc_guesses?: {t0: number; t1: number; station: string; dir: "south" | "north"; status: "right" | "wrong" | "confident"}[];
  // the live localiser's posterior over candidate stop patterns: piecewise constant from t[k]
  // to t[k + 1], starting from the prior at t = 0 and updating at each live stop; absent in older runs
  loc_patterns?: {
    names: string[];
    unknown: boolean[];
    ends?: [string, string][];
    extra?: string[][];
    t: number[];
    p: number[][];
  };
}

/** The ride with its binary files loaded, but for the spectrograms (RideView loads those after). */
export interface Ride {
  meta: RideMeta;
  speedFilt: Uint8Array;
  speedSmooth: Uint8Array;
  combTone: Uint8Array;
  combWheel: Uint8Array;
  run: string;  // the evaluation run whose inference this is
}

/** The visible stretch of recording time, in seconds. */
export interface View { t0: number; t1: number }
