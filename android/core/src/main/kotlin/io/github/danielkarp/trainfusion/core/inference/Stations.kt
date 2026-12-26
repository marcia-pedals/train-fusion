package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Which station: model/stations.py's second layer, an HMM over the stops the first layer
 * finds, as a mixture of directed stop patterns (model/patterns.py; [StopPattern]): each
 * pattern an HMM over the stations it serves, plus an all-stations fallback either way. Every
 * possible leg a -> b is weighed by its length and (where there is one) the yaw rate measured
 * along it against the map; any stop may be false (not at a station: a hold at a signal), and
 * the leg then runs on to the next. After that HMM, the latest stop's belief is updated once by
 * the compass: the heading the train arrived on, against the track's at each station. [run] is the whole layer over the stops so far, as the
 * pipeline runs it causally at each stop. A port of ios/TrainRecorder/Inference/Stations.swift.
 *
 * `patterns`: null, only the all-stations fallback.
 */
class StationLayer(model: Model, given: List<StopPattern>? = null) {
    private val tr = model.track
    private val c = model.stations
    private val nS = tr.stations.size
    private val lineM: Double
    private val trueD: DoubleArray  // [a * n + b] metres from a to b (1 on the diagonal)
    private val logTrueD: DoubleArray
    private val rem: DoubleArray  // [a * 2 + d] metres of track ahead of station a, travelling in direction d
    private val logTransBase: DoubleArray  // [a * n + b] the all-stations skip prior, either way: what a span's total is taken under
    private val yawShifts: DoubleArray  // m: how far along the track the phone may be from where the leg has it
    private val yawShiftLogP: DoubleArray
    private val standing: Array<DoubleArray>  // [direction][station] compass degrees a train of that direction stands on
    val patterns: List<StopPattern>
    private val logPriors: DoubleArray
    private val logT: List<DoubleArray>
    private val logUnexp: List<DoubleArray>  // per pattern, [u * k + v]
    private val local: List<Map<Int, Int>>  // per pattern: station -> its place in the pattern

    // from the latest run
    private var now = DoubleArray(0)  // [station * 2 + direction] P(the last real stop was there | stops so far)
    private var sinceReal = DoubleArray(0)  // per (station, direction): m from its stop to the latest stop
    private var path = IntArray(0)  // station of each stop in the most likely explanation, -1 false
    var pathDirection: Int? = null  // 0 south, 1 north; null: no stop at a station
        private set
    var pReal: Double? = null  // P(the latest stop is at a station | the stops so far)
        private set
    var lastLeg: Double? = null  // m, from the stop before to the latest
        private set
    var patternP: DoubleArray  // P(pattern | the stops so far); the priors before the first
        private set

    private fun k(name: String) = c.getValue(name)

    init {
        val sinH = tr.profiles.map { p -> DoubleArray(p.heading_south.size) { sin(p.heading_south[it] * PI / 180) } }
        val cosH = tr.profiles.map { p -> DoubleArray(p.heading_south.size) { cos(p.heading_south[it] * PI / 180) } }
        val south = tr.profiles[tr.south].station_s
        val north = tr.profiles[tr.north].station_s
        lineM = south.last() - south.first()
        val n = nS
        val d = DoubleArray(n * n) { 1.0 }
        for (a in 0 until n) for (b in 0 until n) if (a != b) d[a * n + b] = if (b > a) south[b] - south[a] else north[a] - north[b]
        trueD = d
        logTrueD = DoubleArray(n * n) { ln(d[it]) }
        rem = DoubleArray(2 * n) { i ->
            val a = i / 2
            if (i % 2 == 0) (if (a < n - 1) south[n - 1] - south[a] else 0.0) else (if (a > 0) north[a] - north[0] else 0.0)
        }
        val most = k("YAW_SHIFT_MAX_M")
        val shiftStep = k("YAW_SHIFT_STEP_M")
        val shiftSd = k("YAW_SHIFT_SD_M")
        val shifts = DoubleArray(roundHalfAway(2 * most / shiftStep).toInt() + 1) { -most + it * shiftStep }
        val weights = DoubleArray(shifts.size) { -0.5 * (shifts[it] / shiftSd) * (shifts[it] / shiftSd) }
        val totalWeight = logSumExp(weights)
        yawShifts = shifts
        yawShiftLogP = DoubleArray(shifts.size) { weights[it] - totalWeight }
        val base = logSkip(n, k("P_SKIP"))
        logTransBase = DoubleArray(n * n) { kk ->
            val a = kk / n
            val b = kk % n
            if (b > a) base[kk] else base[(n - 1 - a) * n + (n - 1 - b)]
        }
        standing = Array(2) { dir ->
            val direction = if (dir == 0) 1.0 else -1.0
            val k = if (direction > 0) tr.south else tr.north
            val step = tr.profiles[k].step
            DoubleArray(n) { a ->
                val s = tr.profiles[k].station_s[a]
                val e = interp(sinH[k], s, step)
                val nth = interp(cosH[k], s, step)
                mod360(atan2(e, nth) * 180 / PI + if (direction > 0) 0.0 else 180.0)
            }
        }
        val pats = given ?: StopPattern.unknownOnly(n, k("P_SKIP"))
        patterns = pats
        val total = pats.sumOf { it.prior }
        logPriors = DoubleArray(pats.size) { ln(pats[it].prior / total) }
        logT = pats.map { logSkip(it.stops.size, it.pSkip) }
        logUnexp = pats.map { logUnexplained(it.stops.size) }
        local = pats.map { p -> p.stops.withIndex().associate { (i, s) -> s to i } }
        patternP = DoubleArray(pats.size) { pats[it].prior / total }
    }

    companion object {
        /** [u * k + v] log 1 / (the stops after u), for v after u, of k stops in a row: where an unexplained stop goes next, any later stop as likely as another. */
        private fun logUnexplained(k: Int): DoubleArray {
            val out = DoubleArray(k * k) { Double.NEGATIVE_INFINITY }
            for (u in 0 until k) {
                val w = -ln((k - 1 - u).toDouble())
                for (v in (u + 1) until k) out[u * k + v] = w
            }
            return out
        }

        /**
         * [u * k + v] log P(the next stop is v | this one is u), u < v, of k stops in a row: each
         * skipped one a factor p, each row normalised (model/stations.py, _log_skip_matrix).
         */
        private fun logSkip(k: Int, p: Double): DoubleArray {
            val out = DoubleArray(k * k) { Double.NEGATIVE_INFINITY }
            if (k < 2) return out
            for (u in 0 until k) for (v in (u + 1) until k) {
                val skips = v - u - 1
                out[u * k + v] = if (p > 0) skips * ln(p) else if (skips == 0) 0.0 else Double.NEGATIVE_INFINITY
            }
            for (u in 0 until k - 1) {
                val row = logSumExp(out, u * k, (u + 1) * k)
                for (v in 0 until k) out[u * k + v] -= row
            }
            return out
        }

        private fun interp(a: DoubleArray, x: Double, step: Double): Double {
            val u = min(max(x / step, 0.0), (a.size - 1).toDouble())
            val i = min(u.toInt(), a.size - 2)
            return a[i] + (a[i + 1] - a[i]) * (u - i)
        }

        private fun mod360(x: Double): Double {
            val m = x % 360.0
            return if (m < 0) m + 360 else m
        }

        private fun normLog(x: DoubleArray): DoubleArray {
            val s = logSumExp(x)
            if (!s.isFinite()) return DoubleArray(x.size)
            val p = DoubleArray(x.size) { exp(x[it] - s) }
            val tot = p.sum()
            return if (tot > 0) DoubleArray(x.size) { p[it] / tot } else DoubleArray(x.size)
        }

        /** lgamma(m + 1) = ln m!, for the whole numbers it is used for here. */
        private fun lnFactorial(m: Int): Double {
            var s = 0.0
            for (i in 2..m) s += ln(i.toDouble())
            return s
        }
    }

    // MARK: the map

    /** The profile (index) of the track a train of this direction (> 0: southbound) runs on. */
    private fun usual(direction: Double) = if (direction > 0) tr.south else tr.north

    // MARK: the legs

    /** What the first layer measured, per second since the first stop. */
    class Measured(
        val dist: DoubleArray,  // m run by the start of each second (none while standing)
        val v: DoubleArray,  // m/s
        val yaw: Array<Double?>,  // rad/s, positive = turning left
        val yawSd: DoubleArray,
        val heading: DoubleArray?,  // compass degrees of travel, NaN where not known
    )

    /**
     * Yaw log-likelihood along the leg from second t0 to t1, were it from station a to b,
     * over how far along the track the phone may be from where the leg's distance has it (the
     * same all leg: which car it is in, where the train stops at the platform).
     */
    private fun legYaw(a: Int, b: Int, dMeas: Double, t0: Int, use: IntArray, m: Measured): Double {
        val direction = if (b > a) 1.0 else -1.0
        val on = tr.profiles[usual(direction)]
        val sa = on.station_s[a]
        val scale = trueD[a * nS + b] / dMeas
        val o = k("YAW_OUTLIER")
        return logSumExp(DoubleArray(yawShifts.size) { i ->
            var sum = 0.0
            for (t in use) {
                val pos = sa + direction * ((m.dist[t] - m.dist[t0]) * scale + yawShifts[i])
                val r = (m.yaw[t]!! - m.v[t] * direction * interp(on.curvature, pos, on.step)) / m.yawSd[t]
                sum += ln((1 - o) * exp(-0.5 * r * r) + o * 0.05)
            }
            yawShiftLogP[i] + k("YAW_WEIGHT") * sum
        })
    }

    private class SpanObs(val lw: DoubleArray, val total: Double)

    /**
     * The span from second t0 to t1, with `nFalse` false stops inside it, were it from station a
     * to b ([a * n + b]): how well its distance (a Gaussian core and Laplace outliers of the
     * relative error) and its yaw rate fit, whatever the pattern; and the total over the whole
     * line under the all-stations prior (stations.py, _span_obs). Yaw shares the weight
     * out among the station pairs, but for a small part of it that stays as the distance has it
     * (YAW_FREE_FALLBACK); the total is the distance's either way.
     */
    private fun spanObs(t0: Int, t1: Int, nFalse: Int, m: Measured): SpanObs {
        val n = nS
        val d = max(m.dist[t1] - m.dist[t0], 1.0)
        val pi = k("LEG_CORE")
        val sigma = k("LEG_SD")
        val lap = k("LEG_OUTLIER_B")
        val ldist = DoubleArray(n * n) { Double.NEGATIVE_INFINITY }
        val falseBase = if (nFalse > 0) lnFactorial(nFalse) else 0.0
        for (a in 0 until n) for (b in 0 until n) {
            if (a == b) continue
            val kk = a * n + b
            // where the false stops fell: anywhere along the leg (ordered uniforms)
            val falsePos = if (nFalse > 0) falseBase - nFalse * logTrueD[kk] else 0.0
            val e = d / trueD[kk] - 1
            val core = ln(pi) - 0.5 * (e / sigma) * (e / sigma) - ln(sigma * sqrt(2 * PI))
            val out = if (pi < 1) ln1p(-pi) - abs(e) / lap - ln(2 * lap) else Double.NEGATIVE_INFINITY
            ldist[kk] = logAddExp(core, out) - logTrueD[kk] + falsePos
        }
        val total = logSumExp(DoubleArray(n * n) { ldist[it] + logTransBase[it] })
        if (!total.isFinite()) return SpanObs(ldist, -ln(lineM))  // nothing explains it: its distance anywhere on the line
        val use = (t0 until t1).filter { m.yaw[it] != null && m.v[it] > k("MIN_YAW_SPEED") }.toIntArray()
        if (use.size < 5) return SpanObs(ldist, total)
        // the pairs near the best by distance get their yaw; the rest the worst of those
        val best = ldist.max()
        val ls = DoubleArray(n * n) { Double.NaN }
        var least = Double.POSITIVE_INFINITY
        for (a in 0 until n) for (b in 0 until n) {
            if (a == b || ldist[a * n + b] < best - k("LEG_PRUNE")) continue
            ls[a * n + b] = legYaw(a, b, d, t0, use, m)
            least = min(least, ls[a * n + b])
        }
        for (kk in 0 until n * n) if (ls[kk].isNaN()) ls[kk] = if (kk / n == kk % n) Double.NEGATIVE_INFINITY else least
        val shift = total - logSumExp(DoubleArray(n * n) { ldist[it] + logTransBase[it] + ls[it] })
        val free = k("YAW_FREE_FALLBACK")
        val withYaw = ln1p(-free) + shift
        val without = ln(free)
        return SpanObs(DoubleArray(n * n) { logAddExp(ldist[it] + ls[it] + withYaw, ldist[it] + without) }, total)
    }

    /**
     * [u * k + v] a span's weight within pattern `p`: its observation, the pattern's skip prior,
     * an unexplained floor (any hop ahead, P_UNEXPLAINED as likely as everything the whole line
     * explains), its false stops and its real end (stations.py, _pattern_span_logw).
     */
    private fun patternSpan(obs: SpanObs, p: Int, nFalse: Int): DoubleArray {
        val s = patterns[p].stops
        val k = s.size
        val n = nS
        val pFalse = k("P_FALSE")
        val floor = obs.total + ln(k("P_UNEXPLAINED") / (2 * n))
        val extra = (if (nFalse == 0) 0.0 else nFalse * ln(pFalse)) + ln1p(-pFalse)
        val out = DoubleArray(k * k) { Double.NEGATIVE_INFINITY }
        val lt = logT[p]
        val lu = logUnexp[p]
        for (u in 0 until k) for (v in (u + 1) until k) {
            val i = u * k + v
            out[i] = logAddExp(obs.lw[s[u] * n + s[v]] + lt[i], floor + lu[i]) + extra
        }
        return out
    }

    private fun lOpen(m: Int): Double = if (m == 0) 0.0 else m * ln(k("P_FALSE") * (nS - 1) / lineM)

    /**
     * log-likelihood of running `d` metres past a stop with `cap` metres of track left (floored
     * at TERMINUS_TOL_M): nothing within it, the leg's outlier tail beyond it (stations.py, _end_bound).
     */
    private fun endBound(d: Double, cap: Double): Double {
        val over = max(d / max(cap, k("TERMINUS_TOL_M")) - 1, 0.0)
        return if (over > 0) logAddExp(-over / k("LEG_OUTLIER_B"), ln(k("P_UNEXPLAINED"))) else 0.0
    }

    /** [station * 2 + direction] each pattern's [u] log values on the line, mixed by the priors (and `extra`, per pattern). */
    private fun mix(per: List<DoubleArray>, extra: DoubleArray? = null): DoubleArray {
        val out = DoubleArray(2 * nS) { Double.NEGATIVE_INFINITY }
        for ((p, arr) in per.withIndex()) {
            val w = logPriors[p] + (extra?.get(p) ?: 0.0)
            val d = patterns[p].direction
            for ((u, s) in patterns[p].stops.withIndex()) out[2 * s + d] = logAddExp(out[2 * s + d], w + arr[u])
        }
        return out
    }

    // MARK: the compass

    /** The circular mean (degrees) of the headings known in seconds [lo, hi), if there are five. */
    private fun circularMean(h: DoubleArray, lo: Int, hi: Int): Double? {
        var sx = 0.0
        var cx = 0.0
        var count = 0
        val from = max(lo, 0)
        for (t in from until max(min(hi, h.size), from)) {
            if (!h[t].isFinite()) continue
            sx += sin(h[t] * PI / 180); cx += cos(h[t] * PI / 180); count += 1
        }
        if (count < 5) return null
        return mod360(atan2(sx / count, cx / count) * 180 / PI)
    }

    /** [station * 2 + direction] how well a heading fits the track where a train of each direction stands at each station, in (0, 1]. */
    private fun stationLike(deg: Double?): DoubleArray? {
        if (deg == null) return null
        val o = k("HEADING_OUTLIER")
        val out = DoubleArray(2 * nS)
        for (a in 0 until nS) for (d in 0..1) {
            val z = (mod360(deg - standing[d][a] + 180) - 180) / k("HEADING_SD")
            out[2 * a + d] = (1 - o) * exp(-0.5 * z * z) + o * 0.05
        }
        return out
    }

    /** That likelihood against any heading at all, bounded: the compass may be saying nothing. */
    private fun bounded(like: Double): Double {
        val p = k("HEADING_P_BAD")
        return (1 - p) * like * exp(k("HEADING_VS_ANY")) + p
    }

    /**
     * [p][u] what the compass makes of stop j within each pattern p, as a likelihood ratio to
     * multiply its belief by: the heading the train arrived on (the half minute before the
     * stop, not before the stop before) against the track's at each station of the pattern
     * (stations.py, _filtered_at). null when there is no heading then.
     */
    private fun headingRatios(j: Int, ts: IntArray, m: Measured): List<DoubleArray>? {
        val h = m.heading ?: return null
        val tj = ts[j]
        val like = stationLike(circularMean(h, max(tj - 30, if (j > 0) ts[j - 1] else max(tj - 15, 0)), tj + 15)) ?: return null
        return patterns.map { p -> DoubleArray(p.stops.size) { bounded(like[2 * p.stops[it] + p.direction]) } }
    }

    // MARK: the layer

    /**
     * The layer over the stops (seconds into `m`'s arrays), given the first layer's odometry and
     * speeds since the first stop, smoothed up to the last of them, and what was measured each
     * second. Keeps what the latest stop says (stations.py, _localise: the filtered belief at the
     * last stop, and the most likely explanation of them all).
     */
    fun run(ts: IntArray, m: Measured) {
        val n = nS
        val J = ts.size
        val M = patterns.size
        if (J <= 0) return
        val lReal = ln1p(-k("P_FALSE"))
        val pFalse = k("P_FALSE")
        // spans k -> j between real stops, those between them false; their observation on the whole line
        val obs = LinkedHashMap<Int, SpanObs>()  // [k * J + j]
        for (j in 0 until J) for (kk in 0 until j) if (pFalse > 0 || kk == j - 1) obs[kk * J + j] = spanObs(ts[kk], ts[j], j - kk - 1, m)
        // a false stop with no real stop after it (before the first, after the last): anywhere on
        // an average leg, but no further than the track left from where the train is
        fun head(j: Int) = DoubleArray(2 * n) { i ->
            lOpen(j) + if (j > 0) endBound(m.dist[ts[j]] - m.dist[ts[0]], rem[2 * (i / 2) + 1 - i % 2]) else 0.0
        }
        fun tail(kk: Int, j: Int) = DoubleArray(2 * n) { i ->
            lOpen(j - kk) + if (j > kk) endBound(m.dist[ts[j]] - m.dist[ts[kk]], rem[i]) else 0.0
        }
        val heads = List(J) { head(it) }
        val tails = List(J) { tail(it, J - 1) }  // [k]: the stops after k false, up to the last

        // per pattern: span weights, forward pass
        val logw = ArrayList<Map<Int, DoubleArray>>()  // [p][k * J + j] [u * k + v]
        val la = ArrayList<List<DoubleArray>>()  // [p][j][u] log p(stops up to j, j real, at u)
        for (p in 0 until M) {
            val s = patterns[p].stops
            val k = s.size
            val d = patterns[p].direction
            val w = HashMap<Int, DoubleArray>()
            for ((key, o) in obs) w[key] = patternSpan(o, p, key % J - key / J - 1)
            val lap = ArrayList<DoubleArray>()
            val buf = DoubleArray(k)
            for (j in 0 until J) {
                val sum = DoubleArray(k) { u -> heads[j][2 * s[u] + d] + lReal - ln(k.toDouble()) }  // the first real stop
                for (kk in 0 until j) {
                    val wk = w[kk * J + j] ?: continue
                    for (v in 0 until k) {
                        for (u in 0 until v) buf[u] = lap[kk][u] + wk[u * k + v]
                        sum[v] = logAddExp(sum[v], logSumExp(buf, 0, v))
                    }
                }
                lap.add(sum)
            }
            logw.add(w)
            la.add(lap)
        }

        // filtered at the last stop
        val j = J - 1
        val tailTerms = ArrayList<List<DoubleArray>>()  // [p][k][u]: k the last real stop
        val lnowPer = ArrayList<DoubleArray>()
        val lfalse = DoubleArray(M)
        for (p in 0 until M) {
            val s = patterns[p].stops
            val d = patterns[p].direction
            val t = List(j + 1) { kk -> DoubleArray(s.size) { u -> la[p][kk][u] + tails[kk][2 * s[u] + d] } }
            tailTerms.add(t)
            lfalse[p] = logSumExp(DoubleArray(j + 1) { if (it == 0) lOpen(j + 1) else logSumExp(t[it - 1]) })
            lnowPer.add(DoubleArray(s.size) { u -> logSumExp(DoubleArray(t.size) { t[it][u] }) })
        }
        val lrealMix = logSumExp(DoubleArray(M) { logPriors[it] + logSumExp(la[it][j]) })
        val lfalseMix = logSumExp(DoubleArray(M) { logPriors[it] + lfalse[it] })
        pReal = if (lrealMix.isFinite()) 1 / (1 + exp(lfalseMix - lrealMix)) else 0.0
        val lnowGrid = mix(lnowPer)
        val lallReal = logSumExp(lnowGrid)
        val lall = logAddExp(lallReal, lOpen(j + 1))
        now = DoubleArray(lnowGrid.size) { exp(lnowGrid[it] - lall) }
        // how far back the last real stop was, per (station, direction): the likeliest
        sinceReal = DoubleArray(2 * n)
        val bestK = DoubleArray(2 * n) { Double.NEGATIVE_INFINITY }
        for (kk in 0..j) {
            val g = mix(List(M) { tailTerms[it][kk] })
            for (i in 0 until 2 * n) if (g[i] > bestK[i]) { bestK[i] = g[i]; sinceReal[i] = m.dist[ts[j]] - m.dist[ts[kk]] }
        }
        lastLeg = if (j > 0) m.dist[ts[j]] - m.dist[ts[j - 1]] else null

        // the compass, after the HMM (so it never says whether a stop was real): the latest
        // stop's belief by its own heading, and the ride by the latest stop that has one
        var lastL: List<DoubleArray>? = null
        var lastLj = -1
        if (m.heading != null) {
            for (jj in j downTo 0) {
                lastL = headingRatios(jj, ts, m) ?: continue
                lastLj = jj
                break
            }
        }
        var lnowTot = DoubleArray(M) { logSumExp(lnowPer[it]) }
        if (lastL != null && lastLj == j) {
            val logL = lastL.map { r -> DoubleArray(r.size) { ln(r[it]) } }
            val mass = now.sum()
            if (mass > 0) {
                val nowH = normLog(mix(List(M) { p -> DoubleArray(lnowPer[p].size) { lnowPer[p][it] + logL[p][it] } }))
                if (nowH.sum() > 0) now = DoubleArray(nowH.size) { nowH[it] * mass }
            }
            if (lallReal.isFinite()) {
                val tot = DoubleArray(M) { p -> logSumExp(DoubleArray(lnowPer[p].size) { lnowPer[p][it] + logL[p][it] }) }
                val lallH = logSumExp(DoubleArray(M) { logPriors[it] + tot[it] })
                if (lallH.isFinite()) lnowTot = DoubleArray(M) { tot[it] + (lallReal - lallH) }
            }
        }
        // P(pattern | the stops so far), keeping P(all false) as it was
        patternP = normLog(DoubleArray(M) { logPriors[it] + logAddExp(lnowTot[it], lOpen(j + 1)) })

        // the most likely explanation of all the stops: per pattern its best path, each scored
        // under every pattern it fits, the compass weighing the patterns once
        val lz = DoubleArray(M) { Double.NEGATIVE_INFINITY }
        class Candidate(val path: IntArray, val d: Int)
        val candidates = ArrayList<Candidate>()
        for (p in 0 until M) {
            val s = patterns[p].stops
            val d = patterns[p].direction
            lz[p] = logSumExp(DoubleArray(J) { kk -> logSumExp(tailTerms[p][kk]) })
            viterbi(p, J, logw[p], heads, tails)?.let { best -> candidates.add(Candidate(IntArray(best.size) { if (best[it] >= 0) s[best[it]] else -1 }, d)) }
        }
        val lzMix = logSumExp(DoubleArray(M) { logPriors[it] + lz[it] })
        var logR = DoubleArray(M)
        if (lastL != null && lzMix.isFinite()) {
            // backward, per pattern, to the stop with the compass: the belief there given all the stops
            val pRealP = normLog(DoubleArray(M) { logPriors[it] + lz[it] })
            val wm = DoubleArray(M)
            for (p in 0 until M) {
                val s = patterns[p].stops
                val k = s.size
                val d = patterns[p].direction
                val lb = arrayOfNulls<DoubleArray>(J)
                val buf = DoubleArray(k)
                for (kk in J - 1 downTo lastLj) {
                    val sum = DoubleArray(k) { u -> tails[kk][2 * s[u] + d] }  // the last real stop
                    for (jj in (kk + 1) until max(J, kk + 1)) {
                        val w = logw[p][kk * J + jj] ?: continue
                        val after = lb[jj]!!
                        for (u in 0 until k) {
                            var c = 0
                            for (v in (u + 1) until k) buf[c++] = w[u * k + v] + after[v]
                            sum[u] = logAddExp(sum[u], logSumExp(buf, 0, c))
                        }
                    }
                    lb[kk] = sum
                }
                val sm = normLog(DoubleArray(k) { la[p][lastLj][it] + lb[lastLj]!![it] })
                val L = lastL[p]
                wm[p] = if (sm.sum() > 0) (0 until k).sumOf { sm[it] * L[it] } else L.sum() / L.size
            }
            val wBar = (0 until M).sumOf { pRealP[it] * wm[it] }
            if (wBar > 0) logR = DoubleArray(M) { ln(wm[it] / wBar) }
        }
        val lNone = lOpen(J)
        val lTotal = logAddExp(lzMix, lNone)
        var bestP = exp(lNone - lTotal)
        path = IntArray(J) { -1 }
        pathDirection = null
        val seen = HashSet<List<Int>>()
        for (cand in candidates) {
            if (!seen.add(cand.path.toList() + cand.d)) continue
            val l = logSumExp(DoubleArray(M) { logPriors[it] + logR[it] + score(cand.path, cand.d, it, J, logw[it], heads, tails) })
            val pCand = if (l.isFinite()) exp(l - lTotal) else 0.0
            if (pCand > bestP) { bestP = pCand; path = cand.path; pathDirection = cand.d }
        }
    }

    /**
     * The best explanation of the stops within pattern p (stations.py, _viterbi_pattern): each
     * stop's place in the pattern, -1 false. null if nothing explains them.
     */
    private fun viterbi(p: Int, J: Int, logw: Map<Int, DoubleArray>, heads: List<DoubleArray>, tails: List<DoubleArray>): IntArray? {
        val s = patterns[p].stops
        val k = s.size
        val d = patterns[p].direction
        val lReal = ln1p(-k("P_FALSE"))
        val vm = ArrayList<DoubleArray>()
        val backK = ArrayList<IntArray>()
        val backU = ArrayList<IntArray>()
        for (j in 0 until J) {
            val best = DoubleArray(k) { v -> heads[j][2 * s[v] + d] + lReal - ln(k.toDouble()) }  // the first real stop
            val fromK = IntArray(k) { -1 }
            val fromU = IntArray(k) { -1 }
            for (kk in 0 until j) {
                val w = logw[kk * J + j] ?: continue
                for (v in 0 until k) {
                    var top = vm[kk][0] + w[v]  // (u = 0)
                    var arg = 0
                    for (u in 1 until max(k, 1)) if (vm[kk][u] + w[u * k + v] > top) { top = vm[kk][u] + w[u * k + v]; arg = u }
                    if (top > best[v]) { best[v] = top; fromK[v] = kk; fromU[v] = arg }
                }
            }
            vm.add(best)
            backK.add(fromK)
            backU.add(fromU)
        }
        var endJ = 0
        var endU = 0
        var top = Double.NEGATIVE_INFINITY
        for (j in 0 until J) {
            var m = Double.NEGATIVE_INFINITY
            var arg = 0
            for (u in 0 until k) if (vm[j][u] + tails[j][2 * s[u] + d] > m) { m = vm[j][u] + tails[j][2 * s[u] + d]; arg = u }
            if (m > top) { top = m; endJ = j; endU = arg }
        }
        if (!top.isFinite()) return null
        val path = IntArray(J) { -1 }
        var j = endJ
        var u = endU
        while (j >= 0) {
            path[j] = u
            val nj = backK[j][u]
            val nu = backU[j][u]
            j = nj
            u = nu
        }
        return path
    }

    /** log p(the stops, and this explanation of them | pattern p): -inf if p can't explain them so (stations.py, _score_path_under_pattern). */
    private fun score(
        path: IntArray, d: Int, p: Int, J: Int, logw: Map<Int, DoubleArray>, heads: List<DoubleArray>, tails: List<DoubleArray>,
    ): Double {
        if (d != patterns[p].direction) return Double.NEGATIVE_INFINITY
        val real = path.indices.filter { path[it] >= 0 }
        val j0 = real.firstOrNull() ?: return lOpen(J)
        val jl = real.last()
        val us = ArrayList<Int>()
        for (j in real) {
            val u = local[p][path[j]] ?: return Double.NEGATIVE_INFINITY
            if (us.isNotEmpty() && u <= us.last()) return Double.NEGATIVE_INFINITY
            us.add(u)
        }
        val k = patterns[p].stops.size
        var total = heads[j0][2 * path[j0] + d] + ln1p(-k("P_FALSE")) - ln(k.toDouble())
        for (i in 1 until max(real.size, 1)) {
            val w = logw[real[i - 1] * J + real[i]] ?: return Double.NEGATIVE_INFINITY
            total += w[us[i - 1] * k + us[i]]
        }
        return total + tails[jl][2 * path[jl] + d]
    }

    /** The station of every stop in the most likely explanation, null where it was no station. */
    fun pathNames(): List<String?> = path.map { if (it >= 0) tr.stations[it] else null }

    /**
     * Track position (metres along the travel direction's profile, increasing southwards) for
     * each second in `dist`, anchored to every real stop in `path` and scaled between
     * consecutive real stops. null when the layer has no station path.
     */
    fun positions(stopTimes: List<Int>, dist: DoubleArray): DoubleArray? {
        val dir = pathDirection ?: return null
        if (dist.isEmpty()) return null
        val step = if (dir == 0) 1.0 else -1.0
        val at = tr.profiles[usual(step)].station_s
        if (at.isEmpty()) return null
        val loS = at.first()
        val hiS = at.last()
        class Anchor(val t: Int, val s: Double, val d: Double)
        val anchors = ArrayList<Anchor>()
        for (k in 0 until min(path.size, stopTimes.size)) {
            if (path[k] < 0) continue
            val t = stopTimes[k]
            if (t >= 0 && t < dist.size) anchors.add(Anchor(t, at[path[k]], dist[t]))
        }
        if (anchors.isEmpty()) return null
        val out = DoubleArray(dist.size)
        var j = 0
        for (t in dist.indices) {
            while (j + 1 < anchors.size && t >= anchors[j + 1].t) j += 1
            val pos = if (t <= anchors[0].t) {
                anchors[0].s - step * (anchors[0].d - dist[t])
            } else if (j + 1 >= anchors.size) {
                anchors[j].s + step * (dist[t] - anchors[j].d)
            } else {
                val a = anchors[j]
                val b = anchors[j + 1]
                val span = b.d - a.d
                val frac = if (span > 0) (dist[t] - a.d) / span else 0.0
                a.s + (b.s - a.s) * frac
            }
            out[t] = min(max(pos, loS), hiS)
        }
        return out
    }

    private class Segment(val last: Int, val next: Int?, val from: Double, val to: Double?)

    /**
     * For the hypothesis (station a, direction dir) and metres since that stop: the station
     * behind, the next one ahead that hasn't clearly been passed (an express skips some), and the
     * position between them.
     */
    private fun segment(a: Int, dir: Int, d: Double): Segment {
        val step = if (dir == 0) 1 else -1
        val at = tr.profiles[usual(step.toDouble())].station_s
        val here = at[a] + step * d
        var nxt = a + step
        while (nxt in 0 until nS && step * (at[nxt] - here) < -300) nxt += step
        if (nxt !in 0 until nS) return Segment(a, null, abs(here - at[a]), null)
        return Segment(nxt - step, nxt, abs(here - at[nxt - step]), max(abs(at[nxt] - here), 0.0))
    }

    /** The most probable (station, direction) of the last real stop, turned into "between here and there". `d`: metres since the latest stop. */
    fun place(metresSinceStop: Double): Belief.Place? {
        if (now.isEmpty()) return null
        val ranked = now.indices.sortedByDescending { now[it] }
        val best = ranked[0]
        val second = ranked[1]
        if (now[best] <= 0.2) return null  // one stop in, with nothing to tell the stations apart
        val seg = segment(best / 2, best % 2, sinceReal[best] + metresSinceStop)
        var alternative: String? = null
        if (now[second] > 0.15) {
            val alt = segment(second / 2, second % 2, sinceReal[second] + metresSinceStop)
            alternative = tr.stations[alt.last] + (alt.next?.let { " → " + tr.stations[it] } ?: "")
        }
        val span = seg.to?.let { seg.from + it } ?: 1.0
        return Belief.Place(
            last = tr.stations[seg.last], next = seg.next?.let { tr.stations[it] },
            southbound = best % 2 == 0, confidence = now[best],
            progress = if (seg.next == null) 0.0 else min(max(seg.from / max(span, 1.0), 0.0), 1.0),
            metresFromLast = seg.from, metresToNext = seg.to, alternative = alternative,
        )
    }

    /** Where the last real stop was, most probable first. */
    fun top(k: Int): List<Belief.Station> =
        now.indices.filter { now[it] > 0.005 }.sortedByDescending { now[it] }.take(k)
            .map { Belief.Station(tr.stations[it / 2], it % 2 == 0, now[it]) }
}

fun logAddExp(a: Double, b: Double): Double {
    val m = max(a, b)
    return if (m == Double.NEGATIVE_INFINITY) Double.NEGATIVE_INFINITY else m + ln(exp(a - m) + exp(b - m))
}

/** log Σ exp(x[i]) over x[from ..< to]. */
fun logSumExp(x: DoubleArray, from: Int = 0, to: Int = x.size): Double {
    var m = Double.NEGATIVE_INFINITY
    for (i in from until to) if (x[i] > m) m = x[i]
    if (!m.isFinite()) return m
    var s = 0.0
    for (i in from until to) s += exp(x[i] - m)
    return m + ln(s)
}
