import Foundation

/// Which station: model/stations.py's second layer, an HMM over the stops the first layer
/// finds, as a mixture of directed stop patterns (model/patterns.py; Patterns.swift): each
/// pattern an HMM over the stations it serves, plus an all-stations fallback either way.
/// Every possible leg a -> b is weighed by its length and (where there is one) the yaw rate
/// measured along it against the map; any stop may be false (not at a station: a hold at
/// a signal), and the leg then runs on to the next. After that HMM, the latest stop's
/// belief is updated once by the compass: the heading the train left the stop before on
/// and the one it arrived on, against the track's at each station. `run` is the whole layer
/// over the stops so far, as the pipeline runs it causally at each stop.
final class StationLayer {
    private let tr: Model.Track
    private let c: [String: Double]
    private let nS: Int
    private let lineM: Double
    private let trueD: [Double], logTrueD: [Double]  // [a * n + b] metres from a to b (1 on the diagonal)
    private let rem: [Double]  // [a * 2 + d] metres of track ahead of station a, travelling in direction d
    private let logTransBase: [Double]  // [a * n + b] the all-stations skip prior, either way: what a span's total is taken under
    private let standing: [[Double]]  // [direction][station] compass degrees a train of that direction stands on
    let patterns: [StopPattern]
    private let logPriors: [Double]
    private let logT: [[Double]], logUnexp: [[Double]]  // per pattern, [u * k + v]
    private let local: [[Int: Int]]  // per pattern: station -> its place in the pattern
    // from the latest run
    private var now: [Double] = []  // [station * 2 + direction] P(the last real stop was there | stops so far)
    private var sinceReal: [Double] = []  // per (station, direction): m from its stop to the latest stop
    private var path: [Int] = []  // station of each stop in the most likely explanation, -1 false
    private(set) var pathDirection: Int?  // 0 south, 1 north; nil: no stop at a station
    private(set) var pReal: Double?  // P(the latest stop is at a station | the stops so far)
    private(set) var lastLeg: Double?  // m, from the stop before to the latest
    private(set) var patternP: [Double]  // P(pattern | the stops so far); the priors before the first

    /// `patterns`: nil, only the all-stations fallback.
    init(model: Model, patterns given: [StopPattern]? = nil) {
        tr = model.track
        c = model.stations
        nS = tr.stations.count
        let sinH = tr.profiles.map { $0.heading_south.map { sin($0 * .pi / 180) } }
        let cosH = tr.profiles.map { $0.heading_south.map { cos($0 * .pi / 180) } }
        let south = tr.profiles[tr.south].station_s, north = tr.profiles[tr.north].station_s
        lineM = south.last! - south.first!
        let n = nS
        var d = [Double](repeating: 1, count: n * n)
        for a in 0..<n { for b in 0..<n where a != b { d[a * n + b] = b > a ? south[b] - south[a] : north[a] - north[b] } }
        trueD = d
        logTrueD = d.map { log($0) }
        rem = (0..<n).flatMap { a in [a < n - 1 ? south[n - 1] - south[a] : 0, a > 0 ? north[a] - north[0] : 0] }
        let base = StationLayer.logSkip(n, model.stations["P_SKIP"]!)
        logTransBase = (0..<(n * n)).map { k in
            let (a, b) = (k / n, k % n)
            return b > a ? base[k] : base[(n - 1 - a) * n + (n - 1 - b)]
        }
        var stand: [[Double]] = [[], []]
        for (dir, direction) in [1.0, -1.0].enumerated() {
            let k = direction > 0 ? model.track.south : model.track.north, step = model.track.profiles[k].step
            stand[dir] = model.track.profiles[k].station_s.map { s in
                let e = StationLayer.interp(sinH[k], s, step), nth = StationLayer.interp(cosH[k], s, step)
                return StationLayer.mod360(atan2(e, nth) * 180 / .pi + (direction > 0 ? 0 : 180))
            }
        }
        standing = stand
        let pats = given ?? StopPattern.unknownOnly(stations: n, pSkip: model.stations["P_SKIP"]!)
        patterns = pats
        let total = pats.reduce(0) { $0 + $1.prior }
        logPriors = pats.map { log($0.prior / total) }
        logT = pats.map { StationLayer.logSkip($0.stops.count, $0.pSkip) }
        logUnexp = pats.map { p in StationLayer.logUnexplained(p.stops.count) }
        local = pats.map { p in Dictionary(uniqueKeysWithValues: p.stops.enumerated().map { ($1, $0) }) }
        patternP = pats.map { $0.prior / total }
    }

    /// [u * k + v] log 1 / (the stops after u), for v after u, of k stops in a row: where an
    /// unexplained stop goes next, any later stop as likely as another.
    private static func logUnexplained(_ k: Int) -> [Double] {
        var out = [Double](repeating: -.infinity, count: k * k)
        for u in 0..<k {
            let w: Double = -log(Double(k - 1 - u))
            for v in (u + 1)..<k { out[u * k + v] = w }
        }
        return out
    }

    /// [u * k + v] log P(the next stop is v | this one is u), u < v, of k stops in a row: each
    /// skipped one a factor p, each row normalised (model/stations.py, _log_skip_matrix).
    private static func logSkip(_ k: Int, _ p: Double) -> [Double] {
        var out = [Double](repeating: -.infinity, count: k * k)
        guard k >= 2 else { return out }
        for u in 0..<k { for v in (u + 1)..<k {
            let skips = v - u - 1
            out[u * k + v] = p > 0 ? Double(skips) * log(p) : (skips == 0 ? 0 : -.infinity)
        } }
        for u in 0..<(k - 1) {
            let row = logSumExp(Array(out[(u * k)..<((u + 1) * k)]))
            for v in 0..<k { out[u * k + v] -= row }
        }
        return out
    }

    // MARK: the map

    private static func interp(_ a: [Double], _ x: Double, _ step: Double) -> Double {
        let u = min(max(x / step, 0), Double(a.count - 1))
        let i = min(Int(u), a.count - 2)
        return a[i] + (a[i + 1] - a[i]) * (u - Double(i))
    }

    private static func mod360(_ x: Double) -> Double { let m = x.truncatingRemainder(dividingBy: 360); return m < 0 ? m + 360 : m }

    /// The profile (index) of the track a train of this direction (> 0: southbound) runs on.
    private func usual(_ direction: Double) -> Int { direction > 0 ? tr.south : tr.north }

    // MARK: the legs

    /// What the first layer measured, per second since the first stop.
    struct Measured {
        var dist: [Double]  // m run by the start of each second (none while standing)
        var v: [Double]  // m/s
        var stand: [Bool]
        var yaw: [Double?]  // rad/s, positive = turning left
        var yawSd: [Double]
        var heading: [Double]?  // compass degrees of travel, nan where not known
    }

    /// Yaw log-likelihood along the leg from second t0 to t1, were it from station a to b.
    private func legYaw(_ a: Int, _ b: Int, _ dMeas: Double, _ t0: Int, _ use: [Int], _ m: Measured) -> Double {
        let direction: Double = b > a ? 1 : -1
        let on = tr.profiles[usual(direction)]
        let sa = on.station_s[a], scale = trueD[a * nS + b] / dMeas
        let o = c["YAW_OUTLIER"]!
        var sum = 0.0
        for t in use {
            let pos = sa + direction * (m.dist[t] - m.dist[t0]) * scale
            let r = (m.yaw[t]! - m.v[t] * direction * StationLayer.interp(on.curvature, pos, on.step)) / m.yawSd[t]
            sum += log((1 - o) * exp(-0.5 * r * r) + o * 0.05)
        }
        return c["YAW_WEIGHT"]! * sum
    }

    /// The span from second t0 to t1, with `nFalse` false stops inside it, were it from
    /// station a to b ([a * n + b]): how well its distance (a Gaussian core and Laplace
    /// outliers of the relative error) and its yaw rate fit, whatever the pattern; and the
    /// total over the whole line under the all-stations prior (stations.py, _span_obs).
    /// Yaw only shares the core's weight out among the station pairs.
    private func spanObs(_ t0: Int, _ t1: Int, _ nFalse: Int, _ m: Measured) -> (lw: [Double], total: Double) {
        let n = nS
        let d = max(m.dist[t1] - m.dist[t0], 1)
        let pi = c["LEG_CORE"]!, sigma = c["LEG_SD"]!, lap = c["LEG_OUTLIER_B"]!
        var lcore = [Double](repeating: -.infinity, count: n * n), lout = lcore
        for a in 0..<n { for b in 0..<n where a != b {
            let k = a * n + b
            // where the false stops fell: anywhere along the leg (ordered uniforms)
            let falsePos = nFalse > 0 ? lgamma(Double(nFalse + 1)) - Double(nFalse) * logTrueD[k] : 0
            let e = d / trueD[k] - 1
            lcore[k] = log(pi) - 0.5 * (e / sigma) * (e / sigma) - log(sigma * (2 * Double.pi).squareRoot()) - logTrueD[k] + falsePos
            lout[k] = pi < 1 ? log1p(-pi) - abs(e) / lap - log(2 * lap) - logTrueD[k] + falsePos : -.infinity
        } }
        let total = logSumExp((0..<(n * n)).map { logAddExp(lcore[$0] + logTransBase[$0], lout[$0] + logTransBase[$0]) })
        guard total.isFinite else {  // nothing explains it: its distance anywhere on the line
            return (zip(lcore, lout).map(logAddExp), -log(lineM))
        }
        var lwCore = lcore
        var use: [Int] = []
        for t in t0..<t1 where m.yaw[t] != nil && m.v[t] > c["MIN_YAW_SPEED"]! { use.append(t) }
        if use.count >= 5 {
            // the pairs near the best by distance get their yaw; the rest the worst of those
            let best = lcore.max()!
            var ls = [Double](repeating: .nan, count: n * n)
            var least = Double.infinity
            for a in 0..<n { for b in 0..<n where a != b && lcore[a * n + b] >= best - c["LEG_PRUNE"]! {
                ls[a * n + b] = legYaw(a, b, d, t0, use, m)
                least = min(least, ls[a * n + b])
            } }
            for k in 0..<(n * n) where ls[k].isNaN { ls[k] = k / n == k % n ? -.infinity : least }
            let coreTotal = logSumExp((0..<(n * n)).map { lcore[$0] + logTransBase[$0] })
            if coreTotal.isFinite {
                let shift = coreTotal - logSumExp((0..<(n * n)).map { lcore[$0] + logTransBase[$0] + ls[$0] })
                lwCore = (0..<(n * n)).map { lcore[$0] + ls[$0] + shift }
            }
        }
        return (zip(lwCore, lout).map(logAddExp), total)
    }

    /// [u * k + v] a span's weight within pattern `p`: its observation, the pattern's skip
    /// prior, an unexplained floor (any hop ahead, P_UNEXPLAINED as likely as everything the
    /// whole line explains), its false stops and its real end (stations.py, _pattern_span_logw).
    private func patternSpan(_ obs: (lw: [Double], total: Double), _ p: Int, _ nFalse: Int) -> [Double] {
        let s = patterns[p].stops, k = s.count, n = nS, pFalse = c["P_FALSE"]!
        let floor = obs.total + log(c["P_UNEXPLAINED"]! / Double(2 * n))
        let extra = (nFalse == 0 ? 0 : Double(nFalse) * log(pFalse)) + log1p(-pFalse)
        var out = [Double](repeating: -.infinity, count: k * k)
        for u in 0..<k { for v in (u + 1)..<k {
            let i = u * k + v
            out[i] = logAddExp(obs.lw[s[u] * n + s[v]] + logT[p][i], floor + logUnexp[p][i]) + extra
        } }
        return out
    }

    private func lOpen(_ m: Int) -> Double {
        m == 0 ? 0 : Double(m) * log(c["P_FALSE"]! * Double(nS - 1) / lineM)
    }

    /// log-likelihood of running `d` metres past a stop with `cap` metres of track left
    /// (floored at TERMINUS_TOL_M): nothing within it, the leg's outlier tail beyond it
    /// (stations.py, _end_bound).
    private func endBound(_ d: Double, _ cap: Double) -> Double {
        let over = max(d / max(cap, c["TERMINUS_TOL_M"]!) - 1, 0)
        return over > 0 ? logAddExp(-over / c["LEG_OUTLIER_B"]!, log(c["P_UNEXPLAINED"]!)) : 0
    }

    /// [station * 2 + direction] each pattern's [u] log values on the line, mixed by the
    /// priors (and `extra`, per pattern).
    private func mix(_ per: [[Double]], extra: [Double]? = nil) -> [Double] {
        var out = [Double](repeating: -.infinity, count: 2 * nS)
        for (p, arr) in per.enumerated() {
            let w = logPriors[p] + (extra?[p] ?? 0), d = patterns[p].direction
            for (u, s) in patterns[p].stops.enumerated() { out[2 * s + d] = logAddExp(out[2 * s + d], w + arr[u]) }
        }
        return out
    }

    private static func normLog(_ x: [Double]) -> [Double] {
        let s = logSumExp(x)
        guard s.isFinite else { return x.map { _ in 0 } }
        let p = x.map { exp($0 - s) }
        let tot = p.reduce(0, +)
        return tot > 0 ? p.map { $0 / tot } : x.map { _ in 0 }
    }

    // MARK: the compass

    /// The circular mean (degrees) of the headings known in seconds [lo, hi), if there are five.
    private func circularMean(_ h: [Double], _ lo: Int, _ hi: Int) -> Double? {
        var sx = 0.0, cx = 0.0, count = 0
        for t in max(lo, 0)..<max(min(hi, h.count), max(lo, 0)) where h[t].isFinite {
            sx += sin(h[t] * .pi / 180); cx += cos(h[t] * .pi / 180); count += 1
        }
        guard count >= 5 else { return nil }
        return StationLayer.mod360(atan2(sx / Double(count), cx / Double(count)) * 180 / .pi)
    }

    /// [station * 2 + direction] how well a heading fits the track where a train of each
    /// direction stands at each station, in (0, 1].
    private func stationLike(_ deg: Double?) -> [Double]? {
        guard let deg else { return nil }
        let o = c["HEADING_OUTLIER"]!
        var out = [Double](repeating: 0, count: 2 * nS)
        for a in 0..<nS { for d in 0..<2 {
            let z = (StationLayer.mod360(deg - standing[d][a] + 180) - 180) / c["HEADING_SD"]!
            out[2 * a + d] = (1 - o) * exp(-0.5 * z * z) + o * 0.05
        } }
        return out
    }

    /// That likelihood against any heading at all, bounded: the compass may be saying nothing.
    private func bounded(_ like: Double) -> Double {
        let p = c["HEADING_P_BAD"]!
        return (1 - p) * like * exp(c["HEADING_VS_ANY"]!) + p
    }

    /// The compass at stop j, on the whole line (stations.py, _heading_leg_ratios): at the
    /// first stop the heading around it; later, for every way into stop j from an earlier
    /// stop k, the heading the train left k on and the one it arrived on (their geometric
    /// mean). nil when there is no heading at all.
    private func headingLegs(_ j: Int, _ ts: [Int], _ m: Measured, _ spans: [Int]) -> (first: [Double]?, legs: [Int: [Double]])? {
        guard let h = m.heading else { return nil }
        let n = nS, tj = ts[j]
        let first = stationLike(circularMean(h, max(tj - 30, j > 0 ? ts[j - 1] : max(tj - 15, 0)), tj + 15))?.map(bounded)
        if j == 0 { return first.map { ($0, [:]) } }
        var used = first != nil
        var legs: [Int: [Double]] = [:]  // [(a * n + b) * 2 + d] log ratio
        for k in spans {
            let tk = ts[k]
            let arr = stationLike(circularMean(h, max(tj - 30, tk), tj + 15))
            var dep = tk
            for t in tk...min(tj, m.stand.count - 1) where !m.stand[t] { dep = t; break }
            let depLike = stationLike(circularMean(h, max(tk, dep - 5), min(dep + 30, tj + 1)))
            if depLike == nil, arr == nil { continue }
            used = true
            var out = [Double](repeating: 0, count: n * n * 2)
            for a in 0..<n { for b in 0..<n { for d in 0..<2 {
                let like: Double
                if let depLike, let arr { like = (depLike[2 * a + d] * arr[2 * b + d]).squareRoot() }
                else if let depLike { like = depLike[2 * a + d] }
                else { like = arr![2 * b + d] }
                out[(a * n + b) * 2 + d] = log(bounded(like))
            } } }
            legs[k] = out
        }
        return used ? (first, legs) : nil
    }

    /// [u] what the compass makes of stop j within pattern p, as a likelihood ratio to
    /// multiply its belief by (stations.py, _pattern_heading_ratio).
    private func headingRatio(_ p: Int, _ j: Int, _ pre: (first: [Double]?, legs: [Int: [Double]]),
                              _ la: [[Double]], _ logw: [Int: [Double]], _ head: [Double], _ J: Int) -> [Double] {
        let s = patterns[p].stops, k = s.count, d = patterns[p].direction, n = nS
        if j == 0 { return s.map { pre.first?[2 * $0 + d] ?? 1 } }
        let lReal = log1p(-c["P_FALSE"]!)
        let logK: Double = log(Double(k))
        var first = [Double](repeating: 0, count: k)
        for u in 0..<k {
            let i = 2 * s[u] + d
            let fromBefore: Double = pre.first.map { log($0[i]) } ?? 0
            first[u] = head[i] + lReal - logK + fromBefore
        }
        var terms: [[Double]] = [first]
        for kk in 0..<j {
            guard let w = logw[kk * J + j] else { continue }
            let legL = pre.legs[kk]
            var next = [Double](repeating: 0, count: k)
            for v in 0..<k {
                var each = [Double](repeating: 0, count: k)
                for u in 0..<k {
                    let leg: Double = legL.map { $0[(s[u] * n + s[v]) * 2 + d] } ?? 0
                    each[u] = la[kk][u] + w[u * k + v] + leg
                }
                next[v] = logSumExp(each)
            }
            terms.append(next)
        }
        return (0..<k).map { u in
            let with = logSumExp(terms.map { $0[u] })
            guard la[j][u].isFinite, with.isFinite else { return 1 }
            return exp(min(max(with - la[j][u], -20), 20))
        }
    }

    // MARK: the layer

    /// The layer over the stops (seconds into `m`'s arrays), given the first layer's
    /// odometry and speeds since the first stop, smoothed up to the last of them, and what
    /// was measured each second. Keeps what the latest stop says (stations.py, _localise:
    /// the filtered belief at the last stop, and the most likely explanation of them all).
    func run(stops ts: [Int], _ m: Measured) {
        let n = nS, J = ts.count, M = patterns.count
        guard J > 0 else { return }
        let lReal = log1p(-c["P_FALSE"]!)
        let pFalse = c["P_FALSE"]!
        // spans k -> j between real stops, those between them false; their observation on the whole line
        var obs: [Int: (lw: [Double], total: Double)] = [:]  // [k * J + j]
        for j in 0..<J { for k in 0..<j where pFalse > 0 || k == j - 1 { obs[k * J + j] = spanObs(ts[k], ts[j], j - k - 1, m) } }
        // a false stop with no real stop after it (before the first, after the last): anywhere
        // on an average leg, but no further than the track left from where the train is
        func head(_ j: Int) -> [Double] {
            (0..<(2 * n)).map { i in lOpen(j) + (j > 0 ? endBound(m.dist[ts[j]] - m.dist[ts[0]], rem[2 * (i / 2) + 1 - i % 2]) : 0) }
        }
        func tail(_ k: Int, _ j: Int) -> [Double] {
            (0..<(2 * n)).map { i in lOpen(j - k) + (j > k ? endBound(m.dist[ts[j]] - m.dist[ts[k]], rem[i]) : 0) }
        }
        let heads = (0..<J).map(head)
        let tails = (0..<J).map { k in tail(k, J - 1) }  // [k]: the stops after k false, up to the last

        // per pattern: span weights, forward pass
        var logw: [[Int: [Double]]] = []  // [p][k * J + j] [u * k + v]
        var la: [[[Double]]] = []  // [p][j][u] log p(stops up to j, j real, at u)
        for p in 0..<M {
            let s = patterns[p].stops, k = s.count, d = patterns[p].direction
            var w: [Int: [Double]] = [:]
            for (key, o) in obs { w[key] = patternSpan(o, p, key % J - key / J - 1) }
            var lap: [[Double]] = []
            for j in 0..<J {
                var sum = (0..<k).map { u in heads[j][2 * s[u] + d] + lReal - log(Double(k)) }  // the first real stop
                for kk in 0..<j {
                    guard let wk = w[kk * J + j] else { continue }
                    for v in 0..<k { sum[v] = logAddExp(sum[v], logSumExp((0..<v).map { u in lap[kk][u] + wk[u * k + v] })) }
                }
                lap.append(sum)
            }
            logw.append(w)
            la.append(lap)
        }

        // filtered at the last stop
        let j = J - 1
        var tailTerms: [[[Double]]] = []  // [p][k][u]: k the last real stop
        var lnowPer: [[Double]] = [], lfalse: [Double] = []
        for p in 0..<M {
            let s = patterns[p].stops, d = patterns[p].direction
            let t = (0...j).map { kk in s.indices.map { u in la[p][kk][u] + tails[kk][2 * s[u] + d] } }
            tailTerms.append(t)
            lfalse.append(logSumExp([lOpen(j + 1)] + (0..<j).map { logSumExp(t[$0]) }))
            lnowPer.append(s.indices.map { u in logSumExp(t.map { $0[u] }) })
        }
        let lrealMix = logSumExp((0..<M).map { logPriors[$0] + logSumExp(la[$0][j]) })
        let lfalseMix = logSumExp((0..<M).map { logPriors[$0] + lfalse[$0] })
        pReal = lrealMix.isFinite ? 1 / (1 + exp(lfalseMix - lrealMix)) : 0
        let lnowGrid = mix(lnowPer)
        let lallReal = logSumExp(lnowGrid)
        let lall = logAddExp(lallReal, lOpen(j + 1))
        now = lnowGrid.map { exp($0 - lall) }
        // how far back the last real stop was, per (station, direction): the likeliest
        sinceReal = (0..<(2 * n)).map { _ in 0 }
        var bestK = [Double](repeating: -.infinity, count: 2 * n)
        for kk in 0...j {
            let g = mix((0..<M).map { tailTerms[$0][kk] })
            for i in 0..<(2 * n) where g[i] > bestK[i] { bestK[i] = g[i]; sinceReal[i] = m.dist[ts[j]] - m.dist[ts[kk]] }
        }
        lastLeg = j > 0 ? m.dist[ts[j]] - m.dist[ts[j - 1]] : nil

        // the compass, after the HMM (so it never says whether a stop was real): the latest
        // stop's belief by its own heading, and the ride by the latest stop that has one
        var lastL: (L: [[Double]], j: Int)?
        if m.heading != nil {
            for jj in stride(from: j, through: 0, by: -1) {
                let spans = (0..<jj).filter { pFalse > 0 || $0 == jj - 1 }
                guard let pre = headingLegs(jj, ts, m, spans) else { continue }
                lastL = ((0..<M).map { headingRatio($0, jj, pre, la[$0], logw[$0], heads[jj], J) }, jj)
                break
            }
        }
        var lnowTot = lnowPer.map(logSumExp)
        if let lastL, lastL.j == j {
            let logL = lastL.L.map { $0.map { log($0) } }
            let mass = now.reduce(0, +)
            if mass > 0 {
                let nowH = StationLayer.normLog(mix((0..<M).map { p in zip(lnowPer[p], logL[p]).map(+) }))
                if nowH.reduce(0, +) > 0 { now = nowH.map { $0 * mass } }
            }
            if lallReal.isFinite {
                let tot = (0..<M).map { p in logSumExp(zip(lnowPer[p], logL[p]).map(+)) }
                let lallH = logSumExp((0..<M).map { logPriors[$0] + tot[$0] })
                if lallH.isFinite { lnowTot = tot.map { $0 + (lallReal - lallH) } }
            }
        }
        // P(pattern | the stops so far), keeping P(all false) as it was
        patternP = StationLayer.normLog((0..<M).map { logPriors[$0] + logAddExp(lnowTot[$0], lOpen(j + 1)) })

        // the most likely explanation of all the stops: per pattern its best path, each
        // scored under every pattern it fits, the compass weighing the patterns once
        var lz = [Double](repeating: -.infinity, count: M)
        var candidates: [(path: [Int], d: Int)] = []
        for p in 0..<M {
            let s = patterns[p].stops, d = patterns[p].direction
            lz[p] = logSumExp((0..<J).map { kk in logSumExp(tailTerms[p][kk]) })
            if let best = viterbi(p, J, logw[p], heads, tails) {
                candidates.append((best.map { $0 >= 0 ? s[$0] : -1 }, d))
            }
        }
        let lzMix = logSumExp((0..<M).map { logPriors[$0] + lz[$0] })
        var logR = [Double](repeating: 0, count: M)
        if let lastL, lzMix.isFinite {
            // backward, per pattern, to the stop with the compass: the belief there given all the stops
            let pReal = StationLayer.normLog((0..<M).map { logPriors[$0] + lz[$0] })
            var wm = [Double](repeating: 0, count: M)
            for p in 0..<M {
                let s = patterns[p].stops, k = s.count, d = patterns[p].direction
                var lb = [[Double]](repeating: [], count: J)
                for kk in stride(from: J - 1, through: lastL.j, by: -1) {
                    var sum = (0..<k).map { u in tails[kk][2 * s[u] + d] }  // the last real stop
                    for jj in (kk + 1)..<max(J, kk + 1) {
                        guard let w = logw[p][kk * J + jj] else { continue }
                        for u in 0..<k { sum[u] = logAddExp(sum[u], logSumExp(((u + 1)..<k).map { v in w[u * k + v] + lb[jj][v] })) }
                    }
                    lb[kk] = sum
                }
                let sm = StationLayer.normLog(zip(la[p][lastL.j], lb[lastL.j]).map(+))
                let L = lastL.L[p]
                wm[p] = sm.reduce(0, +) > 0 ? zip(sm, L).reduce(0) { $0 + $1.0 * $1.1 } : L.reduce(0, +) / Double(L.count)
            }
            let wBar = zip(pReal, wm).reduce(0) { $0 + $1.0 * $1.1 }
            if wBar > 0 { logR = wm.map { log($0 / wBar) } }
        }
        let lNone = lOpen(J)
        let lTotal = logAddExp(lzMix, lNone)
        var bestP = exp(lNone - lTotal)
        path = [Int](repeating: -1, count: J)
        pathDirection = nil
        var seen = Set<[Int]>()
        for cand in candidates where seen.insert(cand.path + [cand.d]).inserted {
            let l = logSumExp((0..<M).map { logPriors[$0] + logR[$0] + score(cand.path, cand.d, $0, J, logw[$0], heads, tails) })
            let pCand = l.isFinite ? exp(l - lTotal) : 0
            if pCand > bestP { (bestP, path, pathDirection) = (pCand, cand.path, cand.d) }
        }
    }

    /// The best explanation of the stops within pattern p (stations.py, _viterbi_pattern):
    /// each stop's place in the pattern, -1 false. nil if nothing explains them.
    private func viterbi(_ p: Int, _ J: Int, _ logw: [Int: [Double]], _ heads: [[Double]], _ tails: [[Double]]) -> [Int]? {
        let s = patterns[p].stops, k = s.count, d = patterns[p].direction
        let lReal = log1p(-c["P_FALSE"]!)
        var vm = [[Double]](), back = [[(k: Int, u: Int)]]()
        for j in 0..<J {
            var best = (0..<k).map { v in heads[j][2 * s[v] + d] + lReal - log(Double(k)) }  // the first real stop
            var from = [(k: Int, u: Int)](repeating: (-1, -1), count: k)
            for kk in 0..<j {
                guard let w = logw[kk * J + j] else { continue }
                for v in 0..<k {
                    var top = vm[kk][0] + w[v], arg = 0  // (u = 0)
                    for u in 1..<max(k, 1) where vm[kk][u] + w[u * k + v] > top { (top, arg) = (vm[kk][u] + w[u * k + v], u) }
                    if top > best[v] { best[v] = top; from[v] = (kk, arg) }
                }
            }
            vm.append(best)
            back.append(from)
        }
        var end = (j: 0, u: 0), top = -Double.infinity
        for j in 0..<J {
            var m = -Double.infinity, arg = 0
            for u in 0..<k where vm[j][u] + tails[j][2 * s[u] + d] > m { (m, arg) = (vm[j][u] + tails[j][2 * s[u] + d], u) }
            if m > top { (top, end) = (m, (j, arg)) }
        }
        guard top.isFinite else { return nil }
        var path = [Int](repeating: -1, count: J)
        var (j, u) = end
        while j >= 0 {
            path[j] = u
            (j, u) = back[j][u]
        }
        return path
    }

    /// log p(the stops, and this explanation of them | pattern p): -inf if p can't explain
    /// them so (stations.py, _score_path_under_pattern).
    private func score(_ path: [Int], _ d: Int, _ p: Int, _ J: Int, _ logw: [Int: [Double]], _ heads: [[Double]], _ tails: [[Double]]) -> Double {
        guard d == patterns[p].direction else { return -.infinity }
        let real = path.indices.filter { path[$0] >= 0 }
        guard let j0 = real.first, let jl = real.last else { return lOpen(J) }
        var us: [Int] = []
        for j in real {
            guard let u = local[p][path[j]] else { return -.infinity }
            if let last = us.last, u <= last { return -.infinity }
            us.append(u)
        }
        let k = patterns[p].stops.count
        var total = heads[j0][2 * path[j0] + d] + log1p(-c["P_FALSE"]!) - log(Double(k))
        for i in 1..<max(real.count, 1) {
            guard let w = logw[real[i - 1] * J + real[i]] else { return -.infinity }
            total += w[us[i - 1] * k + us[i]]
        }
        return total + tails[jl][2 * path[jl] + d]
    }

    /// The station of every stop in the most likely explanation, nil where it was no station.
    func pathNames() -> [String?] { path.map { $0 >= 0 ? tr.stations[$0] : nil } }

    /// For the hypothesis (station a, direction dir) and metres since that stop: the
    /// station behind, the next one ahead that hasn't clearly been passed (an express skips
    /// some), and the position between them.
    private func segment(_ a: Int, _ dir: Int, _ d: Double) -> (last: Int, next: Int?, from: Double, to: Double?) {
        let step = dir == 0 ? 1 : -1
        let at = tr.profiles[usual(Double(step))].station_s
        let here = at[a] + Double(step) * d
        var nxt = a + step
        while nxt >= 0, nxt < nS, Double(step) * (at[nxt] - here) < -300 { nxt += step }
        guard nxt >= 0, nxt < nS else { return (a, nil, abs(here - at[a]), nil) }
        return (nxt - step, nxt, abs(here - at[nxt - step]), max(abs(at[nxt] - here), 0))
    }

    /// The most probable (station, direction) of the last real stop, turned into "between
    /// here and there". `d`: metres since the latest stop.
    func place(metresSinceStop d: Double) -> Belief.Place? {
        guard !now.isEmpty else { return nil }
        let ranked = now.indices.sorted { now[$0] > now[$1] }
        let best = ranked[0], second = ranked[1]
        guard now[best] > 0.2 else { return nil }  // one stop in, with nothing to tell the stations apart
        let seg = segment(best / 2, best % 2, sinceReal[best] + d)
        var alternative: String?
        if now[second] > 0.15 {
            let alt = segment(second / 2, second % 2, sinceReal[second] + d)
            alternative = tr.stations[alt.last] + (alt.next.map { " → " + tr.stations[$0] } ?? "")
        }
        let span = seg.to.map { seg.from + $0 } ?? 1
        return Belief.Place(
            last: tr.stations[seg.last], next: seg.next.map { tr.stations[$0] },
            southbound: best % 2 == 0, confidence: now[best],
            progress: seg.next == nil ? 0 : min(max(seg.from / max(span, 1), 0), 1),
            metresFromLast: seg.from, metresToNext: seg.to, alternative: alternative)
    }

    /// Where the last real stop was, most probable first.
    func top(_ k: Int) -> [Belief.Station] {
        now.indices.filter { now[$0] > 0.005 }.sorted { now[$0] > now[$1] }.prefix(k)
            .map { .init(name: tr.stations[$0 / 2], southbound: $0 % 2 == 0, p: now[$0]) }
    }
}

func logAddExp(_ a: Double, _ b: Double) -> Double {
    let m = max(a, b)
    return m == -.infinity ? -.infinity : m + log(exp(a - m) + exp(b - m))
}

func logSumExp(_ x: [Double]) -> Double {
    let m = x.max() ?? -.infinity
    guard m.isFinite else { return m }
    return m + log(x.reduce(0) { $0 + exp($1 - m) })
}
