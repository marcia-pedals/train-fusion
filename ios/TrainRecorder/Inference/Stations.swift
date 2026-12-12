import Foundation

/// Which station: model/stations.py's second layer, an HMM over (station, direction) at
/// each stop the first layer finds, weighing every possible leg a -> b by its length and
/// (where there is one) the yaw rate measured along it against the map. Any stop may be
/// false (not at a station: a hold at a signal); the leg then runs on to the next. After
/// that HMM, each stop's belief is updated once by the compass: the heading the train left
/// the stop before on and the one it arrived on, against the track's at each station.
/// `run` is the whole layer over the stops so far, as the pipeline runs it causally at
/// each stop.
final class StationLayer {
    private let tr: Model.Track
    private let c: [String: Double]
    private let nS: Int
    private let lineM: Double
    private let trueD: [Double], logTrueD: [Double]  // [a * n + b] metres from a to b (1 on the diagonal)
    private let standing: [[Double]]  // [direction][station] compass degrees a train of that direction stands on
    // from the latest run
    private var now: [Double] = []  // [station * 2 + direction] P(the last real stop was there | stops so far)
    private var sinceReal: [Double] = []  // per (station, direction): m from its stop to the latest stop
    private var path: [Int] = []  // station of each stop in the most likely explanation, -1 false
    private(set) var pathDirection: Int?  // 0 south, 1 north; nil: no stop at a station
    private(set) var pReal: Double?  // P(the latest stop is at a station | the stops so far)
    private(set) var lastLeg: Double?  // m, from the stop before to the latest

    init(model: Model) {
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
        var stand: [[Double]] = [[], []]
        for (dir, direction) in [1.0, -1.0].enumerated() {
            let k = direction > 0 ? model.track.south : model.track.north, step = model.track.profiles[k].step
            stand[dir] = model.track.profiles[k].station_s.map { s in
                let e = StationLayer.interp(sinH[k], s, step), nth = StationLayer.interp(cosH[k], s, step)
                return StationLayer.mod360(atan2(e, nth) * 180 / .pi + (direction > 0 ? 0 : 180))
            }
        }
        standing = stand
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

    /// [a * n + b] log p(a span of the first layer's output | it ran from station a to b),
    /// with `nFalse` false stops inside it and the one at its end real (stations.py, _span_logw).
    /// A leg's relative distance error is a Gaussian core plus Laplace outliers; yaw only
    /// shares the core's weight out among the station pairs.
    private func spanLogW(_ t0: Int, _ t1: Int, _ nFalse: Int, _ m: Measured) -> [Double] {
        let n = nS, pFalse = c["P_FALSE"]!
        let d = max(m.dist[t1] - m.dist[t0], 1)
        let pi = c["LEG_CORE"]!, sigma = c["LEG_SD"]!, lap = c["LEG_OUTLIER_B"]!
        var lcore = [Double](repeating: -.infinity, count: n * n), lout = lcore
        for a in 0..<n { for b in 0..<n where a != b {
            let k = a * n + b
            var prior = Double(abs(b - a) - 1) * log(c["P_SKIP"]!)
            // where the false stops fell: anywhere along the leg (ordered uniforms)
            if nFalse > 0 { prior += lgamma(Double(nFalse + 1)) - Double(nFalse) * logTrueD[k] }
            let e = d / trueD[k] - 1
            lcore[k] = log(pi) - 0.5 * (e / sigma) * (e / sigma) - log(sigma * (2 * Double.pi).squareRoot()) - logTrueD[k] + prior
            lout[k] = pi < 1 ? log1p(-pi) - abs(e) / lap - log(2 * lap) - logTrueD[k] + prior : -.infinity
        } }
        var lw = zip(lcore, lout).map(logAddExp)
        var total = logSumExp(lw)
        if !total.isFinite {  // nothing explains it: its distance anywhere on the line
            total = -log(lineM)
        } else {
            var use: [Int] = []
            for t in t0..<t1 where m.yaw[t] != nil && m.v[t] > c["MIN_YAW_SPEED"]! { use.append(t) }
            var lwCore = lcore
            if use.count >= 5 {
                let best = lcore.max()!
                for a in 0..<n { for b in 0..<n where a != b && lcore[a * n + b] >= best - c["LEG_PRUNE"]! {
                    lwCore[a * n + b] += legYaw(a, b, d, t0, use, m)
                } }
            }
            let coreTotal = logSumExp(lcore)
            if coreTotal.isFinite {
                let shift = coreTotal - logSumExp(lwCore)
                lwCore = lwCore.map { $0 + shift }
            }
            lw = zip(lwCore, lout).map(logAddExp)
        }
        // an unexplained span: any hop ahead, P_UNEXPLAINED as likely as all the explanations
        let floor = total + log(c["P_UNEXPLAINED"]! / Double(n * (n - 1)))
        let extra = (nFalse == 0 ? 0 : Double(nFalse) * log(pFalse)) + log1p(-pFalse)
        for a in 0..<n { for b in 0..<n { lw[a * n + b] = a == b ? -.infinity : logAddExp(lw[a * n + b], floor) + extra } }
        return lw
    }

    private func lOpen(_ m: Int) -> Double {
        m == 0 ? 0 : Double(m) * log(c["P_FALSE"]! * Double(nS - 1) / lineM)
    }

    /// [b * 2 + d] the belief `la` at an earlier stop carried over a span `w` (stations.py, _forward).
    private func forward(_ la: [Double], _ w: [Double]) -> [Double] {
        let n = nS
        var out = [Double](repeating: -.infinity, count: 2 * n)
        var terms: [Double] = []
        for b in 0..<n { for d in 0..<2 {
            // southbound (d 0): from a station before b; northbound: after it
            terms.removeAll(keepingCapacity: true)
            for a in (d == 0 ? 0..<b : (b + 1)..<n) { terms.append(la[2 * a + d] + w[a * n + b]) }
            out[2 * b + d] = logSumExp(terms)
        } }
        return out
    }

    private func backward(_ lb: [Double], _ w: [Double]) -> [Double] {
        let n = nS
        var out = [Double](repeating: -.infinity, count: 2 * n)
        var terms: [Double] = []
        for a in 0..<n { for d in 0..<2 {
            terms.removeAll(keepingCapacity: true)
            for b in (d == 0 ? (a + 1)..<n : 0..<a) { terms.append(w[a * n + b] + lb[2 * b + d]) }
            out[2 * a + d] = logSumExp(terms)
        } }
        return out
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

    /// [station * 2 + direction] what the compass makes of stop j, as a likelihood ratio to
    /// multiply its belief by (stations.py, _heading_likelihood): at the first stop, from
    /// the heading around it; later, every way into stop j is weighed by the heading the
    /// train left the earlier stop on and the one it arrived on (their geometric mean).
    private func headingLikelihood(_ j: Int, _ ts: [Int], _ m: Measured, _ la: [[Double]], _ logw: [[Double]]) -> [Double]? {
        guard let h = m.heading else { return nil }
        let n = nS, tj = ts[j]
        let arrOnly = stationLike(circularMean(h, max(tj - 30, j > 0 ? ts[j - 1] : max(tj - 15, 0)), tj + 15))
        if j == 0 { return arrOnly.map { $0.map(bounded) } }
        var used = arrOnly != nil
        let first = lOpen(j) + log1p(-c["P_FALSE"]!) - log(Double(2 * n))
        var terms: [[Double]] = [(0..<(2 * n)).map { s in first + (arrOnly.map { log(bounded($0[s])) } ?? 0) }]
        for k in 0..<j {
            let tk = ts[k], w = logw[k * ts.count + j]
            let arr = stationLike(circularMean(h, max(tj - 30, tk), tj + 15))
            var dep = tk
            for t in tk...min(tj, m.stand.count - 1) where !m.stand[t] { dep = t; break }
            let depLike = stationLike(circularMean(h, max(tk, dep - 5), min(dep + 30, tj + 1)))
            if depLike == nil, arr == nil {
                terms.append(forward(la[k], w))
                continue
            }
            used = true
            var out = [Double](repeating: -.infinity, count: 2 * n)
            var sum: [Double] = []
            for b in 0..<n { for d in 0..<2 {
                sum.removeAll(keepingCapacity: true)
                for a in (d == 0 ? 0..<b : (b + 1)..<n) {
                    let like: Double
                    if let depLike, let arr { like = (depLike[2 * a + d] * arr[2 * b + d]).squareRoot() }
                    else if let depLike { like = depLike[2 * a + d] }
                    else { like = arr![2 * b + d] }
                    sum.append(la[k][2 * a + d] + w[a * n + b] + log(bounded(like)))
                }
                out[2 * b + d] = logSumExp(sum)
            } }
            terms.append(out)
        }
        guard used else { return nil }
        return (0..<(2 * n)).map { s in
            let with = logSumExp(terms.map { $0[s] })
            guard la[j][s].isFinite, with.isFinite else { return 1 }
            return exp(min(max(with - la[j][s], -20), 20))
        }
    }

    /// A belief times a likelihood ratio, its total kept.
    private func apply(_ belief: [Double], _ L: [Double]) -> [Double] {
        let mass = belief.reduce(0, +)
        guard mass > 0 else { return belief }
        let upd = zip(belief, L).map { $0 * $1 }
        let s = upd.reduce(0, +)
        return s > 0 ? upd.map { $0 * mass / s } : belief
    }

    // MARK: the layer

    /// The layer over the stops (seconds into `m`'s arrays), given the first layer's
    /// odometry and speeds since the first stop, smoothed up to the last of them, and what
    /// was measured each second. Keeps what the latest stop says.
    func run(stops ts: [Int], _ m: Measured) {
        let n = nS, J = ts.count
        let lReal = log1p(-c["P_FALSE"]!)
        var logw = [[Double]](repeating: [], count: J * J)  // [k * J + j]
        for j in 0..<J { for k in 0..<j { logw[k * J + j] = spanLogW(ts[k], ts[j], j - k - 1, m) } }
        // forward: la[j][b * 2 + d] = log p(stops up to j, j real, at (b, d))
        var la = [[Double]]()
        for j in 0..<J {
            var sum = [Double](repeating: lOpen(j) + lReal - log(Double(2 * n)), count: 2 * n)  // the first real stop
            for k in 0..<j {
                let f = forward(la[k], logw[k * J + j])
                for s in 0..<(2 * n) { sum[s] = logAddExp(sum[s], f[s]) }
            }
            la.append(sum)
        }
        let j = J - 1
        let lreal = la.map(logSumExp)
        // P(the latest stop real | stops so far): against it false, with every real stop before it (or none)
        let lfalse = logSumExp([lOpen(j + 1)] + (0..<j).map { lreal[$0] + lOpen(j - $0) })
        pReal = lreal[j].isFinite ? 1 / (1 + exp(lfalse - lreal[j])) : 0
        // where the last real stop among them was, and how far back
        var terms = [Double](repeating: -.infinity, count: 2 * n)
        var bestK = [Int](repeating: j, count: 2 * n), bestKVal = [Double](repeating: -.infinity, count: 2 * n)
        for k in 0...j { for s in 0..<(2 * n) {
            let x = la[k][s] + lOpen(j - k)
            terms[s] = logAddExp(terms[s], x)
            if x > bestKVal[s] { (bestKVal[s], bestK[s]) = (x, k) }
        } }
        let lall = logAddExp(logSumExp(terms), lOpen(j + 1))
        now = terms.map { exp($0 - lall) }
        sinceReal = bestK.map { m.dist[ts[j]] - m.dist[ts[$0]] }
        lastLeg = j > 0 ? m.dist[ts[j]] - m.dist[ts[j - 1]] : nil

        // the compass, after the HMM (so it never says whether a stop was real): the latest
        // stop's belief by its own heading, and the direction of the whole ride by the
        // latest stop that has one
        var rDir = [1.0, 1.0]
        if m.heading != nil {
            var last: (L: [Double], j: Int)?
            for k in 0..<J {
                guard let L = headingLikelihood(k, ts, m, la, logw) else { continue }
                if k == j { now = apply(now, L) }
                last = (L, k)
            }
            if let last {
                // backward: lb[k] = log p(stops after k | k real, state at k), for the belief
                // at that stop given all the stops
                var lb = [[Double]](repeating: [], count: J)
                for k in stride(from: J - 1, through: last.j, by: -1) {
                    var sum = [Double](repeating: lOpen(J - 1 - k), count: 2 * n)  // the last real stop
                    for jj in (k + 1)..<max(J, k + 1) {
                        let b = backward(lb[jj], logw[k * J + jj])
                        for s in 0..<(2 * n) { sum[s] = logAddExp(sum[s], b[s]) }
                    }
                    lb[k] = sum
                }
                let post = zip(la[last.j], lb[last.j]).map { $0 + $1 }
                let z = logSumExp(post)
                let smooth = post.map { exp($0 - z) }
                var lzD = [0.0, 0.0], wDir = [0.0, 0.0]
                for d in 0..<2 {
                    lzD[d] = logSumExp((0..<J).map { k in logSumExp((0..<n).map { la[k][2 * $0 + d] }) + lOpen(J - 1 - k) })
                    var num = 0.0, den = 0.0, mean = 0.0
                    for a in 0..<n { num += smooth[2 * a + d] * last.L[2 * a + d]; den += smooth[2 * a + d]; mean += last.L[2 * a + d] }
                    wDir[d] = den > 0 ? num / den : mean / Double(n)
                }
                let zD = logSumExp(lzD)
                let wBar = exp(lzD[0] - zD) * wDir[0] + exp(lzD[1] - zD) * wDir[1]
                if wBar > 0 { rDir = wDir.map { $0 / wBar } }
            }
        }

        // the most likely explanation (Viterbi), per direction: the last real stop is j',
        // the ones after it false
        var vm = [[Double]]()
        var back = [[(k: Int, a: Int)]]()  // [j][b * 2 + d]
        for jj in 0..<J {
            var best = [Double](repeating: lOpen(jj) + lReal - log(Double(2 * n)), count: 2 * n)
            var from = [(k: Int, a: Int)](repeating: (-1, -1), count: 2 * n)
            for k in 0..<jj {
                let w = logw[k * J + jj]
                for b in 0..<n { for d in 0..<2 {
                    var top = -Double.infinity, arg = -1
                    for a in (d == 0 ? 0..<b : (b + 1)..<n) {
                        let x = vm[k][2 * a + d] + w[a * n + b]
                        if x > top { (top, arg) = (x, a) }
                    }
                    if arg >= 0, top > best[2 * b + d] { best[2 * b + d] = top; from[2 * b + d] = (k, arg) }
                } }
            }
            vm.append(best)
            back.append(from)
        }
        let lz = logSumExp((0..<J).map { lreal[$0] + lOpen(J - 1 - $0) })
        let lTotal = logAddExp(lz, lOpen(J))
        var pDir = [0.0, 0.0]
        var ends = [(j: Int, b: Int)](repeating: (0, 0), count: 2)
        for d in 0..<2 {
            var top = -Double.infinity
            for jj in 0..<J {
                var m = -Double.infinity, arg = 0
                for b in 0..<n where vm[jj][2 * b + d] > m { (m, arg) = (vm[jj][2 * b + d], b) }
                if m + lOpen(J - 1 - jj) > top { top = m + lOpen(J - 1 - jj); ends[d] = (jj, arg) }
            }
            pDir[d] = top.isFinite ? exp(top - lTotal) * rDir[d] : 0
        }
        path = [Int](repeating: -1, count: J)
        pathDirection = nil
        let d = pDir[0] >= pDir[1] ? 0 : 1
        if pDir[d] > exp(lOpen(J) - lTotal) {
            pathDirection = d
            var (jj, b) = ends[d]
            while jj >= 0 {
                path[jj] = b
                (jj, b) = back[jj][2 * b + d]
            }
        }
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
