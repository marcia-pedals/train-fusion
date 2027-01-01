import Foundation
import simd

/// 1 Hz Rao-Blackwellized particle-filter localiser (model/pf.py, `OnlinePF` + `_PFCloud`).
///
/// Tracks continuous track position `u_train`, car offset inside the 7-car consist
/// `delta_p in [-85, +85] m`, leg odometry scale `scale_p`, and Rao-Blackwellized GTFS
/// stop-pattern weights `log_w_pat[C, K, M]` across surviving `(station, direction)` clusters.
/// Coupled bidirectionally at 1 Hz with Layer 1's forward HMM (`Engine.swift`), with
/// coarse-to-fine curvature-smoothed yaw emissions, bounded 1 Hz compass heading, exact
/// deterministic stop expansion, and 1-leg causal stop-time rewind.
final class OnlinePF {
    struct Summary {
        var stations: [Belief.Station]
        var patternP: [Double]
        var place: Belief.Place?
        var pReal: Double?
        var pathNames: [String?]
        var pathDirection: Int?
        var sMean: Double?
        var sSd: Double?
        // where the train is, among the stations (for the stop widget): P(within STATION_TOL_M of
        // one it calls at), P(within STATION_CHIME_MAX_M of any), and the likeliest of those
        var served = 0.0
        var near = 0.0
        var nearest: (station: String, southbound: Bool, p: Double)?
        var deltaMean: Double?
        var deltaSd: Double?
        var deltaHist: [Double]  // over the train from its north end to its south end, whichever way it runs
    }

    struct Snapshot {
        var cloud: PFCloud
        var rng: PFRng
        var inDoorCycle: Bool
        var standSCnt: Int
        var hadDoorThisStand: Bool
    }

    static let deltaBins = 35  // 7 cars x 5 bins/car across [-DELTA_MAX_M, +DELTA_MAX_M]

    let patterns: [StopPattern]
    private let model: Model
    private let c: Model.PF
    private let pyramid: CurvaturePyramid
    private let tbl: TrackTables
    private let useYaw: Bool
    private let useGyroYaw: Bool
    private let useHeading: Bool
    private let yawFeedback: Bool
    private let openChimeSt: Int
    private let closeChimeSt: Int
    private let door: [Int]
    private let stateToVGrid: [Int]
    private let vGrid: [Double]

    private var cloud: PFCloud
    private var rng: PFRng
    var inDoorCycle = false
    var standSCnt = 0
    var hadDoorThisStand = false
    var tChime0: Int?
    private(set) var tStart: Int?
    private(set) var tStops: [Int] = []

    var active: Bool { cloud.active }

    init(model: Model, patterns given: [StopPattern]? = nil,
         useYaw: Bool = true, useGyroYaw: Bool = true, useHeading: Bool = true,
         yawFeedback: Bool = true, scaleSd: Double? = nil, seed: UInt64 = 0) {
        self.model = model
        self.c = model.pf
        self.useYaw = useYaw
        self.useGyroYaw = useGyroYaw
        self.useHeading = useHeading
        self.yawFeedback = yawFeedback
        let pats = given ?? StopPattern.unknownOnly(stations: model.track.stations.count, pSkip: model.stations["P_SKIP"]!)
        self.patterns = pats
        self.pyramid = CurvaturePyramid(track: model.track, levels: c.sigma_levels_m)
        self.tbl = TrackTables(track: model.track, patterns: pats, pf: c)
        self.openChimeSt = model.open_chime_state
        self.closeChimeSt = model.close_chime_state
        self.door = [model.open_chime_state, model.open_state, model.close_chime_state]
        var vg = [Double](repeating: 0, count: 1 + model.n_v)
        for j in 0..<model.n_v { vg[1 + j] = Double(j + 1) * model.dv }
        self.vGrid = vg
        var s2v = [Int](repeating: 0, count: model.n)
        for r in 0..<model.n_r {
            for j in 0..<model.n_v { s2v[model.n_stopped + r * model.n_v + j] = 1 + j }
        }
        self.stateToVGrid = s2v
        self.cloud = PFCloud(pf: c, tbl: tbl, pyramid: pyramid, scaleSd: scaleSd ?? c.SCALE_SD)
        self.rng = PFRng(seed: seed)
    }

    func snapshot() -> Snapshot {
        Snapshot(cloud: cloud, rng: rng, inDoorCycle: inDoorCycle,
                 standSCnt: standSCnt, hadDoorThisStand: hadDoorThisStand)
    }

    func restore(_ snap: Snapshot, restoreRng: Bool) {
        cloud = snap.cloud
        if restoreRng { rng = snap.rng }
        inDoorCycle = snap.inDoorCycle
        standSCnt = snap.standSCnt
        hadDoorThisStand = snap.hadDoorThisStand
    }

    /// Initialize stop-trigger state at frame 0; activate particles if boarding starts at t = 0.
    @discardableResult
    func observeFrame0(_ al0: [Double], recordStops: Bool = true) -> Bool {
        let pDoor0 = door.reduce(0.0) { $0 + al0[$1] }
        inDoorCycle = pDoor0 > 0.5
        standSCnt = 0
        hadDoorThisStand = inDoorCycle
        cloud.active = false
        if let t0 = tChime0, t0 == 0, pDoor0 > 0.5 {
            cloud.initClusters(rng: &rng)
            if recordStops {
                tStart = 0
                tStops.append(0)
            }
            return true
        }
        return false
    }

    /// Activate particles once the first confirmed boarding door chime is reached.
    @discardableResult
    func maybeActivate(_ tIdx: Int, _ alPost: [Double], recordStops: Bool = true) -> Bool {
        guard !cloud.active, let t0 = tChime0, tIdx >= t0 else { return false }
        let pDoor = door.reduce(0.0) { $0 + alPost[$1] }
        if pDoor > 0.5 {
            inDoorCycle = true
            hadDoorThisStand = true
            cloud.initClusters(rng: &rng)
            if recordStops {
                tStart = tIdx
                tStops.append(tIdx)
            }
            return true
        }
        return false
    }

    /// Strictly causal resting gyro yaw rate (rad/s, positive = left turn) for step
    /// `tStep -> tStep + 1` (model/pf.py, `causal_yaw_rate`).
    func causalGyroYaw(prev2: AlongSecond?, prev: AlongSecond, cur: AlongSecond) -> Double? {
        guard useYaw, useGyroYaw, let prev2 else { return nil }
        guard cur.liveOK, prev.liveOK, cur.phone == 0, prev.phone == 0, prev2.phone == 0 else { return nil }
        guard turnBetween(prev.liveQ, cur.liveQ) < 0.08 else { return nil }
        var dq = quatMul(cur.liveQ, quatConj(prev.liveQ))
        if dq.w < 0 { dq = -dq }
        let axis = SIMD3(dq.x, dq.y, dq.z)
        let vn = simd_length(axis)
        let scale = vn > 1e-12 ? 2 * atan2(vn, dq.w) / vn : 2.0
        let rotvec = axis * scale
        let accMid = 0.5 * (prev.acc + cur.acc)
        let upMid = -accMid / max(simd_length(accMid), 1e-9)
        return simd_dot(rotvec, upMid)
    }

    /// Advance the particle cloud for step `tStep -> tStep + 1`.
    /// Returns `(alPost, yawFeedbackSpeedFactor)` where `yawFeedbackSpeedFactor` (length `1 + n_v`)
    /// is non-nil when locked-cluster yaw->speed feedback modified `alStep`.
    func stepCloud(
        vPrev: Double,
        alStep: [Double],
        handledNext: Bool,
        gyroYawNext: Double?,
        ycObsNum: Double?,
        headingDeg: Double?,
        doDoorSnap: Bool,
        doSilentSnap: Bool,
        doYawFb: Bool,
        doResample: Bool = true,
        appendPath: Bool = true
    ) -> (alpha: [Double], yawFactorV: [Double]?) {
        let nSt = model.n_stopped
        let v = model.v
        var vCur = 0.0, v2 = 0.0, pMovCur = 0.0
        for k in 0..<alStep.count {
            let ak = alStep[k]
            vCur += ak * v[k]
            v2 += ak * v[k] * v[k]
            if k >= nSt { pMovCur += ak }
        }
        let vCurSd = max(v2 - vCur * vCur, 0).squareRoot()

        cloud.propagate(vPrev: vPrev, vCur: vCur, vCurSd: vCurSd, pMov: pMovCur, handled: handledNext, rng: &rng)

        var yObs: Double?
        var ySd = 0.0
        var yWt = c.YAW_WEIGHT
        var isCross = false
        if useYaw {
            if let gy = gyroYawNext, gy.isFinite {
                (yObs, ySd, yWt, isCross) = (gy, c.YAW_SD, c.YAW_WEIGHT, false)
            } else if let yc = ycObsNum, yc.isFinite, vCur > c.MIN_YAW_CROSS_V {
                (yObs, ySd, yWt, isCross) = (yc / vCur, c.YAW_CROSS_SD, c.YAW_CROSS_WEIGHT, true)
            }
        }

        var alOut = alStep
        var facVOut: [Double]? = nil
        if let y = yObs {
            if let facV = cloud.scoreYaw(
                yObs: y, ySd: ySd, yWt: yWt, vCur: vCur,
                alStep: alStep, nSt: nSt, nV: model.n_v, nR: model.n_r,
                vGrid: vGrid, isCross: isCross, doYawFb: doYawFb
            ) {
                var aPost = [Double](repeating: 0, count: alStep.count)
                var sPost = 0.0
                for k in 0..<alStep.count {
                    let x = alStep[k] * facV[stateToVGrid[k]]
                    aPost[k] = x
                    sPost += x
                }
                if sPost > 0 {
                    let inv = 1.0 / sPost
                    for k in 0..<aPost.count { aPost[k] *= inv }
                    alOut = aPost
                    facVOut = facV
                }
            }
        }

        if useHeading, let h = headingDeg, h.isFinite {
            cloud.scoreHeading(hObs: h)
        }

        if doDoorSnap {
            cloud.expandStop(isChime: true, onlineSilent: false, appendPath: appendPath, rng: &rng)
        } else if doSilentSnap {
            cloud.expandStop(isChime: false, onlineSilent: true, appendPath: appendPath, rng: &rng)
        }

        cloud.scorePassingAndTerminus()
        cloud.normalizeAndResample(doResample: doResample, allowResize: true, rng: &rng)
        return (alOut, facVOut)
    }

    /// Update door-cycle / silent-stop triggers and step the cloud when active.
    func advance(
        tStep: Int,
        vPrev: Double,
        alStep: [Double],
        handledNext: Bool,
        gyroYawNext: Double?,
        ycObsNum: Double?,
        headingDeg: Double?,
        doYawFb: Bool? = nil,
        doResample: Bool = true,
        recordStops: Bool = true
    ) -> (alpha: [Double], hadMovedDoor: Bool, yawFactorV: [Double]?) {
        guard cloud.active else { return (alStep, false, nil) }

        let pCh = alStep[openChimeSt] + alStep[closeChimeSt]
        let doorRising = !inDoorCycle && pCh > 0.5
        if pCh > 0.5 {
            inDoorCycle = true
            hadDoorThisStand = true
        } else if door.reduce(0.0, { $0 + alStep[$1] }) < 0.2 {
            inDoorCycle = false
        }

        var pMov = 0.0
        for k in model.n_stopped..<alStep.count { pMov += alStep[k] }
        if pMov < 0.5 {
            standSCnt += 1
        } else {
            standSCnt = 0
            hadDoorThisStand = false
        }
        let doSilent = standSCnt == Int(c.SILENT_STOP_MIN_S) && !hadDoorThisStand

        let moved = cloud.hasMovedMinLeg()
        let hadMovedDoor = doorRising && moved
        if recordStops && (doorRising || doSilent) && moved {
            tStops.append(tStep + 1)
        }

        let res = stepCloud(
            vPrev: vPrev, alStep: alStep, handledNext: handledNext,
            gyroYawNext: gyroYawNext, ycObsNum: ycObsNum, headingDeg: headingDeg,
            doDoorSnap: doorRising, doSilentSnap: doSilent,
            doYawFb: doYawFb ?? yawFeedback,
            doResample: doResample,
            appendPath: recordStops
        )
        return (res.alpha, hadMovedDoor, res.yawFactorV)
    }

    /// Current 1 Hz marginal beliefs for UI, replay dump, and trip/place display.
    func summary(topK: Int = 5) -> Summary {
        guard cloud.active else {
            return Summary(
                stations: [], patternP: tbl.patPriors, place: nil, pReal: nil,
                pathNames: [], pathDirection: nil,
                sMean: nil, sSd: nil, deltaMean: nil, deltaSd: nil, deltaHist: []
            )
        }
        let C = cloud.C, K = cloud.K, M = tbl.M, nSt = tbl.nSt
        let lseSw = logSumExp(cloud.seqLogW)
        var sp = [Double](repeating: 0, count: C)
        var spSum = 0.0
        var bestC = 0
        for ci in 0..<C {
            sp[ci] = exp(cloud.seqLogW[ci] - lseSw)
            spSum += sp[ci]
            if sp[ci] > sp[bestC] { bestC = ci }
        }
        if spSum > 0 { for ci in 0..<C { sp[ci] /= spSum } }

        var nowGrid = [Double](repeating: 0, count: 2 * nSt)
        var distGrid = [Double](repeating: 0, count: 2 * nSt)
        var pp = [Double](repeating: 0, count: M)
        var sMean = 0.0, dMean = 0.0
        var deltaHist = [Double](repeating: 0, count: Self.deltaBins)
        let dMax = c.DELTA_MAX_M
        let inv2Max = 1.0 / (2.0 * dMax)

        let (servedTol, nearTol) = (model.stop_events.constants.STATION_TOL_M, model.stop_events.constants.STATION_CHIME_MAX_M)
        var served = 0.0
        var nearGrid = [Double](repeating: 0, count: 2 * nSt)

        // First pass: marginals & means
        var wCk = [Double](repeating: 0, count: C * K)
        for ci in 0..<C {
            let d = cloud.seqD[ci]
            let o = cloud.visOrd[ci]
            let st = tbl.stOf[d][o]
            let key = 2 * st + d
            nowGrid[key] += sp[ci]
            let uStandC = tbl.uStand[d][o]
            let sign = d == 0 ? 1.0 : -1.0
            var uMeanC = 0.0
            let stands = tbl.uStand[d]
            for ki in 0..<K {
                let idx = ci * K + ki
                let wRel = exp(cloud.logWRel[idx])
                let w = sp[ci] * wRel
                wCk[idx] = w
                let u = cloud.uTrain[idx]
                let del = cloud.deltaP[idx]
                uMeanC += wRel * u
                sMean += w * (sign * u)
                dMean += w * del
                let b = min(max(Int((sign * del + dMax) * inv2Max * Double(Self.deltaBins)), 0), Self.deltaBins - 1)
                deltaHist[b] += w
                let pBase = idx * M
                for m in 0..<M { pp[m] += w * exp(cloud.logWPat[pBase + m]) }
                let at = stands.indices.min { abs(stands[$0] - u) < abs(stands[$1] - u) }!, off = abs(stands[at] - u)
                if off <= nearTol { nearGrid[2 * tbl.stOf[d][at] + d] += w }
                if off <= servedTol {
                    for m in 0..<M where tbl.patServesOrd[m][at] { served += w * exp(cloud.logWPat[pBase + m]) }
                }
            }
            distGrid[key] += sp[ci] * max(uMeanC - uStandC, 0)
        }
        // Normalize per-(station, dir) distance since last stop
        for i in 0..<(2 * nSt) where nowGrid[i] > 0 { distGrid[i] /= nowGrid[i] }

        // Second pass: variances
        var sVar = 0.0, dVar = 0.0
        for ci in 0..<C {
            let sign = cloud.seqD[ci] == 0 ? 1.0 : -1.0
            for ki in 0..<K {
                let idx = ci * K + ki
                let w = wCk[idx]
                let ds = sign * cloud.uTrain[idx] - sMean
                let dd = cloud.deltaP[idx] - dMean
                sVar += w * ds * ds
                dVar += w * dd * dd
            }
        }
        let ppSum = pp.reduce(0, +)
        let patternP = ppSum > 0 ? pp.map { $0 / ppSum } : tbl.patPriors
        let hSum = deltaHist.reduce(0, +)
        if hSum > 0 { for i in 0..<deltaHist.count { deltaHist[i] /= hSum } }

        let ranked = nowGrid.indices.sorted { nowGrid[$0] > nowGrid[$1] }
        let topStations = ranked.filter { nowGrid[$0] > 0.005 }.prefix(topK).map {
            Belief.Station(name: model.track.stations[$0 / 2], southbound: $0 % 2 == 0, p: nowGrid[$0])
        }

        // Place from top (station, direction) and PF's mean distance past it
        var place: Belief.Place? = nil
        if ranked.count >= 2, nowGrid[ranked[0]] > 0.2 {
            let best = ranked[0], second = ranked[1]
            let seg = segment(best / 2, best % 2, distGrid[best])
            var alt: String? = nil
            if nowGrid[second] > 0.15 {
                let s2 = segment(second / 2, second % 2, distGrid[second])
                alt = model.track.stations[s2.last] + (s2.next.map { " → " + model.track.stations[$0] } ?? "")
            }
            let span = seg.to.map { seg.from + $0 } ?? 1
            place = Belief.Place(
                last: model.track.stations[seg.last], next: seg.next.map { model.track.stations[$0] },
                southbound: best % 2 == 0, confidence: nowGrid[best],
                progress: seg.next == nil ? 0 : min(max(seg.from / max(span, 1), 0), 1),
                metresFromLast: seg.from, metresToNext: seg.to, alternative: alt
            )
        }

        let bestPath = cloud.bestPath[bestC]
        let pathNames = bestPath.map { $0 >= 0 ? model.track.stations[$0] : nil }
        let pathDir: Int? = bestPath.contains { $0 >= 0 } ? cloud.seqD[bestC] : nil

        return Summary(
            stations: topStations, patternP: patternP, place: place, pReal: cloud.lastPReal,
            pathNames: pathNames, pathDirection: pathDir,
            sMean: sMean, sSd: max(sVar, 0).squareRoot(),
            served: served, near: nearGrid.reduce(0, +),
            nearest: nearGrid.indices.max { nearGrid[$0] < nearGrid[$1] }.flatMap {
                nearGrid[$0] > 0 ? (model.track.stations[$0 / 2], $0 % 2 == 0, nearGrid[$0]) : nil
            },
            deltaMean: dMean, deltaSd: max(dVar, 0).squareRoot(), deltaHist: deltaHist
        )
    }

    private func segment(_ a: Int, _ dir: Int, _ d: Double) -> (last: Int, next: Int?, from: Double, to: Double?) {
        let step = dir == 0 ? 1 : -1
        let at = model.track.stationM(southbound: dir == 0)
        let here = at[a] + Double(step) * d
        var nxt = a + step
        while nxt >= 0, nxt < tbl.nSt, Double(step) * (at[nxt] - here) < -300 { nxt += step }
        guard nxt >= 0, nxt < tbl.nSt else { return (a, nil, abs(here - at[a]), nil) }
        return (nxt - step, nxt, abs(here - at[nxt - step]), max(abs(at[nxt] - here), 0))
    }

    /// Track position (metres along the travel direction's profile, increasing southwards)
    /// for each second in `dist`, anchored to every real stop in the MAP path.
    func positions(stopTimes: [Int], dist: [Double]) -> [Double]? {
        guard cloud.active, !dist.isEmpty else { return nil }
        var bestC = 0
        for ci in 1..<cloud.C where cloud.seqLogW[ci] > cloud.seqLogW[bestC] { bestC = ci }
        let path = cloud.bestPath[bestC]
        guard path.contains(where: { $0 >= 0 }) else { return nil }
        let dir = cloud.seqD[bestC]
        let step: Double = dir == 0 ? 1 : -1
        let at = model.track.stationM(southbound: dir == 0)
        guard let loS = at.first, let hiS = at.last else { return nil }
        var anchors: [(t: Int, s: Double, d: Double)] = []
        for k in 0..<min(path.count, stopTimes.count) where path[k] >= 0 {
            let t = stopTimes[k]
            if t >= 0, t < dist.count { anchors.append((t, at[path[k]], dist[t])) }
        }
        guard !anchors.isEmpty else { return nil }
        var out = [Double](repeating: 0, count: dist.count)
        var j = 0
        for t in 0..<dist.count {
            while j + 1 < anchors.count, t >= anchors[j + 1].t { j += 1 }
            let pos: Double
            if t <= anchors[0].t {
                pos = anchors[0].s - step * (anchors[0].d - dist[t])
            } else if j + 1 >= anchors.count {
                pos = anchors[j].s + step * (dist[t] - anchors[j].d)
            } else {
                let a = anchors[j], b = anchors[j + 1]
                let span = b.d - a.d
                let frac = span > 0 ? (dist[t] - a.d) / span : 0
                pos = a.s + (b.s - a.s) * frac
            }
            out[t] = min(max(pos, loS), hiS)
        }
        return out
    }
}

// MARK: - Curvature pyramid & track tables

/// Precomputed Gaussian-smoothed curvature (mean, std) at multiple spatial scales
/// plus track compass heading for SOUTH (dir 0) and NORTH (dir 1) tracks.
private final class CurvaturePyramid {
    let levels: [Double]
    let invStep: [Double]
    let nS: [Int]
    let kMean: [[[Double]]]  // [dir][level][i]
    let kStd: [[[Double]]]   // [dir][level][i]
    let hSin: [[Double]]     // [dir][i]
    let hCos: [[Double]]     // [dir][i]

    init(track: Model.Track, levels: [Double]) {
        self.levels = levels
        var invS: [Double] = [], ns: [Int] = []
        var kmAll: [[[Double]]] = [], ksAll: [[[Double]]] = []
        var hsAll: [[Double]] = [], hcAll: [[Double]] = []
        for (d, (idx, dir)) in [(track.south, 1.0), (track.north, -1.0)].enumerated() {
            _ = d
            let prof = track.profiles[idx]
            let step = prof.step
            let n = prof.curvature.count
            invS.append(1.0 / step)
            ns.append(n)
            var hs = [Double](repeating: 0, count: n), hc = hs
            var curv = hs, curv2 = hs
            for i in 0..<n {
                let rad = (prof.heading_south[i] + (dir > 0 ? 0.0 : 180.0)) * .pi / 180.0
                hs[i] = sin(rad)
                hc[i] = cos(rad)
                let c = dir * prof.curvature[i]
                curv[i] = c
                curv2[i] = c * c
            }
            hsAll.append(hs)
            hcAll.append(hc)
            var kmDir: [[Double]] = [], ksDir: [[Double]] = []
            for sigM in levels {
                if sigM <= 0 {
                    kmDir.append(curv)
                    ksDir.append([Double](repeating: 0, count: n))
                } else {
                    let sigPx = sigM / step
                    let m = Self.gaussianFilter1d(curv, sigma: sigPx)
                    let m2 = Self.gaussianFilter1d(curv2, sigma: sigPx)
                    var s = [Double](repeating: 0, count: n)
                    for i in 0..<n { s[i] = max(m2[i] - m[i] * m[i], 0).squareRoot() }
                    kmDir.append(m)
                    ksDir.append(s)
                }
            }
            kmAll.append(kmDir)
            ksAll.append(ksDir)
        }
        (invStep, nS, kMean, kStd, hSin, hCos) = (invS, ns, kmAll, ksAll, hsAll, hcAll)
    }

    private static func gaussianFilter1d(_ x: [Double], sigma: Double) -> [Double] {
        let radius = Int(4.0 * sigma + 0.5)
        var kernel = [Double](repeating: 0, count: 2 * radius + 1)
        var sum = 0.0
        let inv2s2 = -0.5 / (sigma * sigma)
        for k in -radius...radius {
            let w = exp(Double(k * k) * inv2s2)
            kernel[k + radius] = w
            sum += w
        }
        for i in 0..<kernel.count { kernel[i] /= sum }
        let n = x.count
        var out = [Double](repeating: 0, count: n)
        for i in 0..<n {
            var acc = 0.0
            for k in -radius...radius {
                let j = min(max(i + k, 0), n - 1)
                acc += x[j] * kernel[k + radius]
            }
            out[i] = acc
        }
        return out
    }

    func headingDeg(dir d: Int, sM: Double) -> Double {
        let nMax = nS[d] - 1
        let u = min(max(sM * invStep[d], 0.0), Double(nMax))
        let i0 = min(Int(u), nMax - 1)
        let f = u - Double(i0)
        let hs = hSin[d], hc = hCos[d]
        let deg = atan2(hs[i0] + f * (hs[i0 + 1] - hs[i0]),
                        hc[i0] + f * (hc[i0 + 1] - hc[i0])) * 180.0 / .pi
        return deg < 0 ? deg + 360.0 : deg
    }

    func query(dir d: Int, sM: Double, sigmaM: Double) -> (km: Double, ks: Double) {
        let nLv = levels.count
        let sigC = min(max(sigmaM, levels[0]), levels[nLv - 1])
        var liHi = 1
        while liHi < nLv - 1, levels[liHi] <= sigC { liHi += 1 }
        let liLo = liHi - 1
        let wHi = (sigC - levels[liLo]) / max(levels[liHi] - levels[liLo], 1e-9)
        let wLo = 1.0 - wHi

        let nMax = nS[d] - 1
        let u = min(max(sM * invStep[d], 0.0), Double(nMax))
        let i0 = min(Int(u), nMax - 1)
        let i1 = i0 + 1
        let f = u - Double(i0)
        let f1 = 1.0 - f
        let kmLo = kMean[d][liLo], kmHi = kMean[d][liHi]
        let ksLo = kStd[d][liLo], ksHi = kStd[d][liHi]
        let km = wLo * (f1 * kmLo[i0] + f * kmLo[i1]) + wHi * (f1 * kmHi[i0] + f * kmHi[i1])
        let ks = wLo * (f1 * ksLo[i0] + f * ksLo[i1]) + wHi * (f1 * ksHi[i0] + f * ksHi[i1])
        return (km, ks)
    }
}

/// Precomputed station ordering and GTFS stop-pattern skip tables.
private final class TrackTables {
    let nSt: Int
    let M: Int
    let pats: [StopPattern]
    let uStand: [[Double]]      // [2][nSt]
    let stOf: [[Int]]           // [2][nSt]
    let ordOf: [[Int]]          // [2][nSt]
    let patDir: [Int]           // [M]
    let patPriors: [Double]     // [M]
    let patServesOrd: [[Bool]]  // [M][nSt]
    let patLastOrd: [Int]       // [M]
    let perOrdSkip: [[Double]]  // [M][nSt]
    let cumSkip: [[Double]]     // [M][nSt]
    let csOm1: [[Double]]       // [M][nSt]
    let unservedPen: [[Double]] // [M][nSt]
    let logLAvg: Double

    init(track: Model.Track, patterns: [StopPattern], pf: Model.PF) {
        let n = track.stations.count
        nSt = n
        pats = patterns
        M = patterns.count
        let south = track.profiles[track.south].station_s
        let north = track.profiles[track.north].station_s
        uStand = [south, (0..<n).map { -north[n - 1 - $0] }]
        stOf = [Array(0..<n), Array((0..<n).reversed())]
        ordOf = [Array(0..<n), Array((0..<n).reversed())]
        patDir = patterns.map(\.direction)
        let pSum = patterns.reduce(0.0) { $0 + $1.prior }
        patPriors = patterns.map { $0.prior / pSum }

        var serves = [[Bool]](repeating: [Bool](repeating: false, count: n), count: M)
        var lastOrd = [Int](repeating: 0, count: M)
        var perSkip = [[Double]](repeating: [Double](repeating: 0, count: n), count: M)
        var cum = perSkip, cs1 = perSkip, unserved = perSkip
        let logUnserved = log(pf.P_UNSERVED_STOP)

        for (mi, pat) in patterns.enumerated() {
            let d = pat.direction
            var mx = 0
            for st in pat.stops {
                let o = ordOf[d][st]
                serves[mi][o] = true
                if o > mx { mx = o }
            }
            lastOrd[mi] = mx
            var ps = pat.pSkip
            if !pat.isUnknown { ps = min(ps, pf.PF_P_SKIP_KNOWN) }
            let logPs = ps > 0 ? log(ps) : -1e9
            var acc = 0.0
            for o in 0..<n {
                let sp = serves[mi][o] ? logPs : 0.0
                perSkip[mi][o] = sp
                acc += sp
                cum[mi][o] = acc
                unserved[mi][o] = serves[mi][o] ? 0.0 : logUnserved
            }
            for o in 0..<n { cs1[mi][o] = cum[mi][max(o - 1, 0)] }
        }
        (patServesOrd, patLastOrd, perOrdSkip, cumSkip, csOm1, unservedPen) = (serves, lastOrd, perSkip, cum, cs1, unserved)
        let lineLen = south.last! - south.first!
        logLAvg = log(lineLen / Double(max(n - 1, 1)))
    }
}

// MARK: - Cluster-particle cloud

/// `[C, K]` Rao-Blackwellized cluster-particle cloud (model/pf.py, `_PFCloud`).
/// Value semantics (copy-on-write arrays) make snapshot/restore a single assignment.
struct PFCloud {
    private let c: Model.PF
    private let tbl: TrackTables
    private let pyr: CurvaturePyramid
    private let scaleSd: Double
    private let scalePhi: Double
    private let scaleInnov: Double
    private let logOff: Double
    private let logCoreW: Double
    private let logTailW: Double
    private let logUnexpStop: Double
    private let invS2Pi = 1.0 / (2.0 * Double.pi).squareRoot()
    private let expHeadVsAny: Double

    var active = false
    var C = 0
    var K = 0
    var seqD: [Int] = []
    var visOrd: [Int] = []
    var seqLogW: [Double] = []
    var bestPath: [[Int]] = []
    var uTrain: [Double] = []
    var deltaP: [Double] = []
    var scaleP: [Double] = []
    var passOrd: [Int] = []
    var logWPat: [Double] = []
    var logWRel: [Double] = []
    var hEmaZ2: [Double] = []
    var hCnt: [Double] = []
    var hApplied: [Double] = []
    var lastPReal: Double?

    fileprivate init(pf: Model.PF, tbl: TrackTables, pyramid: CurvaturePyramid, scaleSd: Double) {
        self.c = pf
        self.tbl = tbl
        self.pyr = pyramid
        self.scaleSd = scaleSd
        self.scalePhi = scaleSd > 0 ? exp(-1.0 / pf.SCALE_TAU_S) : 0.0
        self.scaleInnov = scaleSd > 0 ? scaleSd * max(1.0 - scalePhi * scalePhi, 0.0).squareRoot() : 0.0
        self.logOff = log(pf.P_CHIME_OFF_STATION)
        self.logCoreW = log(pf.STOP_CORE_WEIGHT)
        self.logTailW = log1p(-pf.STOP_CORE_WEIGHT)
        self.logUnexpStop = log(pf.P_UNEXPLAINED_STOP)
        self.expHeadVsAny = exp(pf.HEADING_VS_ANY)
    }

    mutating func initClusters(rng: inout PFRng) {
        let nSt = tbl.nSt, M = tbl.M
        var list: [(d: Int, st: Int, o: Int, wc: Double, lwp: [Double])] = []
        for d in 0..<2 {
            for st in 0..<nSt {
                let o = tbl.ordOf[d][st]
                var lwp = [Double](repeating: -.infinity, count: M)
                for mi in 0..<M where tbl.patDir[mi] == d && tbl.patServesOrd[mi][o] {
                    lwp[mi] = log(tbl.patPriors[mi]) - log(Double(tbl.pats[mi].stops.count))
                }
                let wc = logSumExp(lwp)
                guard wc.isFinite else { continue }
                for mi in 0..<M { lwp[mi] -= wc }
                list.append((d, st, o, wc, lwp))
            }
        }
        let C = list.count
        let K = max(1, min(Int(c.K_INIT), Int(c.N_TOTAL) / max(C, 1)))
        self.C = C; self.K = K
        seqD = list.map(\.d)
        visOrd = list.map(\.o)
        bestPath = list.map { [$0.st] }
        let swRaw = list.map(\.wc)
        let lse = logSumExp(swRaw)
        seqLogW = swRaw.map { $0 - lse }

        var deltaGrid = [Double](repeating: 0, count: K)
        if K > 1 {
            let step = 2.0 * c.DELTA_MAX_M / Double(K - 1)
            for k in 0..<K { deltaGrid[k] = -c.DELTA_MAX_M + Double(k) * step }
        }
        var sc0 = [Double](repeating: 1.0, count: K)
        if scaleSd > 0 {
            for k in 0..<K { sc0[k] = min(max(1.0 + rng.gaussian() * scaleSd, 0.9), 1.1) }
        }

        uTrain = [Double](repeating: 0, count: C * K)
        deltaP = [Double](repeating: 0, count: C * K)
        scaleP = [Double](repeating: 1.0, count: C * K)
        passOrd = [Int](repeating: 0, count: C * K)
        logWPat = [Double](repeating: -.infinity, count: C * K * M)
        logWRel = [Double](repeating: -log(Double(K)), count: C * K)
        hEmaZ2 = [Double](repeating: 0, count: C * K)
        hCnt = [Double](repeating: 0, count: C * K)
        hApplied = [Double](repeating: 0, count: C * K)
        for ci in 0..<C {
            let u0 = tbl.uStand[seqD[ci]][visOrd[ci]]
            let o0 = visOrd[ci]
            let lwp0 = list[ci].lwp
            for ki in 0..<K {
                let idx = ci * K + ki
                uTrain[idx] = u0
                deltaP[idx] = deltaGrid[ki]
                scaleP[idx] = sc0[ki]
                passOrd[idx] = o0
                let pBase = idx * M
                for m in 0..<M { logWPat[pBase + m] = lwp0[m] }
            }
        }
        lastPReal = nil
        active = true
    }

    func hasMovedMinLeg() -> Bool {
        guard active else { return false }
        for ci in 0..<C {
            let uVis = tbl.uStand[seqD[ci]][visOrd[ci]]
            let base = ci * K
            for ki in 0..<K where uTrain[base + ki] - uVis > c.MIN_LEG_M { return true }
        }
        return false
    }

    private mutating func reweight(_ dl: [Double]) {
        for ci in 0..<C {
            let base = ci * K
            var mx = -Double.infinity
            for ki in 0..<K {
                let v = logWRel[base + ki] + dl[base + ki]
                if v > mx { mx = v }
            }
            let logInc: Double
            if mx.isFinite {
                var s = 0.0
                for ki in 0..<K { s += exp(logWRel[base + ki] + dl[base + ki] - mx) }
                logInc = mx + log(s)
            } else {
                logInc = -.infinity
            }
            seqLogW[ci] += logInc
            for ki in 0..<K { logWRel[base + ki] = logWRel[base + ki] + dl[base + ki] - logInc }
        }
    }

    mutating func propagate(vPrev: Double, vCur: Double, vCurSd: Double, pMov: Double, handled: Bool, rng: inout PFRng) {
        let dsNom = pMov >= 0.5 ? 0.5 * (vPrev + vCur) : 0.0
        if scaleSd > 0 {
            var scEps = [Double](repeating: 0, count: K)
            for k in 0..<K { scEps[k] = rng.gaussian() * scaleInnov }
            for ci in 0..<C {
                let base = ci * K
                for ki in 0..<K {
                    let s = 1.0 + scalePhi * (scaleP[base + ki] - 1.0) + scEps[ki]
                    scaleP[base + ki] = min(max(s, 0.85), 1.15)
                }
            }
        }
        if dsNom > 0 {
            let posSd = hypot(c.POS_STEP_NOISE_M * dsNom.squareRoot(), c.VSD_POS_FACTOR * vCurSd)
            var posEps = [Double](repeating: 0, count: K)
            for k in 0..<K { posEps[k] = rng.gaussian() * posSd }
            for ci in 0..<C {
                let base = ci * K
                for ki in 0..<K {
                    uTrain[base + ki] += dsNom * scaleP[base + ki] + posEps[ki]
                }
            }
        }
        if handled {
            var walkEps = [Double](repeating: 0, count: K)
            for k in 0..<K { walkEps[k] = rng.gaussian() * c.DELTA_HANDLED_WALK_SD_M }
            for ci in 0..<C {
                let base = ci * K
                for ki in 0..<K {
                    deltaP[base + ki] = min(max(deltaP[base + ki] + walkEps[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                }
            }
        }
    }

    private func yawLogLik(_ yObs: Double, _ pred: Double, _ sdEff: Double, _ weight: Double, _ outTerm: Double) -> Double {
        let r = (yObs - pred) / sdEff
        let core = (1.0 - c.YAW_OUTLIER) * exp(-0.5 * r * r) * (invS2Pi / sdEff)
        return weight * log(core + outTerm)
    }

    mutating func scoreYaw(
        yObs: Double, ySd: Double, yWt: Double, vCur: Double,
        alStep: [Double], nSt: Int, nV: Int, nR: Int, vGrid: [Double],
        isCross: Bool, doYawFb: Bool
    ) -> [Double]? {
        // Active Layer 1 speeds
        var pVPre = [Double](repeating: 0, count: 1 + nV)
        for s in 0..<nSt { pVPre[0] += alStep[s] }
        for r in 0..<nR {
            let off = nSt + r * nV
            for j in 0..<nV { pVPre[1 + j] += alStep[off + j] }
        }
        var actIdx: [Int] = [], vEff: [Double] = [], logPvAct: [Double] = []
        actIdx.reserveCapacity(32); vEff.reserveCapacity(32); logPvAct.reserveCapacity(32)
        for i in 0..<pVPre.count where pVPre[i] > 1e-6 {
            actIdx.append(i)
            let va = vGrid[i]
            vEff.append(isCross ? (va * va) / vCur : va)
            logPvAct.append(log(pVPre[i]))
        }
        let nAct = actIdx.count
        guard nAct > 0 else { return nil }

        let lseSw = logSumExp(seqLogW)
        var topC = 0, topSp = -1.0
        for ci in 0..<C {
            let p = exp(seqLogW[ci] - lseSw)
            if p > topSp { topSp = p; topC = ci }
        }

        let rOut = yObs / c.YAW_OUTLIER_SD
        let outTerm = c.YAW_OUTLIER * exp(-0.5 * rOut * rOut) * (invS2Pi / c.YAW_OUTLIER_SD)
        let spreadScale = c.YAW_SPREAD_SCALE * (c.K_INIT / Double(max(K, 1))).squareRoot()
        let sigMax = pyr.levels.last!

        var dl = [Double](repeating: 0, count: C * K)
        var facV: [Double]? = nil

        for ci in 0..<C {
            let d = seqD[ci]
            let sign = d == 0 ? 1.0 : -1.0
            let base = ci * K
            var sPhone = [Double](repeating: 0, count: K)
            var wRel = [Double](repeating: 0, count: K)
            var meanC = 0.0
            for ki in 0..<K {
                let spk = sign * (uTrain[base + ki] + deltaP[base + ki])
                sPhone[ki] = spk
                let wr = exp(logWRel[base + ki])
                wRel[ki] = wr
                meanC += wr * spk
            }
            var varC = 0.0
            for ki in 0..<K {
                let diff = sPhone[ki] - meanC
                varC += wRel[ki] * diff * diff
            }
            let stdC = max(varC, 0).squareRoot()
            let sigmaC = min(max(spreadScale * stdC, 0.0), sigMax)

            let checkFb = doYawFb && !isCross && ci == topC && topSp > 0.9 && stdC < 100.0
            var absKmSum = 0.0
            var fbBuf = checkFb ? [Double](repeating: 0, count: K * nAct) : []

            for ki in 0..<K {
                let q = pyr.query(dir: d, sM: sPhone[ki], sigmaM: sigmaC)
                let sdI = hypot(ySd, q.ks * vCur)
                if checkFb { absKmSum += wRel[ki] * abs(q.km) }
                var mx = -Double.infinity
                var vals = [Double](repeating: 0, count: nAct)
                for a in 0..<nAct {
                    let ll = yawLogLik(yObs, q.km * vEff[a], sdI, yWt, outTerm)
                    if checkFb { fbBuf[ki * nAct + a] = ll }
                    let v = ll + logPvAct[a]
                    vals[a] = v
                    if v > mx { mx = v }
                }
                var sum = 0.0
                for a in 0..<nAct { sum += exp(vals[a] - mx) }
                dl[base + ki] = mx + log(sum)
            }

            if checkFb && absKmSum > c.YAW_FEEDBACK_MIN_CURV {
                var logLAct = [Double](repeating: 0, count: nAct)
                var maxL = -Double.infinity
                for a in 0..<nAct {
                    var mx = -Double.infinity
                    for ki in 0..<K {
                        let v = fbBuf[ki * nAct + a] + logWRel[base + ki]
                        if v > mx { mx = v }
                    }
                    var sum = 0.0
                    for ki in 0..<K { sum += exp(fbBuf[ki * nAct + a] + logWRel[base + ki] - mx) }
                    let la = mx + log(sum)
                    logLAct[a] = la
                    if la > maxL { maxL = la }
                }
                var fv = [Double](repeating: 0, count: 1 + nV)
                for a in 0..<nAct { fv[actIdx[a]] = exp(logLAct[a] - maxL) }
                facV = fv
            }
        }

        reweight(dl)
        return facV
    }

    mutating func scoreHeading(hObs: Double) {
        var dl = [Double](repeating: 0, count: C * K)
        let invSd = 1.0 / c.HEADING_SD
        let pBad = c.HEADING_P_BAD
        let keep = 1.0 - pBad
        for ci in 0..<C {
            let d = seqD[ci]
            let sign = d == 0 ? 1.0 : -1.0
            let base = ci * K
            for ki in 0..<K {
                let idx = base + ki
                let sPhone = sign * (uTrain[idx] + deltaP[idx])
                let hPred = pyr.headingDeg(dir: d, sM: sPhone)
                var diff = (hObs - hPred + 180.0).truncatingRemainder(dividingBy: 360.0)
                if diff < 0 { diff += 360.0 }
                diff -= 180.0
                let z = diff * invSd
                let z2 = z * z
                let cnt = hCnt[idx] + 1.0
                hCnt[idx] = cnt
                let alphaH = 1.0 / min(cnt, c.HEADING_EMA_MAX_N)
                let ema = (1.0 - alphaH) * hEmaZ2[idx] + alphaH * z2
                hEmaZ2[idx] = ema
                let likeH = exp(-0.5 * ema)
                let lHead = log(keep * likeH * expHeadVsAny + pBad)
                dl[idx] = lHead - hApplied[idx]
                hApplied[idx] = lHead
            }
        }
        reweight(dl)
    }

    mutating func scorePassingAndTerminus() {
        let nSt = tbl.nSt, M = tbl.M
        while true {
            var anyCrossed = false
            var dl = [Double](repeating: 0, count: C * K)
            for ci in 0..<C {
                let d = seqD[ci]
                let base = ci * K
                for ki in 0..<K {
                    let idx = base + ki
                    let nxt = passOrd[idx] + 1
                    if nxt < nSt && uTrain[idx] > tbl.uStand[d][nxt] + c.PASS_MARGIN_M {
                        anyCrossed = true
                        passOrd[idx] = nxt
                        let pBase = idx * M
                        var mx = -Double.infinity
                        var newLwp = [Double](repeating: -.infinity, count: M)
                        for m in 0..<M {
                            let v = logWPat[pBase + m] + tbl.perOrdSkip[m][nxt] + (nxt > tbl.patLastOrd[m] ? -20.0 : 0.0)
                            newLwp[m] = v
                            if v > mx { mx = v }
                        }
                        if mx.isFinite {
                            var s = 0.0
                            for m in 0..<M { s += exp(newLwp[m] - mx) }
                            let lse = mx + log(s)
                            for m in 0..<M { logWPat[pBase + m] = newLwp[m] - lse }
                            dl[idx] = lse
                        } else {
                            dl[idx] = -1e9
                        }
                    }
                }
            }
            if !anyCrossed { break }
            reweight(dl)
        }

        var anyPast = false
        var dlEnd = [Double](repeating: 0, count: C * K)
        for ci in 0..<C {
            let d = seqD[ci]
            let base = ci * K
            for ki in 0..<K {
                let idx = base + ki
                var pastThis = false
                for m in 0..<M where tbl.patDir[m] == d {
                    if uTrain[idx] > tbl.uStand[d][tbl.patLastOrd[m]] + c.TERMINUS_OVERSHOOT_M {
                        pastThis = true
                        break
                    }
                }
                if pastThis {
                    anyPast = true
                    let pBase = idx * M
                    var mx = -Double.infinity
                    var newLwp = [Double](repeating: -.infinity, count: M)
                    for m in 0..<M {
                        let pen = (tbl.patDir[m] == d && uTrain[idx] > tbl.uStand[d][tbl.patLastOrd[m]] + c.TERMINUS_OVERSHOOT_M) ? -0.5 : 0.0
                        let v = logWPat[pBase + m] + pen
                        newLwp[m] = v
                        if v > mx { mx = v }
                    }
                    if mx.isFinite {
                        var s = 0.0
                        for m in 0..<M { s += exp(newLwp[m] - mx) }
                        let lse = mx + log(s)
                        for m in 0..<M { logWPat[pBase + m] = newLwp[m] - lse }
                        dlEnd[idx] = lse
                    } else {
                        dlEnd[idx] = -1e9
                    }
                }
            }
        }
        if anyPast { reweight(dlEnd) }
    }

    private func stopMatchLogLik(_ errM: Double, _ legM: Double) -> Double {
        let sd = max(c.STOP_CORE_MIN_SD_M, c.STOP_CORE_REL_SD * legM)
        let b = max(c.STOP_TAIL_MIN_B_M, c.STOP_TAIL_REL_B * legM)
        let z = errM / sd
        let core = logCoreW - 0.5 * z * z - log(sd * (2.0 * Double.pi).squareRoot())
        let tail = logTailW - abs(errM) / b - log(2.0 * b)
        let lr = logAddExp(core, tail) + tbl.logLAvg
        return logAddExp(lr, logUnexpStop)
    }

    mutating func expandStop(isChime: Bool, onlineSilent: Bool, appendPath: Bool, rng: inout PFRng) {
        guard hasMovedMinLeg() else { return }
        let nSt = tbl.nSt, M = tbl.M, nOpts = nSt + 1
        // llOpts: [C * K * nOpts], candPatDelta: [C * K * M * nSt] (computed on the fly in gather)
        var llOpts = [Double](repeating: -.infinity, count: C * K * nOpts)
        var logInc = [Double](repeating: -.infinity, count: C * nOpts)
        var candSw = [Double](repeating: -.infinity, count: C * nOpts)
        var maxSw = -Double.infinity

        let logPSilent = log(c.P_SILENT_STOP)
        let log1mPSilent = log1p(-c.P_SILENT_STOP)

        for ci in 0..<C {
            let d = seqD[ci]
            let vo = visOrd[ci]
            let uVis = tbl.uStand[d][vo]
            let base = ci * K
            for ki in 0..<K {
                let idx = base + ki
                let u = uTrain[idx]
                let moved = (u - uVis) > c.MIN_LEG_M
                let oBase = idx * nOpts
                let pBase = idx * M
                let po = passOrd[idx]
                if !moved {
                    llOpts[oBase + nSt] = 0.0
                    continue
                }
                var anyNear = false
                for o in (vo + 1)..<nSt {
                    let uSt = tbl.uStand[d][o]
                    let err = u - uSt
                    if onlineSilent {
                        guard abs(err) <= c.SILENT_STOP_TOL_M && po < o else { continue }
                        anyNear = true
                    } else if !isChime {
                        guard po < o else { continue }
                    }
                    // ll_pat = lse_m(logWPat[idx, m] + delta_skip + unserved_pen)
                    var mxP = -Double.infinity
                    var tmpP = [Double](repeating: -.infinity, count: M)
                    for m in 0..<M {
                        var ds = tbl.csOm1[m][o] - tbl.cumSkip[m][po]
                        if !isChime && ds > 0 { ds = 0 }
                        let v = logWPat[pBase + m] + ds + tbl.unservedPen[m][o]
                        tmpP[m] = v
                        if v > mxP { mxP = v }
                    }
                    let llPat: Double
                    if mxP.isFinite {
                        var s = 0.0
                        for m in 0..<M { s += exp(tmpP[m] - mxP) }
                        llPat = mxP + log(s)
                    } else {
                        llPat = -.infinity
                    }
                    if onlineSilent {
                        llOpts[oBase + o] = logPSilent + llPat
                    } else {
                        let legM = max(uSt - uVis, 100.0)
                        llOpts[oBase + o] = stopMatchLogLik(err, legM) + llPat
                    }
                }
                if onlineSilent {
                    llOpts[oBase + nSt] = anyNear ? log1mPSilent : 0.0
                } else {
                    llOpts[oBase + nSt] = logOff
                }
            }

            // logInc[ci, opt] = lse_k(logWRel[ci, k] + llOpts[ci, k, opt])
            for opt in 0..<nOpts {
                var mx = -Double.infinity
                for ki in 0..<K {
                    let v = logWRel[base + ki] + llOpts[(base + ki) * nOpts + opt]
                    if v > mx { mx = v }
                }
                let li: Double
                if mx.isFinite {
                    var s = 0.0
                    for ki in 0..<K { s += exp(logWRel[base + ki] + llOpts[(base + ki) * nOpts + opt] - mx) }
                    li = mx + log(s)
                } else {
                    li = -.infinity
                }
                logInc[ci * nOpts + opt] = li
                let sw = seqLogW[ci] + li
                candSw[ci * nOpts + opt] = sw
                if sw > maxSw { maxSw = sw }
            }
        }
        guard maxSw.isFinite else { return }

        // Posterior P(real station stop) for UI/diagnostic reporting
        var realMass = 0.0, falseMass = 0.0
        for ci in 0..<C {
            for opt in 0..<nSt {
                let sw = candSw[ci * nOpts + opt]
                if sw.isFinite { realMass += exp(sw - maxSw) }
            }
            let swF = candSw[ci * nOpts + nSt]
            if swF.isFinite { falseMass += exp(swF - maxSw) }
        }
        if realMass + falseMass > 0 { lastPReal = realMass / (realMass + falseMass) }

        let thresh = maxSw - c.CLUSTER_PRUNE_NATS
        struct Member { let pc: Int; let opt: Int; let sw: Double }
        var byKey: [Int: [Member]] = [:]  // key = d * nSt + tgtO
        for ci in 0..<C {
            let d = seqD[ci]
            var pBest = -Double.infinity
            for opt in 0..<nOpts {
                let li = logInc[ci * nOpts + opt]
                if li > pBest { pBest = li }
            }
            let pThresh = pBest - c.ONLINE_CHILD_PRUNE_NATS
            for opt in 0..<nOpts {
                let sw = candSw[ci * nOpts + opt]
                if !sw.isFinite || sw < thresh || logInc[ci * nOpts + opt] < pThresh { continue }
                let tgtO = opt < nSt ? opt : visOrd[ci]
                byKey[d * nSt + tgtO, default: []].append(Member(pc: ci, opt: opt, sw: sw))
            }
        }
        struct Group { let totSw: Double; let d: Int; let tgtO: Int; let members: [Member] }
        var merged = byKey.map { (key, ms) -> Group in
            Group(totSw: logSumExp(ms.map(\.sw)), d: key / nSt, tgtO: key % nSt, members: ms)
        }
        merged.sort { $0.totSw > $1.totSw }
        guard let topSw = merged.first?.totSw else { return }
        let groups = Array(merged.filter { $0.totSw >= topSw - c.CLUSTER_PRUNE_NATS }.prefix(52))
        let cNew = groups.count
        let kNew = min(Int(c.K_MAX_CLUSTER), max(1, Int(c.N_TOTAL) / cNew))

        let u0 = rng.uniform()
        var uSys = [Double](repeating: 0, count: kNew)
        var jitter = [Double](repeating: 0, count: kNew)
        var snapEps = [Double](repeating: 0, count: kNew)
        for k in 0..<kNew {
            uSys[k] = (Double(k) + u0) / Double(kNew)
            jitter[k] = rng.gaussian() * c.DELTA_RESAMPLE_JITTER_M
            snapEps[k] = rng.gaussian() * c.SPOT_SNAP_SD_M
        }

        var nD = [Int](repeating: 0, count: cNew)
        var nVo = [Int](repeating: 0, count: cNew)
        var nSw = [Double](repeating: 0, count: cNew)
        var nBestPath = [[Int]]()
        nBestPath.reserveCapacity(cNew)
        var nU = [Double](repeating: 0, count: cNew * kNew)
        var nDel = [Double](repeating: 0, count: cNew * kNew)
        var nSc = [Double](repeating: 1, count: cNew * kNew)
        var nPo = [Int](repeating: 0, count: cNew * kNew)
        var nLwp = [Double](repeating: -.infinity, count: cNew * kNew * M)
        var nHe = [Double](repeating: 0, count: cNew * kNew)
        var nHc = [Double](repeating: 0, count: cNew * kNew)
        var nHa = [Double](repeating: 0, count: cNew * kNew)

        func updatedPat(_ srcIdx: Int, _ opt: Int, _ po: Int, into dst: inout [Double], dstOff: Int) {
            let srcOff = srcIdx * M
            if opt < nSt {
                var mx = -Double.infinity
                for m in 0..<M {
                    var ds = tbl.csOm1[m][opt] - tbl.cumSkip[m][po]
                    if !isChime && ds > 0 { ds = 0 }
                    let v = logWPat[srcOff + m] + ds + tbl.unservedPen[m][opt]
                    dst[dstOff + m] = v
                    if v > mx { mx = v }
                }
                if mx.isFinite {
                    var s = 0.0
                    for m in 0..<M { s += exp(dst[dstOff + m] - mx) }
                    let lse = mx + log(s)
                    for m in 0..<M { dst[dstOff + m] -= lse }
                }
            } else {
                for m in 0..<M { dst[dstOff + m] = logWPat[srcOff + m] }
            }
        }

        for (ni, grp) in groups.enumerated() {
            nD[ni] = grp.d; nVo[ni] = grp.tgtO; nSw[ni] = grp.totSw
            let bestM = grp.members.max(by: { $0.sw < $1.sw })!
            if appendPath {
                let stTok = bestM.opt < nSt ? tbl.stOf[grp.d][bestM.opt] : -1
                nBestPath.append(bestPath[bestM.pc] + [stTok])
            } else {
                nBestPath.append(bestPath[bestM.pc])
            }
            let outBase = ni * kNew
            if grp.members.count == 1 {
                let m0 = grp.members[0]
                let pc = m0.pc, opt = m0.opt
                let srcBase = pc * K
                var lw = [Double](repeating: 0, count: K)
                for ki in 0..<K { lw[ki] = logWRel[srcBase + ki] + llOpts[(srcBase + ki) * nOpts + opt] }
                let pick = Self.systematicPick(logWeights: lw, uSys: uSys)
                let uSnap = opt < nSt ? tbl.uStand[grp.d][opt] : 0.0
                for ki in 0..<kNew {
                    let src = srcBase + pick[ki]
                    let dst = outBase + ki
                    nDel[dst] = min(max(deltaP[src] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                    nSc[dst] = scaleP[src]; nHe[dst] = hEmaZ2[src]; nHc[dst] = hCnt[src]; nHa[dst] = hApplied[src]
                    if opt < nSt {
                        nU[dst] = uSnap + snapEps[ki]
                        nPo[dst] = opt
                    } else {
                        nU[dst] = uTrain[src]
                        nPo[dst] = passOrd[src]
                    }
                    updatedPat(src, opt, passOrd[src], into: &nLwp, dstOff: dst * M)
                }
            } else {
                let nM = grp.members.count
                let poolN = nM * K
                var poolLw = [Double](repeating: 0, count: poolN)
                for (mi, mem) in grp.members.enumerated() {
                    let srcBase = mem.pc * K
                    let pOff = mi * K
                    for ki in 0..<K {
                        poolLw[pOff + ki] = seqLogW[mem.pc] + logWRel[srcBase + ki] + llOpts[(srcBase + ki) * nOpts + mem.opt]
                    }
                }
                let pick = Self.systematicPick(logWeights: poolLw, uSys: uSys)
                let anySnap = grp.members.contains { $0.opt < nSt }
                for ki in 0..<kNew {
                    let pIdx = pick[ki]
                    let mem = grp.members[pIdx / K]
                    let src = mem.pc * K + (pIdx % K)
                    let dst = outBase + ki
                    nDel[dst] = min(max(deltaP[src] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                    nSc[dst] = scaleP[src]; nHe[dst] = hEmaZ2[src]; nHc[dst] = hCnt[src]; nHa[dst] = hApplied[src]
                    if mem.opt < nSt {
                        nU[dst] = tbl.uStand[grp.d][mem.opt] + (anySnap ? snapEps[ki] : 0.0)
                        nPo[dst] = mem.opt
                    } else {
                        nU[dst] = uTrain[src] + (anySnap ? snapEps[ki] : 0.0)
                        nPo[dst] = passOrd[src]
                    }
                    updatedPat(src, mem.opt, passOrd[src], into: &nLwp, dstOff: dst * M)
                }
            }
        }

        let swNorm = logSumExp(nSw)
        for i in 0..<cNew { nSw[i] -= swNorm }
        C = cNew; K = kNew
        seqD = nD; visOrd = nVo; seqLogW = nSw; bestPath = nBestPath
        uTrain = nU; deltaP = nDel; scaleP = nSc; passOrd = nPo
        logWPat = nLwp; logWRel = [Double](repeating: -log(Double(kNew)), count: cNew * kNew)
        hEmaZ2 = nHe; hCnt = nHc; hApplied = nHa
    }

    mutating func normalizeAndResample(doResample: Bool, allowResize: Bool, rng: inout PFRng) {
        let swMax = seqLogW.max() ?? -.infinity
        if !swMax.isFinite {
            let v = -log(Double(max(C, 1)))
            for i in 0..<C { seqLogW[i] = v }
        } else {
            let lse = logSumExp(seqLogW)
            for i in 0..<C { seqLogW[i] -= lse }
        }
        guard doResample else { return }

        let M = tbl.M
        let maxSw = seqLogW.max()!
        let thresh = maxSw - c.CLUSTER_PRUNE_NATS
        var alive: [Int] = []
        alive.reserveCapacity(C)
        for ci in 0..<C where seqLogW[ci].isFinite && seqLogW[ci] >= thresh { alive.append(ci) }
        if alive.isEmpty {
            var best = 0
            for ci in 1..<C where seqLogW[ci] > seqLogW[best] { best = ci }
            alive = [best]
        }
        if alive.count < C {
            let cNew = alive.count
            var nD = [Int](repeating: 0, count: cNew)
            var nVo = [Int](repeating: 0, count: cNew)
            var nSw = [Double](repeating: 0, count: cNew)
            var nBp: [[Int]] = []; nBp.reserveCapacity(cNew)
            var nU = [Double](repeating: 0, count: cNew * K)
            var nDel = nU, nSc = nU, nRel = nU, nHe = nU, nHc = nU, nHa = nU
            var nPo = [Int](repeating: 0, count: cNew * K)
            var nLwp = [Double](repeating: 0, count: cNew * K * M)
            for (ni, oi) in alive.enumerated() {
                nD[ni] = seqD[oi]; nVo[ni] = visOrd[oi]; nSw[ni] = seqLogW[oi]; nBp.append(bestPath[oi])
                let ob = oi * K, nb = ni * K
                for ki in 0..<K {
                    nU[nb + ki] = uTrain[ob + ki]; nDel[nb + ki] = deltaP[ob + ki]
                    nSc[nb + ki] = scaleP[ob + ki]; nPo[nb + ki] = passOrd[ob + ki]
                    nRel[nb + ki] = logWRel[ob + ki]
                    nHe[nb + ki] = hEmaZ2[ob + ki]; nHc[nb + ki] = hCnt[ob + ki]; nHa[nb + ki] = hApplied[ob + ki]
                }
                let opb = ob * M, npb = nb * M
                for j in 0..<(K * M) { nLwp[npb + j] = logWPat[opb + j] }
            }
            let lse = logSumExp(nSw)
            for i in 0..<cNew { nSw[i] -= lse }
            C = cNew; seqD = nD; visOrd = nVo; seqLogW = nSw; bestPath = nBp
            uTrain = nU; deltaP = nDel; scaleP = nSc; passOrd = nPo
            logWPat = nLwp; logWRel = nRel; hEmaZ2 = nHe; hCnt = nHc; hApplied = nHa
        }

        let kTgt = allowResize ? min(Int(c.K_MAX_CLUSTER), max(1, Int(c.N_TOTAL) / C)) : K
        if kTgt != K {
            let u0 = rng.uniform()
            var uSys = [Double](repeating: 0, count: kTgt)
            var jitter = [Double](repeating: 0, count: kTgt)
            for k in 0..<kTgt {
                uSys[k] = (Double(k) + u0) / Double(kTgt)
                jitter[k] = rng.gaussian() * c.DELTA_RESAMPLE_JITTER_M
            }
            var nU = [Double](repeating: 0, count: C * kTgt)
            var nDel = nU, nSc = nU, nHe = nU, nHc = nU, nHa = nU
            var nPo = [Int](repeating: 0, count: C * kTgt)
            var nLwp = [Double](repeating: 0, count: C * kTgt * M)
            for ci in 0..<C {
                let ob = ci * K, nb = ci * kTgt
                let pick = Self.systematicPick(logWeights: Array(logWRel[ob..<(ob + K)]), uSys: uSys)
                for ki in 0..<kTgt {
                    let s = ob + pick[ki], d = nb + ki
                    nU[d] = uTrain[s]
                    nDel[d] = min(max(deltaP[s] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                    nSc[d] = scaleP[s]; nPo[d] = passOrd[s]
                    nHe[d] = hEmaZ2[s]; nHc[d] = hCnt[s]; nHa[d] = hApplied[s]
                    let sm = s * M, dm = d * M
                    for m in 0..<M { nLwp[dm + m] = logWPat[sm + m] }
                }
            }
            K = kTgt
            uTrain = nU; deltaP = nDel; scaleP = nSc; passOrd = nPo
            logWPat = nLwp; logWRel = [Double](repeating: -log(Double(kTgt)), count: C * kTgt)
            hEmaZ2 = nHe; hCnt = nHc; hApplied = nHa
            return
        }

        // Per-cluster systematic ESS resampling
        var lowEss: [Int] = []
        let essThresh = c.ESS_RATIO * Double(K)
        for ci in 0..<C {
            let base = ci * K
            var s2 = 0.0
            for ki in 0..<K {
                let w = exp(logWRel[base + ki])
                s2 += w * w
            }
            if 1.0 / max(s2, 1e-30) < essThresh { lowEss.append(ci) }
        }
        guard !lowEss.isEmpty else { return }
        let u0 = rng.uniform()
        var uSys = [Double](repeating: 0, count: K)
        var jitter = [Double](repeating: 0, count: K)
        for k in 0..<K {
            uSys[k] = (Double(k) + u0) / Double(K)
            jitter[k] = rng.gaussian() * c.DELTA_RESAMPLE_JITTER_M
        }
        let logInvK = -log(Double(K))
        var tmpU = [Double](repeating: 0, count: K)
        var tmpDel = tmpU, tmpSc = tmpU, tmpHe = tmpU, tmpHc = tmpU, tmpHa = tmpU
        var tmpPo = [Int](repeating: 0, count: K)
        var tmpLwp = [Double](repeating: 0, count: K * M)
        for ci in lowEss {
            let base = ci * K
            let pick = Self.systematicPick(logWeights: Array(logWRel[base..<(base + K)]), uSys: uSys)
            for ki in 0..<K {
                let s = base + pick[ki]
                tmpU[ki] = uTrain[s]
                tmpDel[ki] = min(max(deltaP[s] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                tmpSc[ki] = scaleP[s]; tmpPo[ki] = passOrd[s]
                tmpHe[ki] = hEmaZ2[s]; tmpHc[ki] = hCnt[s]; tmpHa[ki] = hApplied[s]
                let sm = s * M, dm = ki * M
                for m in 0..<M { tmpLwp[dm + m] = logWPat[sm + m] }
            }
            for ki in 0..<K {
                let d = base + ki
                uTrain[d] = tmpU[ki]; deltaP[d] = tmpDel[ki]; scaleP[d] = tmpSc[ki]; passOrd[d] = tmpPo[ki]
                hEmaZ2[d] = tmpHe[ki]; hCnt[d] = tmpHc[ki]; hApplied[d] = tmpHa[ki]
                logWRel[d] = logInvK
            }
            let db = base * M
            for j in 0..<(K * M) { logWPat[db + j] = tmpLwp[j] }
        }
    }

    private static func systematicPick(logWeights: [Double], uSys: [Double]) -> [Int] {
        let n = logWeights.count
        let lse = logSumExp(logWeights)
        var cdf = [Double](repeating: 0, count: n)
        var sum = 0.0
        for i in 0..<n {
            sum += lse.isFinite ? exp(logWeights[i] - lse) : (1.0 / Double(n))
            cdf[i] = sum
        }
        if sum > 0 { for i in 0..<n { cdf[i] /= sum } }
        cdf[n - 1] = 1.0
        var out = [Int](repeating: 0, count: uSys.count)
        var j = 0
        for (i, u) in uSys.enumerated() {
            while j < n - 1, cdf[j] < u { j += 1 }
            out[i] = j
        }
        return out
    }
}

/// Deterministic xoshiro256** PRNG with Box-Muller Gaussians (value type for cheap snapshots).
struct PFRng {
    private var s0: UInt64, s1: UInt64, s2: UInt64, s3: UInt64
    private var spare: Double?

    init(seed: UInt64) {
        var z = seed
        func next() -> UInt64 {
            z &+= 0x9E37_79B9_7F4A_7C15
            var x = z
            x = (x ^ (x >> 30)) &* 0xBF58_476D_1CE4_E5B9
            x = (x ^ (x >> 27)) &* 0x94D0_49BB_1331_11EB
            return x ^ (x >> 31)
        }
        s0 = next(); s1 = next(); s2 = next(); s3 = next()
    }

    private mutating func next() -> UInt64 {
        let result = ((s1 &* 5) << 7 | (s1 &* 5) >> 57) &* 9
        let t = s1 << 17
        s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3
        s2 ^= t
        s3 = (s3 << 45) | (s3 >> 19)
        return result
    }

    mutating func uniform() -> Double { Double(next() >> 11) * 0x1.0p-53 }

    mutating func gaussian() -> Double {
        if let g = spare { spare = nil; return g }
        let u1 = max(uniform(), 1e-300), u2 = uniform()
        let r = (-2.0 * log(u1)).squareRoot()
        spare = r * sin(2.0 * .pi * u2)
        return r * cos(2.0 * .pi * u2)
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
