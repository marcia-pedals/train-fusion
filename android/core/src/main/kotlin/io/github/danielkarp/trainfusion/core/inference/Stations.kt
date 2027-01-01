package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 1 Hz Rao-Blackwellized particle-filter localiser (model/pf.py, `OnlinePF` + `_PFCloud`;
 * a port of ios/TrainRecorder/Inference/Stations.swift).
 */
class OnlinePF(
    private val model: Model,
    given: List<StopPattern>? = null,
    private val useYaw: Boolean = true,
    private val useGyroYaw: Boolean = true,
    private val useHeading: Boolean = true,
    private val yawFeedback: Boolean = true,
    scaleSd: Double? = null,
    seed: Long = 0L,
) {
    class Summary(
        val stations: List<Belief.Station>,
        val patternP: DoubleArray,
        val place: Belief.Place?,
        val pReal: Double?,
        val pathNames: List<String?>,
        val pathDirection: Int?,
        val sMean: Double?,
        val sSd: Double?,
        val deltaMean: Double?,
        val deltaSd: Double?,
        val deltaHist: DoubleArray, // over the train from its north end to its south end, whichever way it runs
        // where the train is, among the stations (for the stop widget): P(within STATION_TOL_M of
        // one it calls at), P(within STATION_CHIME_MAX_M of any), and the likeliest of those
        val served: Double = 0.0,
        val near: Double = 0.0,
        val nearest: StopTimeline.Place? = null,
    )

    class Snapshot(
        val cloud: PFCloud,
        val rng: PFRng,
        val inDoorCycle: Boolean,
        val standSCnt: Int,
        val hadDoorThisStand: Boolean,
    )

    class StepOut(val alpha: DoubleArray, val yawFactorV: DoubleArray?)
    class AdvanceOut(val alpha: DoubleArray, val hadMovedDoor: Boolean, val yawFactorV: DoubleArray?)

    companion object {
        const val DELTA_BINS = 35  // 7 cars x 5 bins/car across [-DELTA_MAX_M, +DELTA_MAX_M]
    }

    private val c: Model.PF = model.pf
    val patterns: List<StopPattern> = given ?: StopPattern.unknownOnly(model.track.stations.size, model.stations.getValue("P_SKIP"))
    private val pyramid = CurvaturePyramid(model.track, c.sigma_levels_m)
    private val tbl = TrackTables(model.track, patterns, c)
    private val openChimeSt = model.open_chime_state
    private val closeChimeSt = model.close_chime_state
    private val door = intArrayOf(model.open_chime_state, model.open_state, model.close_chime_state)
    private val vGrid = DoubleArray(1 + model.n_v) { if (it == 0) 0.0 else it * model.dv }
    private val stateToVGrid = IntArray(model.n) { k ->
        if (k < model.n_stopped) 0 else 1 + (k - model.n_stopped) % model.n_v
    }

    private var cloud = PFCloud(c, tbl, pyramid, scaleSd ?: c.SCALE_SD)
    private var rng = PFRng(seed)
    var inDoorCycle = false
    var standSCnt = 0
    var hadDoorThisStand = false
    var tChime0: Int? = null
    var tStart: Int? = null
        private set
    private val _tStops = ArrayList<Int>()
    val tStops: List<Int> get() = _tStops

    val active: Boolean get() = cloud.active

    fun snapshot() = Snapshot(cloud.copy(), rng.copy(), inDoorCycle, standSCnt, hadDoorThisStand)

    fun restore(snap: Snapshot, restoreRng: Boolean) {
        cloud = snap.cloud.copy()
        if (restoreRng) rng = snap.rng.copy()
        inDoorCycle = snap.inDoorCycle
        standSCnt = snap.standSCnt
        hadDoorThisStand = snap.hadDoorThisStand
    }

    fun observeFrame0(al0: DoubleArray, recordStops: Boolean = true): Boolean {
        var pDoor0 = 0.0
        for (s in door) pDoor0 += al0[s]
        inDoorCycle = pDoor0 > 0.5
        standSCnt = 0
        hadDoorThisStand = inDoorCycle
        cloud.active = false
        val t0 = tChime0
        if (t0 != null && t0 == 0 && pDoor0 > 0.5) {
            cloud.initClusters(rng)
            if (recordStops) {
                tStart = 0
                _tStops.add(0)
            }
            return true
        }
        return false
    }

    fun maybeActivate(tIdx: Int, alPost: DoubleArray, recordStops: Boolean = true): Boolean {
        val t0 = tChime0
        if (cloud.active || t0 == null || tIdx < t0) return false
        var pDoor = 0.0
        for (s in door) pDoor += alPost[s]
        if (pDoor > 0.5) {
            inDoorCycle = true
            hadDoorThisStand = true
            cloud.initClusters(rng)
            if (recordStops) {
                tStart = tIdx
                _tStops.add(tIdx)
            }
            return true
        }
        return false
    }

    fun causalGyroYaw(prev2: AlongSecond?, prev: AlongSecond, cur: AlongSecond): Double? {
        if (!useYaw || !useGyroYaw || prev2 == null) return null
        if (!cur.liveOK || !prev.liveOK || cur.phone != 0 || prev.phone != 0 || prev2.phone != 0) return null
        if (turnBetween(prev.liveQ, cur.liveQ) >= 0.08) return null
        var dq = cur.liveQ * prev.liveQ.conjugate
        if (dq.w < 0) dq = Quat(-dq.x, -dq.y, -dq.z, -dq.w)
        val axis = Vec3(dq.x, dq.y, dq.z)
        val vn = axis.length
        val scale = if (vn > 1e-12) 2.0 * atan2(vn, dq.w) / vn else 2.0
        val rotvec = axis * scale
        val accMid = (prev.acc + cur.acc) * 0.5
        val upMid = -accMid / max(accMid.length, 1e-9)
        return rotvec dot upMid
    }

    fun stepCloud(
        vPrev: Double,
        alStep: DoubleArray,
        handledNext: Boolean,
        gyroYawNext: Double?,
        ycObsNum: Double?,
        headingDeg: Double?,
        doDoorSnap: Boolean,
        doSilentSnap: Boolean,
        doYawFb: Boolean,
        doResample: Boolean = true,
        appendPath: Boolean = true,
    ): StepOut {
        val nSt = model.n_stopped
        val v = model.v
        var vCur = 0.0
        var v2 = 0.0
        var pMovCur = 0.0
        for (k in alStep.indices) {
            val ak = alStep[k]
            vCur += ak * v[k]
            v2 += ak * v[k] * v[k]
            if (k >= nSt) pMovCur += ak
        }
        val vCurSd = sqrt(max(v2 - vCur * vCur, 0.0))

        cloud.propagate(vPrev, vCur, vCurSd, pMovCur, handledNext, rng)

        var yObs: Double? = null
        var ySd = 0.0
        var yWt = c.YAW_WEIGHT
        var isCross = false
        if (useYaw) {
            if (gyroYawNext != null && gyroYawNext.isFinite()) {
                yObs = gyroYawNext; ySd = c.YAW_SD; yWt = c.YAW_WEIGHT; isCross = false
            } else if (ycObsNum != null && ycObsNum.isFinite() && vCur > c.MIN_YAW_CROSS_V) {
                yObs = ycObsNum / vCur; ySd = c.YAW_CROSS_SD; yWt = c.YAW_CROSS_WEIGHT; isCross = true
            }
        }

        var alOut = alStep
        var facVOut: DoubleArray? = null
        if (yObs != null) {
            val facV = cloud.scoreYaw(
                yObs, ySd, yWt, vCur, alStep, nSt, model.n_v, model.n_r, vGrid, isCross, doYawFb,
            )
            if (facV != null) {
                val aPost = DoubleArray(alStep.size)
                var sPost = 0.0
                for (k in alStep.indices) {
                    val x = alStep[k] * facV[stateToVGrid[k]]
                    aPost[k] = x
                    sPost += x
                }
                if (sPost > 0.0) {
                    val inv = 1.0 / sPost
                    for (k in aPost.indices) aPost[k] *= inv
                    alOut = aPost
                    facVOut = facV
                }
            }
        }

        if (useHeading && headingDeg != null && headingDeg.isFinite()) {
            cloud.scoreHeading(headingDeg)
        }

        if (doDoorSnap) {
            cloud.expandStop(isChime = true, onlineSilent = false, appendPath = appendPath, rng = rng)
        } else if (doSilentSnap) {
            cloud.expandStop(isChime = false, onlineSilent = true, appendPath = appendPath, rng = rng)
        }

        cloud.scorePassingAndTerminus()
        cloud.normalizeAndResample(doResample = doResample, allowResize = true, rng = rng)
        return StepOut(alOut, facVOut)
    }

    fun advance(
        tStep: Int,
        vPrev: Double,
        alStep: DoubleArray,
        handledNext: Boolean,
        gyroYawNext: Double?,
        ycObsNum: Double?,
        headingDeg: Double?,
        doYawFb: Boolean? = null,
        doResample: Boolean = true,
        recordStops: Boolean = true,
    ): AdvanceOut {
        if (!cloud.active) return AdvanceOut(alStep, false, null)

        val pCh = alStep[openChimeSt] + alStep[closeChimeSt]
        val doorRising = !inDoorCycle && pCh > 0.5
        if (pCh > 0.5) {
            inDoorCycle = true
            hadDoorThisStand = true
        } else {
            var pDoor = 0.0
            for (s in door) pDoor += alStep[s]
            if (pDoor < 0.2) inDoorCycle = false
        }

        var pMov = 0.0
        for (k in model.n_stopped until alStep.size) pMov += alStep[k]
        if (pMov < 0.5) {
            standSCnt += 1
        } else {
            standSCnt = 0
            hadDoorThisStand = false
        }
        val doSilent = standSCnt == c.SILENT_STOP_MIN_S.toInt() && !hadDoorThisStand

        val moved = cloud.hasMovedMinLeg()
        val hadMovedDoor = doorRising && moved
        if (recordStops && (doorRising || doSilent) && moved) {
            _tStops.add(tStep + 1)
        }

        val res = stepCloud(
            vPrev = vPrev, alStep = alStep, handledNext = handledNext,
            gyroYawNext = gyroYawNext, ycObsNum = ycObsNum, headingDeg = headingDeg,
            doDoorSnap = doorRising, doSilentSnap = doSilent,
            doYawFb = doYawFb ?: yawFeedback,
            doResample = doResample,
            appendPath = recordStops,
        )
        return AdvanceOut(res.alpha, hadMovedDoor, res.yawFactorV)
    }

    fun summary(topK: Int = 5): Summary {
        if (!cloud.active) {
            return Summary(
                emptyList(), tbl.patPriors.copyOf(), null, null,
                emptyList(), null, null, null, null, null, DoubleArray(0),
            )
        }
        val C = cloud.C
        val K = cloud.K
        val M = tbl.M
        val nSt = tbl.nSt
        val lseSw = logSumExp(cloud.seqLogW)
        val sp = DoubleArray(C)
        var spSum = 0.0
        var bestC = 0
        for (ci in 0 until C) {
            sp[ci] = exp(cloud.seqLogW[ci] - lseSw)
            spSum += sp[ci]
            if (sp[ci] > sp[bestC]) bestC = ci
        }
        if (spSum > 0.0) for (ci in 0 until C) sp[ci] /= spSum

        val nowGrid = DoubleArray(2 * nSt)
        val distGrid = DoubleArray(2 * nSt)
        val pp = DoubleArray(M)
        var sMean = 0.0
        var dMean = 0.0
        val deltaHist = DoubleArray(DELTA_BINS)
        val dMax = c.DELTA_MAX_M
        val inv2Max = 1.0 / (2.0 * dMax)
        val wCk = DoubleArray(C * K)
        val servedTol = model.stop_events.constants.STATION_TOL_M
        val nearTol = model.stop_events.constants.STATION_CHIME_MAX_M
        var served = 0.0
        val nearGrid = DoubleArray(2 * nSt)

        for (ci in 0 until C) {
            val d = cloud.seqD[ci]
            val o = cloud.visOrd[ci]
            val st = tbl.stOf[d][o]
            val key = 2 * st + d
            nowGrid[key] += sp[ci]
            val uStandC = tbl.uStand[d][o]
            val sign = if (d == 0) 1.0 else -1.0
            var uMeanC = 0.0
            val stands = tbl.uStand[d]
            for (ki in 0 until K) {
                val idx = ci * K + ki
                val wRel = exp(cloud.logWRel[idx])
                val w = sp[ci] * wRel
                wCk[idx] = w
                val u = cloud.uTrain[idx]
                val del = cloud.deltaP[idx]
                uMeanC += wRel * u
                sMean += w * (sign * u)
                dMean += w * del
                val b = min(max(((sign * del + dMax) * inv2Max * DELTA_BINS).toInt(), 0), DELTA_BINS - 1)
                deltaHist[b] += w
                val pBase = idx * M
                for (m in 0 until M) pp[m] += w * exp(cloud.logWPat[pBase + m])
                var at = 0
                for (o2 in stands.indices) if (abs(stands[o2] - u) < abs(stands[at] - u)) at = o2
                val off = abs(stands[at] - u)
                if (off <= nearTol) nearGrid[2 * tbl.stOf[d][at] + d] += w
                if (off <= servedTol) {
                    for (m in 0 until M) if (tbl.patServesOrd[m][at]) served += w * exp(cloud.logWPat[pBase + m])
                }
            }
            distGrid[key] += sp[ci] * max(uMeanC - uStandC, 0.0)
        }
        for (i in 0 until 2 * nSt) if (nowGrid[i] > 0.0) distGrid[i] /= nowGrid[i]

        var sVar = 0.0
        var dVar = 0.0
        for (ci in 0 until C) {
            val sign = if (cloud.seqD[ci] == 0) 1.0 else -1.0
            for (ki in 0 until K) {
                val idx = ci * K + ki
                val w = wCk[idx]
                val ds = sign * cloud.uTrain[idx] - sMean
                val dd = cloud.deltaP[idx] - dMean
                sVar += w * ds * ds
                dVar += w * dd * dd
            }
        }
        val ppSum = pp.sum()
        val patternP = if (ppSum > 0.0) DoubleArray(M) { pp[it] / ppSum } else tbl.patPriors.copyOf()
        val hSum = deltaHist.sum()
        if (hSum > 0.0) for (i in deltaHist.indices) deltaHist[i] /= hSum

        val ranked = nowGrid.indices.sortedByDescending { nowGrid[it] }
        val topStations = ranked.filter { nowGrid[it] > 0.005 }.take(topK).map {
            Belief.Station(model.track.stations[it / 2], it % 2 == 0, nowGrid[it])
        }

        var place: Belief.Place? = null
        if (ranked.size >= 2 && nowGrid[ranked[0]] > 0.2) {
            val best = ranked[0]
            val second = ranked[1]
            val seg = segment(best / 2, best % 2, distGrid[best])
            var alt: String? = null
            if (nowGrid[second] > 0.15) {
                val s2 = segment(second / 2, second % 2, distGrid[second])
                alt = model.track.stations[s2.last] + (s2.next?.let { " → " + model.track.stations[it] } ?: "")
            }
            val span = seg.to?.let { seg.from + it } ?: 1.0
            place = Belief.Place(
                last = model.track.stations[seg.last],
                next = seg.next?.let { model.track.stations[it] },
                southbound = best % 2 == 0,
                confidence = nowGrid[best],
                progress = if (seg.next == null) 0.0 else min(max(seg.from / max(span, 1.0), 0.0), 1.0),
                metresFromLast = seg.from,
                metresToNext = seg.to,
                alternative = alt,
            )
        }

        val bestPath = cloud.bestPath[bestC]
        val pathNames = bestPath.map { if (it >= 0) model.track.stations[it] else null }
        val pathDir = if (bestPath.any { it >= 0 }) cloud.seqD[bestC] else null

        val nearest = nearGrid.indices.maxByOrNull { nearGrid[it] }?.takeIf { nearGrid[it] > 0 }
            ?.let { StopTimeline.Place(model.track.stations[it / 2], it % 2 == 0, nearGrid[it]) }
        return Summary(
            topStations, patternP, place, cloud.lastPReal,
            pathNames, pathDir,
            sMean, sqrt(max(sVar, 0.0)),
            dMean, sqrt(max(dVar, 0.0)), deltaHist,
            served, nearGrid.sum(), nearest,
        )
    }

    private class Segment(val last: Int, val next: Int?, val from: Double, val to: Double?)

    private fun segment(a: Int, dir: Int, d: Double): Segment {
        val step = if (dir == 0) 1 else -1
        val at = model.track.profiles[if (dir == 0) model.track.south else model.track.north].station_s
        val here = at[a] + step * d
        var nxt = a + step
        while (nxt in 0 until tbl.nSt && step * (at[nxt] - here) < -300) nxt += step
        if (nxt !in 0 until tbl.nSt) return Segment(a, null, abs(here - at[a]), null)
        return Segment(nxt - step, nxt, abs(here - at[nxt - step]), max(abs(at[nxt] - here), 0.0))
    }

    fun positions(stopTimes: List<Int>, dist: DoubleArray): DoubleArray? {
        if (!cloud.active || dist.isEmpty()) return null
        var bestC = 0
        for (ci in 1 until cloud.C) if (cloud.seqLogW[ci] > cloud.seqLogW[bestC]) bestC = ci
        val path = cloud.bestPath[bestC]
        if (path.none { it >= 0 }) return null
        val dir = cloud.seqD[bestC]
        val step = if (dir == 0) 1.0 else -1.0
        val at = model.track.profiles[if (dir == 0) model.track.south else model.track.north].station_s
        if (at.isEmpty()) return null
        val loS = at.first()
        val hiS = at.last()
        class Anchor(val t: Int, val s: Double, val d: Double)
        val anchors = ArrayList<Anchor>()
        for (k in 0 until min(path.size, stopTimes.size)) {
            if (path[k] < 0) continue
            val t = stopTimes[k]
            if (t in dist.indices) anchors.add(Anchor(t, at[path[k]], dist[t]))
        }
        if (anchors.isEmpty()) return null
        val out = DoubleArray(dist.size)
        var j = 0
        for (t in dist.indices) {
            while (j + 1 < anchors.size && t >= anchors[j + 1].t) j += 1
            val pos = when {
                t <= anchors[0].t -> anchors[0].s - step * (anchors[0].d - dist[t])
                j + 1 >= anchors.size -> anchors[j].s + step * (dist[t] - anchors[j].d)
                else -> {
                    val a = anchors[j]
                    val b = anchors[j + 1]
                    val span = b.d - a.d
                    val frac = if (span > 0) (dist[t] - a.d) / span else 0.0
                    a.s + (b.s - a.s) * frac
                }
            }
            out[t] = min(max(pos, loS), hiS)
        }
        return out
    }
}

internal class CurvaturePyramid(track: Model.Track, val levels: DoubleArray) {
    val invStep = DoubleArray(2)
    val nS = IntArray(2)
    val kMean: Array<Array<DoubleArray>>
    val kStd: Array<Array<DoubleArray>>
    val hSin: Array<DoubleArray>
    val hCos: Array<DoubleArray>

    init {
        val dirs = arrayOf(track.south to 1.0, track.north to -1.0)
        kMean = Array(2) { emptyArray() }
        kStd = Array(2) { emptyArray() }
        hSin = Array(2) { DoubleArray(0) }
        hCos = Array(2) { DoubleArray(0) }
        for (d in 0 until 2) {
            val (idx, dir) = dirs[d]
            val prof = track.profiles[idx]
            val step = prof.step
            val n = prof.curvature.size
            invStep[d] = 1.0 / step
            nS[d] = n
            val hs = DoubleArray(n)
            val hc = DoubleArray(n)
            val curv = DoubleArray(n)
            val curv2 = DoubleArray(n)
            for (i in 0 until n) {
                val rad = (prof.heading_south[i] + if (dir > 0) 0.0 else 180.0) * PI / 180.0
                hs[i] = sin(rad)
                hc[i] = cos(rad)
                val c = dir * prof.curvature[i]
                curv[i] = c
                curv2[i] = c * c
            }
            hSin[d] = hs
            hCos[d] = hc
            val kmDir = Array(levels.size) { DoubleArray(0) }
            val ksDir = Array(levels.size) { DoubleArray(0) }
            for (li in levels.indices) {
                val sigM = levels[li]
                if (sigM <= 0.0) {
                    kmDir[li] = curv
                    ksDir[li] = DoubleArray(n)
                } else {
                    val sigPx = sigM / step
                    val m = gaussianFilter1d(curv, sigPx)
                    val m2 = gaussianFilter1d(curv2, sigPx)
                    kmDir[li] = m
                    ksDir[li] = DoubleArray(n) { sqrt(max(m2[it] - m[it] * m[it], 0.0)) }
                }
            }
            kMean[d] = kmDir
            kStd[d] = ksDir
        }
    }

    private fun gaussianFilter1d(x: DoubleArray, sigma: Double): DoubleArray {
        val radius = (4.0 * sigma + 0.5).toInt()
        val kernel = DoubleArray(2 * radius + 1)
        var sum = 0.0
        val inv2s2 = -0.5 / (sigma * sigma)
        for (k in -radius..radius) {
            val w = exp((k * k).toDouble() * inv2s2)
            kernel[k + radius] = w
            sum += w
        }
        for (i in kernel.indices) kernel[i] /= sum
        val n = x.size
        val out = DoubleArray(n)
        for (i in 0 until n) {
            var acc = 0.0
            for (k in -radius..radius) {
                val j = min(max(i + k, 0), n - 1)
                acc += x[j] * kernel[k + radius]
            }
            out[i] = acc
        }
        return out
    }

    fun headingDeg(d: Int, sM: Double): Double {
        val nMax = nS[d] - 1
        val u = min(max(sM * invStep[d], 0.0), nMax.toDouble())
        val i0 = min(u.toInt(), nMax - 1)
        val f = u - i0
        val hs = hSin[d]
        val hc = hCos[d]
        val deg = atan2(hs[i0] + f * (hs[i0 + 1] - hs[i0]), hc[i0] + f * (hc[i0 + 1] - hc[i0])) * 180.0 / PI
        return if (deg < 0.0) deg + 360.0 else deg
    }

    class QueryOut(var km: Double = 0.0, var ks: Double = 0.0)

    fun queryInto(d: Int, sM: Double, sigmaM: Double, out: QueryOut) {
        val nLv = levels.size
        val sigC = min(max(sigmaM, levels[0]), levels[nLv - 1])
        var liHi = 1
        while (liHi < nLv - 1 && levels[liHi] <= sigC) liHi += 1
        val liLo = liHi - 1
        val wHi = (sigC - levels[liLo]) / max(levels[liHi] - levels[liLo], 1e-9)
        val wLo = 1.0 - wHi

        val nMax = nS[d] - 1
        val u = min(max(sM * invStep[d], 0.0), nMax.toDouble())
        val i0 = min(u.toInt(), nMax - 1)
        val i1 = i0 + 1
        val f = u - i0
        val f1 = 1.0 - f
        val kmLo = kMean[d][liLo]
        val kmHi = kMean[d][liHi]
        val ksLo = kStd[d][liLo]
        val ksHi = kStd[d][liHi]
        out.km = wLo * (f1 * kmLo[i0] + f * kmLo[i1]) + wHi * (f1 * kmHi[i0] + f * kmHi[i1])
        out.ks = wLo * (f1 * ksLo[i0] + f * ksLo[i1]) + wHi * (f1 * ksHi[i0] + f * ksHi[i1])
    }
}

internal class TrackTables(track: Model.Track, val pats: List<StopPattern>, pf: Model.PF) {
    val nSt = track.stations.size
    val M = pats.size
    val uStand: Array<DoubleArray>
    val stOf: Array<IntArray>
    val ordOf: Array<IntArray>
    val patDir = IntArray(M) { pats[it].direction }
    val patPriors: DoubleArray
    val patServesOrd = Array(M) { BooleanArray(nSt) }
    val patLastOrd = IntArray(M)
    val perOrdSkip = Array(M) { DoubleArray(nSt) }
    val cumSkip = Array(M) { DoubleArray(nSt) }
    val csOm1 = Array(M) { DoubleArray(nSt) }
    val unservedPen = Array(M) { DoubleArray(nSt) }
    val logLAvg: Double

    init {
        val south = track.profiles[track.south].station_s
        val north = track.profiles[track.north].station_s
        uStand = arrayOf(south.copyOf(), DoubleArray(nSt) { -north[nSt - 1 - it] })
        stOf = arrayOf(IntArray(nSt) { it }, IntArray(nSt) { nSt - 1 - it })
        ordOf = arrayOf(IntArray(nSt) { it }, IntArray(nSt) { nSt - 1 - it })
        val pSum = pats.sumOf { it.prior }
        patPriors = DoubleArray(M) { pats[it].prior / pSum }
        val logUnserved = ln(pf.P_UNSERVED_STOP)

        for ((mi, pat) in pats.withIndex()) {
            val d = pat.direction
            var mx = 0
            for (st in pat.stops) {
                val o = ordOf[d][st]
                patServesOrd[mi][o] = true
                if (o > mx) mx = o
            }
            patLastOrd[mi] = mx
            var ps = pat.pSkip
            if (!pat.isUnknown) ps = min(ps, pf.PF_P_SKIP_KNOWN)
            val logPs = if (ps > 0.0) ln(ps) else -1e9
            var acc = 0.0
            for (o in 0 until nSt) {
                val sp = if (patServesOrd[mi][o]) logPs else 0.0
                perOrdSkip[mi][o] = sp
                acc += sp
                cumSkip[mi][o] = acc
                unservedPen[mi][o] = if (patServesOrd[mi][o]) 0.0 else logUnserved
            }
            for (o in 0 until nSt) csOm1[mi][o] = cumSkip[mi][max(o - 1, 0)]
        }
        val lineLen = south.last() - south.first()
        logLAvg = ln(lineLen / max(nSt - 1, 1).toDouble())
    }
}

class PFCloud internal constructor(
    private val c: Model.PF,
    private val tbl: TrackTables,
    private val pyr: CurvaturePyramid,
    private val scaleSd: Double,
) {
    private val scalePhi = if (scaleSd > 0.0) exp(-1.0 / c.SCALE_TAU_S) else 0.0
    private val scaleInnov = if (scaleSd > 0.0) scaleSd * sqrt(max(1.0 - scalePhi * scalePhi, 0.0)) else 0.0
    private val logOff = ln(c.P_CHIME_OFF_STATION)
    private val logCoreW = ln(c.STOP_CORE_WEIGHT)
    private val logTailW = ln1p(-c.STOP_CORE_WEIGHT)
    private val logUnexpStop = ln(c.P_UNEXPLAINED_STOP)
    private val invS2Pi = 1.0 / sqrt(2.0 * PI)
    private val expHeadVsAny = exp(c.HEADING_VS_ANY)

    var active = false
    var C = 0
    var K = 0
    var seqD = IntArray(0)
    var visOrd = IntArray(0)
    var seqLogW = DoubleArray(0)
    var bestPath: List<IntArray> = emptyList()
    var uTrain = DoubleArray(0)
    var deltaP = DoubleArray(0)
    var scaleP = DoubleArray(0)
    var passOrd = IntArray(0)
    var logWPat = DoubleArray(0)
    var logWRel = DoubleArray(0)
    var hEmaZ2 = DoubleArray(0)
    var hCnt = DoubleArray(0)
    var hApplied = DoubleArray(0)
    var lastPReal: Double? = null

    fun copy(): PFCloud {
        val o = PFCloud(c, tbl, pyr, scaleSd)
        o.active = active; o.C = C; o.K = K
        o.seqD = seqD.copyOf(); o.visOrd = visOrd.copyOf(); o.seqLogW = seqLogW.copyOf()
        o.bestPath = bestPath  // IntArray elements are never mutated in place
        o.uTrain = uTrain.copyOf(); o.deltaP = deltaP.copyOf(); o.scaleP = scaleP.copyOf()
        o.passOrd = passOrd.copyOf(); o.logWPat = logWPat.copyOf(); o.logWRel = logWRel.copyOf()
        o.hEmaZ2 = hEmaZ2.copyOf(); o.hCnt = hCnt.copyOf(); o.hApplied = hApplied.copyOf()
        o.lastPReal = lastPReal
        return o
    }

    fun initClusters(rng: PFRng) {
        val nSt = tbl.nSt
        val M = tbl.M
        class InitCluster(val d: Int, val st: Int, val o: Int, val wc: Double, val lwp: DoubleArray)
        val list = ArrayList<InitCluster>()
        for (d in 0 until 2) {
            for (st in 0 until nSt) {
                val o = tbl.ordOf[d][st]
                val lwp = DoubleArray(M) { Double.NEGATIVE_INFINITY }
                for (mi in 0 until M) {
                    if (tbl.patDir[mi] == d && tbl.patServesOrd[mi][o]) {
                        lwp[mi] = ln(tbl.patPriors[mi]) - ln(tbl.pats[mi].stops.size.toDouble())
                    }
                }
                val wc = logSumExp(lwp)
                if (!wc.isFinite()) continue
                for (mi in 0 until M) lwp[mi] -= wc
                list.add(InitCluster(d, st, o, wc, lwp))
            }
        }
        val C = list.size
        val K = max(1, min(c.K_INIT.toInt(), c.N_TOTAL.toInt() / max(C, 1)))
        this.C = C
        this.K = K
        seqD = IntArray(C) { list[it].d }
        visOrd = IntArray(C) { list[it].o }
        bestPath = list.map { intArrayOf(it.st) }
        val swRaw = DoubleArray(C) { list[it].wc }
        val lse = logSumExp(swRaw)
        seqLogW = DoubleArray(C) { swRaw[it] - lse }

        val deltaGrid = DoubleArray(K)
        if (K > 1) {
            val step = 2.0 * c.DELTA_MAX_M / (K - 1)
            for (k in 0 until K) deltaGrid[k] = -c.DELTA_MAX_M + k * step
        }
        val sc0 = DoubleArray(K) { if (scaleSd > 0.0) min(max(1.0 + rng.gaussian() * scaleSd, 0.9), 1.1) else 1.0 }

        uTrain = DoubleArray(C * K)
        deltaP = DoubleArray(C * K)
        scaleP = DoubleArray(C * K) { 1.0 }
        passOrd = IntArray(C * K)
        logWPat = DoubleArray(C * K * M) { Double.NEGATIVE_INFINITY }
        logWRel = DoubleArray(C * K) { -ln(K.toDouble()) }
        hEmaZ2 = DoubleArray(C * K)
        hCnt = DoubleArray(C * K)
        hApplied = DoubleArray(C * K)
        for (ci in 0 until C) {
            val u0 = tbl.uStand[seqD[ci]][visOrd[ci]]
            val o0 = visOrd[ci]
            val lwp0 = list[ci].lwp
            for (ki in 0 until K) {
                val idx = ci * K + ki
                uTrain[idx] = u0
                deltaP[idx] = deltaGrid[ki]
                scaleP[idx] = sc0[ki]
                passOrd[idx] = o0
                val pBase = idx * M
                for (m in 0 until M) logWPat[pBase + m] = lwp0[m]
            }
        }
        lastPReal = null
        active = true
    }

    fun hasMovedMinLeg(): Boolean {
        if (!active) return false
        for (ci in 0 until C) {
            val uVis = tbl.uStand[seqD[ci]][visOrd[ci]]
            val base = ci * K
            for (ki in 0 until K) if (uTrain[base + ki] - uVis > c.MIN_LEG_M) return true
        }
        return false
    }

    private fun reweight(dl: DoubleArray) {
        for (ci in 0 until C) {
            val base = ci * K
            var mx = Double.NEGATIVE_INFINITY
            for (ki in 0 until K) {
                val v = logWRel[base + ki] + dl[base + ki]
                if (v > mx) mx = v
            }
            val logInc = if (mx.isFinite()) {
                var s = 0.0
                for (ki in 0 until K) s += exp(logWRel[base + ki] + dl[base + ki] - mx)
                mx + ln(s)
            } else {
                Double.NEGATIVE_INFINITY
            }
            seqLogW[ci] += logInc
            for (ki in 0 until K) logWRel[base + ki] = logWRel[base + ki] + dl[base + ki] - logInc
        }
    }

    fun propagate(vPrev: Double, vCur: Double, vCurSd: Double, pMov: Double, handled: Boolean, rng: PFRng) {
        val dsNom = if (pMov >= 0.5) 0.5 * (vPrev + vCur) else 0.0
        if (scaleSd > 0.0) {
            val scEps = DoubleArray(K) { rng.gaussian() * scaleInnov }
            for (ci in 0 until C) {
                val base = ci * K
                for (ki in 0 until K) {
                    val s = 1.0 + scalePhi * (scaleP[base + ki] - 1.0) + scEps[ki]
                    scaleP[base + ki] = min(max(s, 0.85), 1.15)
                }
            }
        }
        if (dsNom > 0.0) {
            val posSd = hypot(c.POS_STEP_NOISE_M * sqrt(dsNom), c.VSD_POS_FACTOR * vCurSd)
            val posEps = DoubleArray(K) { rng.gaussian() * posSd }
            for (ci in 0 until C) {
                val base = ci * K
                for (ki in 0 until K) uTrain[base + ki] += dsNom * scaleP[base + ki] + posEps[ki]
            }
        }
        if (handled) {
            val walkEps = DoubleArray(K) { rng.gaussian() * c.DELTA_HANDLED_WALK_SD_M }
            for (ci in 0 until C) {
                val base = ci * K
                for (ki in 0 until K) {
                    deltaP[base + ki] = min(max(deltaP[base + ki] + walkEps[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                }
            }
        }
    }

    private fun yawLogLik(yObs: Double, pred: Double, sdEff: Double, weight: Double, outTerm: Double): Double {
        val r = (yObs - pred) / sdEff
        val core = (1.0 - c.YAW_OUTLIER) * exp(-0.5 * r * r) * (invS2Pi / sdEff)
        return weight * ln(core + outTerm)
    }

    fun scoreYaw(
        yObs: Double, ySd: Double, yWt: Double, vCur: Double,
        alStep: DoubleArray, nSt: Int, nV: Int, nR: Int, vGrid: DoubleArray,
        isCross: Boolean, doYawFb: Boolean,
    ): DoubleArray? {
        val pVPre = DoubleArray(1 + nV)
        for (s in 0 until nSt) pVPre[0] += alStep[s]
        for (r in 0 until nR) {
            val off = nSt + r * nV
            for (j in 0 until nV) pVPre[1 + j] += alStep[off + j]
        }
        val actIdxList = ArrayList<Int>(32)
        for (i in pVPre.indices) if (pVPre[i] > 1e-6) actIdxList.add(i)
        val nAct = actIdxList.size
        if (nAct == 0) return null
        val actIdx = IntArray(nAct) { actIdxList[it] }
        val vEff = DoubleArray(nAct) {
            val va = vGrid[actIdx[it]]
            if (isCross) (va * va) / vCur else va
        }
        val logPvAct = DoubleArray(nAct) { ln(pVPre[actIdx[it]]) }

        val lseSw = logSumExp(seqLogW)
        var topC = 0
        var topSp = -1.0
        for (ci in 0 until C) {
            val p = exp(seqLogW[ci] - lseSw)
            if (p > topSp) { topSp = p; topC = ci }
        }

        val rOut = yObs / c.YAW_OUTLIER_SD
        val outTerm = c.YAW_OUTLIER * exp(-0.5 * rOut * rOut) * (invS2Pi / c.YAW_OUTLIER_SD)
        val spreadScale = c.YAW_SPREAD_SCALE * sqrt(c.K_INIT / max(K, 1))
        val sigMax = pyr.levels.last()
        val dl = DoubleArray(C * K)
        var facV: DoubleArray? = null
        val qOut = CurvaturePyramid.QueryOut()
        val sPhone = DoubleArray(K)
        val wRel = DoubleArray(K)
        val vals = DoubleArray(nAct)

        for (ci in 0 until C) {
            val d = seqD[ci]
            val sign = if (d == 0) 1.0 else -1.0
            val base = ci * K
            var meanC = 0.0
            for (ki in 0 until K) {
                val spk = sign * (uTrain[base + ki] + deltaP[base + ki])
                sPhone[ki] = spk
                val wr = exp(logWRel[base + ki])
                wRel[ki] = wr
                meanC += wr * spk
            }
            var varC = 0.0
            for (ki in 0 until K) {
                val diff = sPhone[ki] - meanC
                varC += wRel[ki] * diff * diff
            }
            val stdC = sqrt(max(varC, 0.0))
            val sigmaC = min(max(spreadScale * stdC, 0.0), sigMax)

            val checkFb = doYawFb && !isCross && ci == topC && topSp > 0.9 && stdC < 100.0
            var absKmSum = 0.0
            val fbBuf = if (checkFb) DoubleArray(K * nAct) else null

            for (ki in 0 until K) {
                pyr.queryInto(d, sPhone[ki], sigmaC, qOut)
                val sdI = hypot(ySd, qOut.ks * vCur)
                if (checkFb) absKmSum += wRel[ki] * abs(qOut.km)
                var mx = Double.NEGATIVE_INFINITY
                for (a in 0 until nAct) {
                    val ll = yawLogLik(yObs, qOut.km * vEff[a], sdI, yWt, outTerm)
                    if (fbBuf != null) fbBuf[ki * nAct + a] = ll
                    val v = ll + logPvAct[a]
                    vals[a] = v
                    if (v > mx) mx = v
                }
                var sum = 0.0
                for (a in 0 until nAct) sum += exp(vals[a] - mx)
                dl[base + ki] = mx + ln(sum)
            }

            if (checkFb && fbBuf != null && absKmSum > c.YAW_FEEDBACK_MIN_CURV) {
                val logLAct = DoubleArray(nAct)
                var maxL = Double.NEGATIVE_INFINITY
                for (a in 0 until nAct) {
                    var mx = Double.NEGATIVE_INFINITY
                    for (ki in 0 until K) {
                        val v = fbBuf[ki * nAct + a] + logWRel[base + ki]
                        if (v > mx) mx = v
                    }
                    var sum = 0.0
                    for (ki in 0 until K) sum += exp(fbBuf[ki * nAct + a] + logWRel[base + ki] - mx)
                    val la = mx + ln(sum)
                    logLAct[a] = la
                    if (la > maxL) maxL = la
                }
                val fv = DoubleArray(1 + nV)
                for (a in 0 until nAct) fv[actIdx[a]] = exp(logLAct[a] - maxL)
                facV = fv
            }
        }

        reweight(dl)
        return facV
    }

    fun scoreHeading(hObs: Double) {
        val dl = DoubleArray(C * K)
        val invSd = 1.0 / c.HEADING_SD
        val pBad = c.HEADING_P_BAD
        val keep = 1.0 - pBad
        for (ci in 0 until C) {
            val d = seqD[ci]
            val sign = if (d == 0) 1.0 else -1.0
            val base = ci * K
            for (ki in 0 until K) {
                val idx = base + ki
                val sPhone = sign * (uTrain[idx] + deltaP[idx])
                val hPred = pyr.headingDeg(d, sPhone)
                var diff = (hObs - hPred + 180.0) % 360.0
                if (diff < 0.0) diff += 360.0
                diff -= 180.0
                val z = diff * invSd
                val z2 = z * z
                val cnt = hCnt[idx] + 1.0
                hCnt[idx] = cnt
                val alphaH = 1.0 / min(cnt, c.HEADING_EMA_MAX_N)
                val ema = (1.0 - alphaH) * hEmaZ2[idx] + alphaH * z2
                hEmaZ2[idx] = ema
                val likeH = exp(-0.5 * ema)
                val lHead = ln(keep * likeH * expHeadVsAny + pBad)
                dl[idx] = lHead - hApplied[idx]
                hApplied[idx] = lHead
            }
        }
        reweight(dl)
    }

    fun scorePassingAndTerminus() {
        val nSt = tbl.nSt
        val M = tbl.M
        val newLwp = DoubleArray(M)
        while (true) {
            var anyCrossed = false
            val dl = DoubleArray(C * K)
            for (ci in 0 until C) {
                val d = seqD[ci]
                val base = ci * K
                for (ki in 0 until K) {
                    val idx = base + ki
                    val nxt = passOrd[idx] + 1
                    if (nxt < nSt && uTrain[idx] > tbl.uStand[d][nxt] + c.PASS_MARGIN_M) {
                        anyCrossed = true
                        passOrd[idx] = nxt
                        val pBase = idx * M
                        var mx = Double.NEGATIVE_INFINITY
                        for (m in 0 until M) {
                            val v = logWPat[pBase + m] + tbl.perOrdSkip[m][nxt] + if (nxt > tbl.patLastOrd[m]) -20.0 else 0.0
                            newLwp[m] = v
                            if (v > mx) mx = v
                        }
                        if (mx.isFinite()) {
                            var s = 0.0
                            for (m in 0 until M) s += exp(newLwp[m] - mx)
                            val lse = mx + ln(s)
                            for (m in 0 until M) logWPat[pBase + m] = newLwp[m] - lse
                            dl[idx] = lse
                        } else {
                            dl[idx] = -1e9
                        }
                    }
                }
            }
            if (!anyCrossed) break
            reweight(dl)
        }

        var anyPast = false
        val dlEnd = DoubleArray(C * K)
        for (ci in 0 until C) {
            val d = seqD[ci]
            val base = ci * K
            for (ki in 0 until K) {
                val idx = base + ki
                var pastThis = false
                for (m in 0 until M) {
                    if (tbl.patDir[m] == d && uTrain[idx] > tbl.uStand[d][tbl.patLastOrd[m]] + c.TERMINUS_OVERSHOOT_M) {
                        pastThis = true
                        break
                    }
                }
                if (pastThis) {
                    anyPast = true
                    val pBase = idx * M
                    var mx = Double.NEGATIVE_INFINITY
                    for (m in 0 until M) {
                        val pen = if (tbl.patDir[m] == d && uTrain[idx] > tbl.uStand[d][tbl.patLastOrd[m]] + c.TERMINUS_OVERSHOOT_M) -0.5 else 0.0
                        val v = logWPat[pBase + m] + pen
                        newLwp[m] = v
                        if (v > mx) mx = v
                    }
                    if (mx.isFinite()) {
                        var s = 0.0
                        for (m in 0 until M) s += exp(newLwp[m] - mx)
                        val lse = mx + ln(s)
                        for (m in 0 until M) logWPat[pBase + m] = newLwp[m] - lse
                        dlEnd[idx] = lse
                    } else {
                        dlEnd[idx] = -1e9
                    }
                }
            }
        }
        if (anyPast) reweight(dlEnd)
    }

    private fun stopMatchLogLik(errM: Double, legM: Double): Double {
        val sd = max(c.STOP_CORE_MIN_SD_M, c.STOP_CORE_REL_SD * legM)
        val b = max(c.STOP_TAIL_MIN_B_M, c.STOP_TAIL_REL_B * legM)
        val z = errM / sd
        val core = logCoreW - 0.5 * z * z - ln(sd * sqrt(2.0 * PI))
        val tail = logTailW - abs(errM) / b - ln(2.0 * b)
        val lr = logAddExp(core, tail) + tbl.logLAvg
        return logAddExp(lr, logUnexpStop)
    }

    fun expandStop(isChime: Boolean, onlineSilent: Boolean, appendPath: Boolean, rng: PFRng) {
        if (!hasMovedMinLeg()) return
        val nSt = tbl.nSt
        val M = tbl.M
        val nOpts = nSt + 1
        val llOpts = DoubleArray(C * K * nOpts) { Double.NEGATIVE_INFINITY }
        val logInc = DoubleArray(C * nOpts) { Double.NEGATIVE_INFINITY }
        val candSw = DoubleArray(C * nOpts) { Double.NEGATIVE_INFINITY }
        var maxSw = Double.NEGATIVE_INFINITY
        val logPSilent = ln(c.P_SILENT_STOP)
        val log1mPSilent = ln1p(-c.P_SILENT_STOP)
        val tmpP = DoubleArray(M)

        for (ci in 0 until C) {
            val d = seqD[ci]
            val vo = visOrd[ci]
            val uVis = tbl.uStand[d][vo]
            val base = ci * K
            for (ki in 0 until K) {
                val idx = base + ki
                val u = uTrain[idx]
                val moved = (u - uVis) > c.MIN_LEG_M
                val oBase = idx * nOpts
                val pBase = idx * M
                val po = passOrd[idx]
                if (!moved) {
                    llOpts[oBase + nSt] = 0.0
                    continue
                }
                var anyNear = false
                for (o in (vo + 1) until nSt) {
                    val uSt = tbl.uStand[d][o]
                    val err = u - uSt
                    if (onlineSilent) {
                        if (abs(err) > c.SILENT_STOP_TOL_M || po >= o) continue
                        anyNear = true
                    } else if (!isChime) {
                        if (po >= o) continue
                    }
                    var mxP = Double.NEGATIVE_INFINITY
                    for (m in 0 until M) {
                        var ds = tbl.csOm1[m][o] - tbl.cumSkip[m][po]
                        if (!isChime && ds > 0.0) ds = 0.0
                        val v = logWPat[pBase + m] + ds + tbl.unservedPen[m][o]
                        tmpP[m] = v
                        if (v > mxP) mxP = v
                    }
                    val llPat = if (mxP.isFinite()) {
                        var s = 0.0
                        for (m in 0 until M) s += exp(tmpP[m] - mxP)
                        mxP + ln(s)
                    } else {
                        Double.NEGATIVE_INFINITY
                    }
                    llOpts[oBase + o] = if (onlineSilent) {
                        logPSilent + llPat
                    } else {
                        stopMatchLogLik(err, max(uSt - uVis, 100.0)) + llPat
                    }
                }
                llOpts[oBase + nSt] = if (onlineSilent) (if (anyNear) log1mPSilent else 0.0) else logOff
            }

            for (opt in 0 until nOpts) {
                var mx = Double.NEGATIVE_INFINITY
                for (ki in 0 until K) {
                    val v = logWRel[base + ki] + llOpts[(base + ki) * nOpts + opt]
                    if (v > mx) mx = v
                }
                val li = if (mx.isFinite()) {
                    var s = 0.0
                    for (ki in 0 until K) s += exp(logWRel[base + ki] + llOpts[(base + ki) * nOpts + opt] - mx)
                    mx + ln(s)
                } else {
                    Double.NEGATIVE_INFINITY
                }
                logInc[ci * nOpts + opt] = li
                val sw = seqLogW[ci] + li
                candSw[ci * nOpts + opt] = sw
                if (sw > maxSw) maxSw = sw
            }
        }
        if (!maxSw.isFinite()) return

        var realMass = 0.0
        var falseMass = 0.0
        for (ci in 0 until C) {
            for (opt in 0 until nSt) {
                val sw = candSw[ci * nOpts + opt]
                if (sw.isFinite()) realMass += exp(sw - maxSw)
            }
            val swF = candSw[ci * nOpts + nSt]
            if (swF.isFinite()) falseMass += exp(swF - maxSw)
        }
        if (realMass + falseMass > 0.0) lastPReal = realMass / (realMass + falseMass)

        val thresh = maxSw - c.CLUSTER_PRUNE_NATS
        class Member(val pc: Int, val opt: Int, val sw: Double)
        val byKey = HashMap<Int, ArrayList<Member>>()
        for (ci in 0 until C) {
            val d = seqD[ci]
            var pBest = Double.NEGATIVE_INFINITY
            for (opt in 0 until nOpts) {
                val li = logInc[ci * nOpts + opt]
                if (li > pBest) pBest = li
            }
            val pThresh = pBest - c.ONLINE_CHILD_PRUNE_NATS
            for (opt in 0 until nOpts) {
                val sw = candSw[ci * nOpts + opt]
                if (!sw.isFinite() || sw < thresh || logInc[ci * nOpts + opt] < pThresh) continue
                val tgtO = if (opt < nSt) opt else visOrd[ci]
                byKey.getOrPut(d * nSt + tgtO) { ArrayList() }.add(Member(ci, opt, sw))
            }
        }
        class Group(val totSw: Double, val d: Int, val tgtO: Int, val members: List<Member>)
        val merged = byKey.entries.map { (key, ms) ->
            Group(logSumExp(DoubleArray(ms.size) { ms[it].sw }), key / nSt, key % nSt, ms)
        }.sortedByDescending { it.totSw }
        if (merged.isEmpty()) return
        val topSw = merged[0].totSw
        val groups = merged.filter { it.totSw >= topSw - c.CLUSTER_PRUNE_NATS }.take(52)
        val cNew = groups.size
        val kNew = min(c.K_MAX_CLUSTER.toInt(), max(1, c.N_TOTAL.toInt() / cNew))

        val u0 = rng.uniform()
        val uSys = DoubleArray(kNew) { (it + u0) / kNew }
        val jitter = DoubleArray(kNew) { rng.gaussian() * c.DELTA_RESAMPLE_JITTER_M }
        val snapEps = DoubleArray(kNew) { rng.gaussian() * c.SPOT_SNAP_SD_M }

        val nD = IntArray(cNew)
        val nVo = IntArray(cNew)
        val nSw = DoubleArray(cNew)
        val nBestPath = ArrayList<IntArray>(cNew)
        val nU = DoubleArray(cNew * kNew)
        val nDel = DoubleArray(cNew * kNew)
        val nSc = DoubleArray(cNew * kNew) { 1.0 }
        val nPo = IntArray(cNew * kNew)
        val nLwp = DoubleArray(cNew * kNew * M) { Double.NEGATIVE_INFINITY }
        val nHe = DoubleArray(cNew * kNew)
        val nHc = DoubleArray(cNew * kNew)
        val nHa = DoubleArray(cNew * kNew)

        fun updatedPat(srcIdx: Int, opt: Int, po: Int, dstOff: Int) {
            val srcOff = srcIdx * M
            if (opt < nSt) {
                var mx = Double.NEGATIVE_INFINITY
                for (m in 0 until M) {
                    var ds = tbl.csOm1[m][opt] - tbl.cumSkip[m][po]
                    if (!isChime && ds > 0.0) ds = 0.0
                    val v = logWPat[srcOff + m] + ds + tbl.unservedPen[m][opt]
                    nLwp[dstOff + m] = v
                    if (v > mx) mx = v
                }
                if (mx.isFinite()) {
                    var s = 0.0
                    for (m in 0 until M) s += exp(nLwp[dstOff + m] - mx)
                    val lse = mx + ln(s)
                    for (m in 0 until M) nLwp[dstOff + m] -= lse
                }
            } else {
                for (m in 0 until M) nLwp[dstOff + m] = logWPat[srcOff + m]
            }
        }

        for ((ni, grp) in groups.withIndex()) {
            nD[ni] = grp.d; nVo[ni] = grp.tgtO; nSw[ni] = grp.totSw
            val bestM = grp.members.maxBy { it.sw }
            nBestPath.add(
                if (appendPath) {
                    val prev = bestPath[bestM.pc]
                    val stTok = if (bestM.opt < nSt) tbl.stOf[grp.d][bestM.opt] else -1
                    IntArray(prev.size + 1) { if (it < prev.size) prev[it] else stTok }
                } else {
                    bestPath[bestM.pc]
                },
            )
            val outBase = ni * kNew
            if (grp.members.size == 1) {
                val m0 = grp.members[0]
                val pc = m0.pc
                val opt = m0.opt
                val srcBase = pc * K
                val lw = DoubleArray(K) { logWRel[srcBase + it] + llOpts[(srcBase + it) * nOpts + opt] }
                val pick = systematicPick(lw, uSys)
                val uSnap = if (opt < nSt) tbl.uStand[grp.d][opt] else 0.0
                for (ki in 0 until kNew) {
                    val src = srcBase + pick[ki]
                    val dst = outBase + ki
                    nDel[dst] = min(max(deltaP[src] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                    nSc[dst] = scaleP[src]; nHe[dst] = hEmaZ2[src]; nHc[dst] = hCnt[src]; nHa[dst] = hApplied[src]
                    if (opt < nSt) {
                        nU[dst] = uSnap + snapEps[ki]; nPo[dst] = opt
                    } else {
                        nU[dst] = uTrain[src]; nPo[dst] = passOrd[src]
                    }
                    updatedPat(src, opt, passOrd[src], dst * M)
                }
            } else {
                val nM = grp.members.size
                val poolLw = DoubleArray(nM * K)
                for ((mi, mem) in grp.members.withIndex()) {
                    val srcBase = mem.pc * K
                    val pOff = mi * K
                    for (ki in 0 until K) {
                        poolLw[pOff + ki] = seqLogW[mem.pc] + logWRel[srcBase + ki] + llOpts[(srcBase + ki) * nOpts + mem.opt]
                    }
                }
                val pick = systematicPick(poolLw, uSys)
                val anySnap = grp.members.any { it.opt < nSt }
                for (ki in 0 until kNew) {
                    val pIdx = pick[ki]
                    val mem = grp.members[pIdx / K]
                    val src = mem.pc * K + (pIdx % K)
                    val dst = outBase + ki
                    nDel[dst] = min(max(deltaP[src] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                    nSc[dst] = scaleP[src]; nHe[dst] = hEmaZ2[src]; nHc[dst] = hCnt[src]; nHa[dst] = hApplied[src]
                    if (mem.opt < nSt) {
                        nU[dst] = tbl.uStand[grp.d][mem.opt] + if (anySnap) snapEps[ki] else 0.0
                        nPo[dst] = mem.opt
                    } else {
                        nU[dst] = uTrain[src] + if (anySnap) snapEps[ki] else 0.0
                        nPo[dst] = passOrd[src]
                    }
                    updatedPat(src, mem.opt, passOrd[src], dst * M)
                }
            }
        }

        val swNorm = logSumExp(nSw)
        for (i in 0 until cNew) nSw[i] -= swNorm
        C = cNew; K = kNew
        seqD = nD; visOrd = nVo; seqLogW = nSw; bestPath = nBestPath
        uTrain = nU; deltaP = nDel; scaleP = nSc; passOrd = nPo
        logWPat = nLwp; logWRel = DoubleArray(cNew * kNew) { -ln(kNew.toDouble()) }
        hEmaZ2 = nHe; hCnt = nHc; hApplied = nHa
    }

    fun normalizeAndResample(doResample: Boolean, allowResize: Boolean, rng: PFRng) {
        val swMax = seqLogW.maxOrNull() ?: Double.NEGATIVE_INFINITY
        if (!swMax.isFinite()) {
            val v = -ln(max(C, 1).toDouble())
            seqLogW.fill(v)
        } else {
            val lse = logSumExp(seqLogW)
            for (i in 0 until C) seqLogW[i] -= lse
        }
        if (!doResample) return

        val M = tbl.M
        val maxSw = seqLogW.max()
        val thresh = maxSw - c.CLUSTER_PRUNE_NATS
        val aliveList = ArrayList<Int>(C)
        for (ci in 0 until C) if (seqLogW[ci].isFinite() && seqLogW[ci] >= thresh) aliveList.add(ci)
        if (aliveList.isEmpty()) {
            var best = 0
            for (ci in 1 until C) if (seqLogW[ci] > seqLogW[best]) best = ci
            aliveList.add(best)
        }
        if (aliveList.size < C) {
            val cNew = aliveList.size
            val nD = IntArray(cNew)
            val nVo = IntArray(cNew)
            val nSw = DoubleArray(cNew)
            val nBp = ArrayList<IntArray>(cNew)
            val nU = DoubleArray(cNew * K)
            val nDel = DoubleArray(cNew * K)
            val nSc = DoubleArray(cNew * K)
            val nRel = DoubleArray(cNew * K)
            val nHe = DoubleArray(cNew * K)
            val nHc = DoubleArray(cNew * K)
            val nHa = DoubleArray(cNew * K)
            val nPo = IntArray(cNew * K)
            val nLwp = DoubleArray(cNew * K * M)
            for ((ni, oi) in aliveList.withIndex()) {
                nD[ni] = seqD[oi]; nVo[ni] = visOrd[oi]; nSw[ni] = seqLogW[oi]; nBp.add(bestPath[oi])
                val ob = oi * K
                val nb = ni * K
                for (ki in 0 until K) {
                    nU[nb + ki] = uTrain[ob + ki]; nDel[nb + ki] = deltaP[ob + ki]
                    nSc[nb + ki] = scaleP[ob + ki]; nPo[nb + ki] = passOrd[ob + ki]
                    nRel[nb + ki] = logWRel[ob + ki]
                    nHe[nb + ki] = hEmaZ2[ob + ki]; nHc[nb + ki] = hCnt[ob + ki]; nHa[nb + ki] = hApplied[ob + ki]
                }
                System.arraycopy(logWPat, ob * M, nLwp, nb * M, K * M)
            }
            val lse = logSumExp(nSw)
            for (i in 0 until cNew) nSw[i] -= lse
            C = cNew; seqD = nD; visOrd = nVo; seqLogW = nSw; bestPath = nBp
            uTrain = nU; deltaP = nDel; scaleP = nSc; passOrd = nPo
            logWPat = nLwp; logWRel = nRel; hEmaZ2 = nHe; hCnt = nHc; hApplied = nHa
        }

        val kTgt = if (allowResize) min(c.K_MAX_CLUSTER.toInt(), max(1, c.N_TOTAL.toInt() / C)) else K
        if (kTgt != K) {
            val u0 = rng.uniform()
            val uSys = DoubleArray(kTgt) { (it + u0) / kTgt }
            val jitter = DoubleArray(kTgt) { rng.gaussian() * c.DELTA_RESAMPLE_JITTER_M }
            val nU = DoubleArray(C * kTgt)
            val nDel = DoubleArray(C * kTgt)
            val nSc = DoubleArray(C * kTgt)
            val nHe = DoubleArray(C * kTgt)
            val nHc = DoubleArray(C * kTgt)
            val nHa = DoubleArray(C * kTgt)
            val nPo = IntArray(C * kTgt)
            val nLwp = DoubleArray(C * kTgt * M)
            for (ci in 0 until C) {
                val ob = ci * K
                val nb = ci * kTgt
                val pick = systematicPick(logWRel.copyOfRange(ob, ob + K), uSys)
                for (ki in 0 until kTgt) {
                    val s = ob + pick[ki]
                    val d = nb + ki
                    nU[d] = uTrain[s]
                    nDel[d] = min(max(deltaP[s] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                    nSc[d] = scaleP[s]; nPo[d] = passOrd[s]
                    nHe[d] = hEmaZ2[s]; nHc[d] = hCnt[s]; nHa[d] = hApplied[s]
                    System.arraycopy(logWPat, s * M, nLwp, d * M, M)
                }
            }
            K = kTgt
            uTrain = nU; deltaP = nDel; scaleP = nSc; passOrd = nPo
            logWPat = nLwp; logWRel = DoubleArray(C * kTgt) { -ln(kTgt.toDouble()) }
            hEmaZ2 = nHe; hCnt = nHc; hApplied = nHa
            return
        }

        val lowEss = ArrayList<Int>()
        val essThresh = c.ESS_RATIO * K
        for (ci in 0 until C) {
            val base = ci * K
            var s2 = 0.0
            for (ki in 0 until K) {
                val w = exp(logWRel[base + ki])
                s2 += w * w
            }
            if (1.0 / max(s2, 1e-30) < essThresh) lowEss.add(ci)
        }
        if (lowEss.isEmpty()) return
        val u0 = rng.uniform()
        val uSys = DoubleArray(K) { (it + u0) / K }
        val jitter = DoubleArray(K) { rng.gaussian() * c.DELTA_RESAMPLE_JITTER_M }
        val logInvK = -ln(K.toDouble())
        val tmpU = DoubleArray(K)
        val tmpDel = DoubleArray(K)
        val tmpSc = DoubleArray(K)
        val tmpHe = DoubleArray(K)
        val tmpHc = DoubleArray(K)
        val tmpHa = DoubleArray(K)
        val tmpPo = IntArray(K)
        val tmpLwp = DoubleArray(K * M)
        for (ci in lowEss) {
            val base = ci * K
            val pick = systematicPick(logWRel.copyOfRange(base, base + K), uSys)
            for (ki in 0 until K) {
                val s = base + pick[ki]
                tmpU[ki] = uTrain[s]
                tmpDel[ki] = min(max(deltaP[s] + jitter[ki], -c.DELTA_MAX_M), c.DELTA_MAX_M)
                tmpSc[ki] = scaleP[s]; tmpPo[ki] = passOrd[s]
                tmpHe[ki] = hEmaZ2[s]; tmpHc[ki] = hCnt[s]; tmpHa[ki] = hApplied[s]
                System.arraycopy(logWPat, s * M, tmpLwp, ki * M, M)
            }
            for (ki in 0 until K) {
                val d = base + ki
                uTrain[d] = tmpU[ki]; deltaP[d] = tmpDel[ki]; scaleP[d] = tmpSc[ki]; passOrd[d] = tmpPo[ki]
                hEmaZ2[d] = tmpHe[ki]; hCnt[d] = tmpHc[ki]; hApplied[d] = tmpHa[ki]
                logWRel[d] = logInvK
            }
            System.arraycopy(tmpLwp, 0, logWPat, base * M, K * M)
        }
    }

    companion object {
        private fun systematicPick(logWeights: DoubleArray, uSys: DoubleArray): IntArray {
            val n = logWeights.size
            val lse = logSumExp(logWeights)
            val cdf = DoubleArray(n)
            var sum = 0.0
            for (i in 0 until n) {
                sum += if (lse.isFinite()) exp(logWeights[i] - lse) else 1.0 / n
                cdf[i] = sum
            }
            if (sum > 0.0) for (i in 0 until n) cdf[i] /= sum
            cdf[n - 1] = 1.0
            val out = IntArray(uSys.size)
            var j = 0
            for (i in uSys.indices) {
                val u = uSys[i]
                while (j < n - 1 && cdf[j] < u) j += 1
                out[i] = j
            }
            return out
        }
    }
}

/** Deterministic xoshiro256** PRNG with Box-Muller Gaussians. */
class PFRng private constructor(
    private var s0: Long,
    private var s1: Long,
    private var s2: Long,
    private var s3: Long,
    private var spare: Double?,
) {
    constructor(seed: Long) : this(0L, 0L, 0L, 0L, null) {
        var z = seed
        fun next(): Long {
            z += 0x9E3779B97F4A7C15uL.toLong()
            var x = z
            x = (x xor (x ushr 30)) * 0xBF58476D1CE4E5B9uL.toLong()
            x = (x xor (x ushr 27)) * 0x94D049BB133111EBuL.toLong()
            return x xor (x ushr 31)
        }
        s0 = next(); s1 = next(); s2 = next(); s3 = next()
    }

    fun copy() = PFRng(s0, s1, s2, s3, spare)

    private fun next(): Long {
        val result = java.lang.Long.rotateLeft(s1 * 5, 7) * 9
        val t = s1 shl 17
        s2 = s2 xor s0; s3 = s3 xor s1; s1 = s1 xor s2; s0 = s0 xor s3
        s2 = s2 xor t
        s3 = java.lang.Long.rotateLeft(s3, 45)
        return result
    }

    fun uniform(): Double = (next() ushr 11).toDouble() * (1.0 / (1L shl 53))

    fun gaussian(): Double {
        spare?.let { spare = null; return it }
        val u1 = max(uniform(), 1e-300)
        val u2 = uniform()
        val r = sqrt(-2.0 * ln(u1))
        spare = r * sin(2.0 * PI * u2)
        return r * cos(2.0 * PI * u2)
    }
}

fun logAddExp(a: Double, b: Double): Double {
    val m = max(a, b)
    return if (m == Double.NEGATIVE_INFINITY) Double.NEGATIVE_INFINITY else m + ln(exp(a - m) + exp(b - m))
}

fun logSumExp(x: DoubleArray): Double {
    val m = x.maxOrNull() ?: Double.NEGATIVE_INFINITY
    if (!m.isFinite()) return m
    var sum = 0.0
    for (v in x) sum += exp(v - m)
    return m + ln(sum)
}
