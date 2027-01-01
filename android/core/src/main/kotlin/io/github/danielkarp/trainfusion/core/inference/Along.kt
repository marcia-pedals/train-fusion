package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * What the tracker believes, for showing. It is in the gyro frame, on the tracker's own
 * horizontal basis; [screen] turns it onto the phone's screen for an attitude of the phone,
 * so that the dial can follow the phone between beliefs ([LiveDial]).
 * A port of ios/TrainRecorder/Inference/Along.swift's AccelDial.
 */
data class AccelDial(
    /**
     * P(the reading for a train speeding up is at the angle `turned + 2 pi k / count` on the
     * basis), per k: all in one direction once the train's heading is believed, in two
     * opposite ones while only its axis is, else the same in every direction.
     */
    val belief: DoubleArray,
    val turned: Double,
    /** The basis, and the reading's direction at rest (down), in the gyro frame. */
    val e1: Vec3, val e2: Vec3, val down: Vec3,
    /** g in m/s^2: a reading r (g, gyro frame) is (g r . e1, g r . e2) on the basis. */
    val g: Double,
    /** The reading the model last took, m/s^2 on the basis, about the zero believed. */
    val reading: Vec2,
    /** How well the zero is known: its covariance on the basis (xx, xy, yy), (m/s^2)^2. */
    val zero: Vec3,
    /**
     * On the basis, the reading's direction for a train speeding up: either end of the axis
     * once that is known; the end that is forward's once that is.
     */
    val axis: Vec2? = null,
    val forward: Vec2? = null,
    /** The phone's attitude in the gyro frame when this was believed, and when that was (seconds into the recording). */
    val attitude: Quat,
    val time: Double,
) {
    /**
     * The dial as if the screen were a window onto the floor: 2-vectors are horizontal ones,
     * x to the right of the screen and y to its top, so a direction drawn on the screen points
     * the way it points in the train, however the phone is turned.
     */
    class Screen(
        /** Direction k of the belief is at the angle `first + sense * 2 pi k / count`, anticlockwise from x: the train's front, if k is right. */
        val first: Double, val sense: Double,
        val zero: Vec3,
        val axis: Vec2?, val forward: Vec2?,
        /** From the basis to the screen: a reading there is this acceleration here. */
        val m: Mat2,
    )

    /** attitude: the phone's in the gyro frame. */
    fun screen(attitude: Quat): Screen {
        // The screen's two directions, in the gyro frame, with the phone laid flat by the
        // smallest turn that does it (so the top of a phone on its side stays where it
        // points, and the top of one held upright goes away from whoever holds it).
        val out3 = attitude.rotate(Vec3(0.0, 0.0, 1.0))
        val axis3 = out3 cross -down
        val near = 1 + (out3 dot -down)
        fun flat(v: Vec3): Vec3 {
            if (near <= 0.05) return v  // (face down: as it is)
            val t = axis3 cross v
            return v + t + (axis3 cross t) / near
        }
        var top = flat(attitude.rotate(Vec3(0.0, 1.0, 0.0)))
        top -= down * (top dot down)
        top = if (top.length > 1e-3) top / top.length else e1
        val right = -(top cross down)
        // the phone reads the negative of the train's acceleration, so (x, y) on (e1, e2) is
        // the acceleration -(x e1 + y e2)
        val m = Mat2.columns(-Vec2(e1 dot right, e1 dot top), -Vec2(e2 dot right, e2 dot top))
        val p = Mat2.columns(Vec2(zero.x, zero.y), Vec2(zero.y, zero.z))
        val z = m * p * m.transpose
        val step = 2 * PI / max(belief.size, 1)
        val d0 = m * Vec2(cos(turned), sin(turned))
        val d1 = m * Vec2(cos(turned + step), sin(turned + step))
        return Screen(
            first = atan2(d0.y, d0.x), sense = if (d0.x * d1.y - d0.y * d1.x > 0) 1.0 else -1.0,
            zero = Vec3(z.a, z.b, z.d), axis = axis?.let { m * it }, forward = forward?.let { m * it }, m = m,
        )
    }

    override fun equals(other: Any?) = this === other
    override fun hashCode() = System.identityHashCode(this)
}

/** The constants of model/along.py, out of model.json once. */
class AlongConstants(c: Map<String, Double>) {
    val g = c.getValue("G")
    val accelSd = c.getValue("ACCEL_SD")  // m/s^2; and per rad/s of turning
    val accelSdPerRad = c.getValue("ACCEL_SD_PER_RAD_S")
    val zeroWalk = c.getValue("ZERO_WALK")
    val zeroWalkHeld = c.getValue("ZERO_WALK_HELD")
    val zeroWalkPerRad = c.getValue("ZERO_WALK_PER_RAD")
    val zeroSdPerRad = c.getValue("ZERO_SD_PER_RAD_S")
    val zeroStartSd = c.getValue("ZERO_START_SD")
    val maxDv = c.getValue("MAX_DV")
    val maxBrakeDv = c.getValue("MAX_BRAKE_DV")
    val ringMaxBrakeDv = c.getValue("RING_MAX_BRAKE_DV")
    val holdAnchorSd = c.getValue("HOLD_ANCHOR_SD")
    val holdAnchorMinS = c.getValue("HOLD_ANCHOR_MIN_S").toInt()
    val holdAnchorTrimS = c.getValue("HOLD_ANCHOR_TRIM_S").toInt()
    val holdSwayMaxDbRest = c.getValue("HOLD_SWAY_MAX_DB_REST")
    val holdSwayMaxDbHeld = c.getValue("HOLD_SWAY_MAX_DB_HELD")
    val calmTurning = c.getValue("CALM_TURNING")
    val fastV = c.getValue("FAST_V")
    val ringDirs = c.getValue("RING_DIRS").toInt()
    val crossMinV = c.getValue("CROSS_MIN_V")
    val crossMaxTurn = c.getValue("CROSS_MAX_TURN")
}

/** One second as the tracker and the re-projection read it. */
class AlongSecond(
    val acc: Vec3,  // mean specific force in the gyro frame, g
    val liveQ: Quat,  // the phone's attitude in it at the second's middle
    val liveOK: Boolean,  // whether that frame can be used yet
    val sway: Mat3,  // the carbody's sway in it (Frame.swayCov)
    val turning: Double,  // rad/s rms
    val phone: Int, val phoneBefore: Int,  // resting, held, handled: this second and the one before
    val turnedBy: Quat?,  // how the attitude turned from the second before to this one; null in the first
    // door chimes: a strong one for this second and the one before
    val opening: Boolean, val closing: Boolean,
)

private fun square(x: Double) = x * x
private fun clamp(x: Double, limit: Double) = min(max(x, -limit), limit)
private fun Vec2.rotated(a: Double): Vec2 {
    val c = cos(a)
    val s = sin(a)
    return Vec2(c * x - s * y, s * x + c * y)
}

/**
 * The train's along-track acceleration out of the phone's accelerometer in the gyro frame,
 * whatever the phone is doing: model/along.py's `Live`, step for step (a port of
 * ios/TrainRecorder/Inference/Along.swift's AlongLive).
 *
 * Each second the phone reads gravity, less the train's acceleration along its heading u,
 * plus noise. Neither gravity nor u is known beforehand:
 *  - gravity is pinned while the train certainly stands (at a door chime), and followed
 *    in between: across the track where that is straight, and along it
 *    by the bounds of what speed a train can have and on fast cruises ([cruise]);
 *  - u's axis comes from how the carbody sways (across the track),
 *    turned along curves with a resting phone's gyro; which end is forward, from pulling
 *    away from a stop and braking into one.
 * Until both are known the reading still says how much the speed changes, not which way
 * (the ring of directions). The reasons for each rule are in model/along.py and
 * model/README.md; the numbers without a name here have none there.
 *
 * [copy] copies the belief (the engine steps a copy through the seconds whose measurements
 * aren't all in yet), as Swift's value semantics do.
 */
class AlongLive private constructor(
    private val c: AlongConstants,
    private val dv: DoubleArray,  // the distinct speed changes of a step, m/s^2
    private val eps: Double, private val outVar: Double,  // share and variance of readings that say nothing
) {
    private var realIdx = IntArray(0)  // the speed changes a train can make (-MAX_BRAKE_DV <= dv <= MAX_DV)
    private var ringIdx = IntArray(0)  // pre-lock 2-D ring (-RING_MAX_BRAKE_DV <= dv <= MAX_DV)
    private var allIdx = IntArray(0)
    private var ring = emptyList<Vec2>()

    // gravity (g), its variance along and across the track ((m/s^2)^2), and the horizontal basis about it
    var gHat = Vec3()  // the zero's estimate, in the gyro frame, g
        private set
    private var pinned = false
    var P = 0.0
        private set
    private var pLat = 0.0
    private var e1 = Vec3()
    private var e2 = Vec3()

    // the axis: the sway's direction as a doubled angle, accumulated, and its weight
    private var nem = Vec2()
    private var nemW = 0.0
    private var axis: Vec2? = null
    private var sign = 0.0  // > 0: forward is along `axis`
    private var early = Vec2()  // forward, from departures and braking

    // stops
    private var inStop = false
    private var sinceStop = 999
    private var burstS = 0
    private var burstRun = 0
    private var fastSinceStop = false
    private var seenFirstStop = false
    var chimeStops = 0
        private set
    private var stopSum = Vec3()  // the calm readings of this stop
    private var stopCount = 0
    private var recent = emptyList<Vec3>()  // the latest calm readings since the last one
    private var lastStopG: Vec3? = null
    private var lastStopT = 0
    private var legTurn = 0.0
    private var drift = Vec3()  // g per second, stop to stop, of a held phone
    private var vImu = 0.0  // the readings' sum since the last stop, m/s

    /** The latest step: its reading on the basis, m/s^2, about the gravity believed, ... */
    private var y = Vec2()

    /** ... along the heading, ... */
    var reading = 0.0
        private set

    /** ... whether the heading and gravity were both known, and whether the train stood at a chime. */
    var locked = false
        private set
    var isStop = false
        private set
    private var heading: Vec2? = null  // the train's, on the basis; null: not known

    /** The heading as a unit vector in the gyro frame, null while not known. */
    var uFrame: Vec3? = null
        private set

    fun copy(): AlongLive {
        val o = AlongLive(c, dv, eps, outVar)
        o.realIdx = realIdx; o.ringIdx = ringIdx; o.allIdx = allIdx; o.ring = ring
        o.gHat = gHat; o.pinned = pinned; o.P = P; o.pLat = pLat; o.e1 = e1; o.e2 = e2
        o.nem = nem; o.nemW = nemW; o.axis = axis; o.sign = sign; o.early = early
        o.inStop = inStop;
        o.sinceStop = sinceStop; o.burstS = burstS; o.burstRun = burstRun
        o.fastSinceStop = fastSinceStop; o.seenFirstStop = seenFirstStop; o.chimeStops = chimeStops
        o.stopSum = stopSum; o.stopCount = stopCount; o.recent = recent
        o.lastStopG = lastStopG; o.lastStopT = lastStopT; o.legTurn = legTurn; o.drift = drift; o.vImu = vImu
        o.y = y; o.reading = reading; o.locked = locked; o.isStop = isStop; o.heading = heading; o.uFrame = uFrame
        return o
    }

    companion object {
        /** dv: the distinct speed changes of a step. first: the first second's reading (g, in the gyro frame). */
        operator fun invoke(constants: AlongConstants, outlier: Double, sdOutlier: Double, dv: DoubleArray, first: Vec3): AlongLive {
            val o = AlongLive(constants, dv, outlier, sdOutlier * sdOutlier)
            o.realIdx = dv.indices.filter { dv[it] >= -constants.maxBrakeDv && dv[it] <= constants.maxDv }.toIntArray()
            o.ringIdx = dv.indices.filter { dv[it] >= -constants.ringMaxBrakeDv && dv[it] <= constants.maxDv }.toIntArray()
            o.allIdx = IntArray(dv.size) { it }
            o.ring = List(constants.ringDirs) {
                val a = 2 * PI * it / constants.ringDirs
                Vec2(cos(a), sin(a))
            }
            o.gHat = first
            o.P = square(constants.zeroStartSd)
            o.pLat = o.P
            val b = basis(first, null)
            o.e1 = b.e1
            o.e2 = b.e2
            return o
        }

        private class Basis(val up: Vec3, val e1: Vec3, val e2: Vec3)

        /** The horizontal basis about `g`: e1 as near `along` as it can be. */
        private fun basis(g: Vec3, along: Vec3?): Basis {
            val up = g / max(g.length, 1e-12)
            if (along != null) {
                val e = along - up * (along dot up)
                val l = e.length
                if (l > 0.1) return Basis(up, e / l, up cross (e / l))
            }
            var e = up cross Vec3(1.0, 0.0, 0.0)
            if (e.length < 0.1) e = up cross Vec3(0.0, 1.0, 0.0)
            e /= e.length
            return Basis(up, e, up cross e)
        }
    }

    private fun onBasis(v: Vec3) = Vec2(v dot e1, v dot e2)
    private fun inFrame(v: Vec2) = v.x * e1 + v.y * e2

    /** The heading on the basis (as model/along.py's `u` has it: x while not known). */
    val u: Vec2 get() = heading ?: Vec2(1.0, 0.0)

    /** The track's axis from the sway alone, either way round, in the gyro frame. */
    val axisFrame: Vec3? get() = axis?.let(::inFrame)

    /** Forget the axis and the heading from before boarding; gravity stays. */
    fun resetForBoarding() {
        seenFirstStop = true
        nem = Vec2(); nemW = 0.0; axis = null; sign = 0.0; early = Vec2()
        vImu = 0.0; burstS = 0; burstRun = 0; fastSinceStop = false; legTurn = 0.0
    }

    /**
     * A reading's likelihood under each speed change (any scale), and the acceleration across
     * the track (m/s^2) where it can be trusted.
     */
    class Read(val factor: DoubleArray, val across: Double?)

    /**
     * One step of the model, t -> t + 1, out of second `now` into `next`. seenDoor: the
     * filter has been sure of a door cycle by t; v, pMoving: the filter's belief at t; allDv: false when
     * the speed changes no train makes have no weight this step (no re-anchor).
     */
    fun step(t: Int, now: AlongSecond, next: AlongSecond, seenDoor: Boolean, v: Double, pMoving: Double, allDv: Boolean): Read {
        val accMid = (now.acc + next.acc) * 0.5
        val turning = max(now.turning, next.turning)
        val turn = turnBetween(now.liveQ, next.liveQ)
        val phone = now.phone
        val resting = phone == 0
        if (seenDoor && !seenFirstStop) resetForBoarding()

        val stop = now.opening || now.closing  // the train stands at a door chime

        // 1. turn what is known of the heading along the curve, with a resting phone's gyro
        var turnU = 0.0
        if (now.turnedBy != null && resting && now.phoneBefore == 0) {
            val then = now.turnedBy.rotate(e1)
            val a = atan2(then dot e2, then dot e1)
            if (abs(a) < c.crossMaxTurn) turnU = a
        }
        if (turnU != 0.0) {
            nem = nem.rotated(2 * turnU)
            axis = axis?.rotated(turnU)
            early = early.rotated(turnU)
        }
        val calm = turning < c.calmTurning
        if (!resting && pinned && !stop) gHat += drift

        // 2. gravity: pinned at a stop; before the first chime, followed on the platform
        if (stop) {
            if (!inStop) {
                inStop = true
                stopSum = Vec3()
                stopCount = 0
                if (!seenFirstStop) resetForBoarding()
                chimeStops += 1
            }
            val r = square(if (resting) 0.03 else 0.07) + square(c.zeroSdPerRad * turning)
            val k = P / (P + r)
            if (calm) {
                stopSum += now.acc
                stopCount += 1
                if (stopCount <= 5) {
                    gHat = stopSum / stopCount.toDouble()
                    P = max(r / stopCount, square(0.015))
                } else {
                    gHat = 0.8 * gHat + 0.2 * now.acc
                    P = max((1 - k) * P, square(0.015))
                }
                pinned = true
                legTurn = 0.0
                // braking into a stop points forward
                if (stopCount == 3 && recent.size >= 5) {
                    val before = recent.takeLast(10).dropLast(1)
                    var sum = Vec3()
                    for (a in before) sum += a
                    val b = onBasis((sum / before.size.toDouble() - gHat) * c.g)
                    if (b.length > 0.2) {
                        early = if (resting && (early dot b) < 0) 2.0 * b else early + b
                        axis?.let { sign += (if (resting) 5.0 else 3.0) * (b dot it) }
                    }
                }
            } else {
                gHat += k * (now.acc - gHat)
                P = max((1 - k) * P, square(0.08))
            }
            pLat = P
            vImu = 0.0; sinceStop = 0; burstS = 0; burstRun = 0; fastSinceStop = false
        } else {
            if (inStop) {
                inStop = false
                if (stopCount >= 3) {
                    val g = stopSum / stopCount.toDouble()
                    val last = lastStopG
                    if (last != null && t - lastStopT >= 40 && legTurn < 4) {
                        val rate = (g - last) / (t - lastStopT).toDouble()
                        if (rate.length * c.g < 0.006 && !resting) drift = 0.65 * drift + 0.35 * rate
                    }
                    lastStopG = g
                    lastStopT = t
                    legTurn = 0.0
                }
                recent = emptyList()
            }
            if (!seenFirstStop) {
                val k = P / (P + square(0.22) + square(c.zeroSdPerRad * turning))
                gHat += k * (now.acc - gHat)
                P = max((1 - k) * P, square(if (calm) 0.14 else 0.18))
                pLat = P
            }
            sinceStop += 1
            legTurn += turn
            if (calm) recent = (recent + now.acc).takeLast(15)
        }
        val basis = basis(gHat, e1)
        e1 = basis.e1
        e2 = basis.e2
        val hNow = onBasis((now.acc - gHat) * c.g)
        val h = onBasis((accMid - gHat) * c.g)

        // 3. the axis from the sway, and which end is forward from pulling away
        var swaying = false
        var burstStarts = false
        if (seenFirstStop && !stop && calm) {
            // a covariance on the basis: xx, xy, yy
            fun onto(m: Mat3): Vec3 {
                val b = m * e2
                return Vec3(e1 dot (m * e1), e1 dot b, e2 dot b)
            }
            val a = onto(now.sway)
            val ta = a.x + a.z
            swaying = sqrt(max(ta, 0.0)) > (if (resting) 0.015 else 0.035)
            if (swaying && pMoving > 0.5 && v >= 5 && sinceStop > 6) {
                val decay = if (resting) 0.996 else 0.985
                nem *= decay
                nemW *= decay
                if (burstS == 0 || burstS > 8) {  // (sway is across the track)
                    val weight = if (resting) 1.0 else 0.7
                    nem += weight * Vec2(-(a.x - a.z), -2 * a.y) / ta
                    nemW += weight
                }
            }
            if (nemW > 4 && nem.length / nemW > (if (axis != null) 0.08 else 0.15)) {
                val half = 0.5 * atan2(nem.y, nem.x)
                var to = Vec2(cos(half), sin(half))
                val before = axis
                if (before != null) {
                    if ((to dot before) < 0) to = -to
                } else if (early.length > 0.3) {
                    if ((to dot early) < 0) to = -to
                    sign += to dot early
                }
                axis = to
            }
            if (v >= c.fastV) fastSinceStop = true

            // accelerating away from a freshly pinned stop: the reading points backwards
            val sd = sqrt(P)
            if (pinned && P < square(0.06) && legTurn < 0.4 && phone <= 1 && turning < 0.15 && pMoving > 0.10 &&
                !fastSinceStop && sinceStop in 1..90 && burstS <= 12
            ) {
                val size = hNow.length
                var counts = false
                if (burstS > 0) {
                    counts = size > max(0.25, 2.2 * sd)
                } else if (size > max(0.35, 3 * sd)) {
                    burstRun += 1
                    if (burstRun >= 2) { burstS = 1; burstStarts = true; counts = true }
                } else {
                    burstRun = 0
                }
                if (counts) {
                    val weight = if (resting) 1.0 else 0.6
                    early -= weight * hNow
                    axis?.let { sign -= weight * (hNow dot it) }
                }
            }
        }
        if (!stop && burstS > 0 && !burstStarts) burstS += 1  // (its seconds count on, calm or not)
        if (!resting && !stop && pMoving > 0.5) {
            early *= 0.992
            sign *= 0.998
        }
        var earlySize = early.length
        if (earlySize > 6) {
            early *= 6 / earlySize
            earlySize = 6.0
        }
        sign = clamp(sign, 6.0)

        // 4. the heading: the axis with its sign, and the departures and braking themselves
        val hasG = pinned || (P < square(0.25) && chimeStops >= 1)
        val ax = axis
        heading = if (ax != null && abs(sign) > 0.3) {
            val signed = if (sign > 0) ax else -ax
            if (earlySize > 0.5 && (early dot signed) > 0) {
                val blend = (nemW * (if (resting) 1.0 else 0.08)) * signed + early
                blend / max(blend.length, 1e-9)
            } else {
                signed
            }
        } else if (earlySize > 0.5) {
            early / earlySize
        } else {
            null
        }
        val known = heading != null
        val u = this.u
        locked = known && hasG
        if (!(stop && calm)) {
            val walk = square(if (resting) c.zeroWalk else c.zeroWalkHeld) + square(c.zeroWalkPerRad * turn)
            P = min(P + walk, square(c.zeroStartSd))
            pLat = min(pLat + walk, square(c.zeroStartSd))
        }
        val along = -(h dot u)
        val left = Vec2(-u.y, u.x)
        val side = h dot left
        val u3 = inFrame(u)
        val across = if (locked && pLat < square(0.25)) side else null

        // 5. gravity across the track, where that is straight
        if (known && !stop && turning < 0.40 && abs(turnU) < 0.003) {
            val k = pLat / (pLat + square(0.32) + square(c.zeroSdPerRad * turning))
            gHat += (k * clamp(side, 0.4) / c.g) * inFrame(left)
            if (abs(side) <= 0.4) pLat = max((1 - k) * pLat, square(0.03))
        }
        // 6. ... and along it, once the readings add up to a speed no train has
        if (locked && !stop) {
            vImu += along
            val excess = if (vImu > 44) vImu - 44 else min(vImu + (if (swaying) 4 else 8), 0.0)
            if (excess != 0.0) {
                P = max(P, square(0.35))
                gHat -= (clamp(0.015 * excess, 0.08) / c.g) * u3
                vImu -= 0.05 * excess
            }
        }

        // 7. how likely the reading is under each speed change
        val noise = square(c.accelSd) + square(c.accelSdPerRad * turning)
        val iso = 0.5 * (P + pLat)
        val use = if (allDv) allIdx else if (locked) realIdx else ringIdx
        val hh = h dot h
        val logs: DoubleArray  // per speed change (known), or per direction and speed change
        if (locked) {
            val va = noise + P
            val norm = 0.5 * ln(va)
            logs = DoubleArray(use.size) { -0.5 * square(along - dv[use[it]]) / va - norm }
        } else {
            val variance = noise + iso
            val norm = ln(variance)
            logs = DoubleArray(ring.size * use.size)
            var i = 0
            for (n in ring) {
                val hn = n dot h
                for (d in use) logs[i++] = -0.5 * (hh - 2 * hn * dv[d] + dv[d] * dv[d]) / variance - norm
            }
        }
        val vo = iso + outVar
        val logOut = if (locked) -0.5 * along * along / vo - 0.5 * ln(vo) else -0.5 * hh / vo - ln(vo)
        val top = max(logs.max(), logOut)
        val out = eps * exp(logOut - top)
        val factor = DoubleArray(dv.size) { out }
        val share = (1 - eps) / (logs.size / use.size)
        for (i in logs.indices) factor[use[i % use.size]] += share * exp(logs[i] - top)

        y = h
        reading = along
        isStop = stop
        uFrame = if (known) u3 else null
        return Read(factor, across)
    }

    /**
     * Gravity along the track on a fast cruise, after the step (model/along.py,
     * update_cruise): where the filter with the acceleration (`alpha`, the belief stepped
     * from) and one step of it without (`plain`) are both sure, and the emissions `b` have a
     * clear peak near that speed, the reading must be the speed change the rest shows.
     */
    fun cruise(alpha: DoubleArray, plain: DoubleArray, b: DoubleArray, turning: Double, speeds: DoubleArray, standing: Int) {
        val u3 = uFrame
        if (isStop || !locked || turning >= c.calmTurning || u3 == null) return
        fun sure(p: DoubleArray): Double? {
            var fast = 0.0
            var m = 0.0
            var m2 = 0.0
            for (k in p.indices) {
                if (speeds[k] >= c.fastV) fast += p[k]
                m += p[k] * speeds[k]
                m2 += p[k] * speeds[k] * speeds[k]
            }
            return if (fast >= 0.9 && sqrt(max(m2 - m * m, 0.0)) <= 2) m else null
        }
        val v = sure(alpha) ?: return
        val vPlain = sure(plain) ?: return
        if (abs(vPlain - v) > c.maxDv) return
        val n = b.size - standing
        val sorted = b.copyOfRange(standing, b.size).also { it.sort() }
        if (sorted[n - 1] <= 0) return
        val median = if (n % 2 == 1) sorted[n / 2] else (sorted[n / 2 - 1] + sorted[n / 2]) / 2
        val peak = standing + argmaxFirst(n) { b[standing + it] }
        if (b[peak] < 3 * median || abs(speeds[peak] - v) > 3) return
        val error = vPlain - v - reading
        val k = P / (P + square(0.22) + square(c.zeroSdPerRad * turning))
        gHat += (k * clamp(error, 0.6) / c.g) * u3
        if (abs(error) <= 0.6) {
            P = max((1 - k) * P, square(0.03))
            pinned = true
            if (P < square(0.25)) vImu = 0.9 * vImu + 0.1 * vPlain
        }
    }

    /** The belief for showing ([AccelDial]). attitude: the phone's in the gyro frame at `time`, seconds into the recording. */
    fun dial(attitude: Quat, time: Double): AccelDial {
        // the basis about gravity as it is now, after the step's own corrections
        val now = basis(gHat, e1)
        val n = c.ringDirs
        // the reading for a train speeding up is backwards
        val forward = heading?.let { -it }
        val back = forward ?: axis
        val belief = DoubleArray(n) { if (back == null) 1.0 / n else 0.0 }
        if (forward != null) {
            belief[0] = 1.0
        } else if (back != null) {
            belief[0] = 0.5
            belief[n / 2] = 0.5
        }
        // P along the track, pLat across it
        val zero = if (back == null) Vec3(P, 0.0, P) else Vec3(
            P * back.x * back.x + pLat * back.y * back.y, (P - pLat) * back.x * back.y,
            P * back.y * back.y + pLat * back.x * back.x,
        )
        return AccelDial(
            belief = belief, turned = back?.let { atan2(it.y, it.x) } ?: 0.0, e1 = now.e1, e2 = now.e2, down = now.up, g = c.g,
            reading = y, zero = zero, axis = back, forward = forward, attitude = attitude, time = time,
        )
    }
}

/**
 * The re-projection at a stop (model/infer.py, _run_pending_reproj): the ride so far, read
 * again with the heading and gravity as they are known by now.
 */
object AlongPrefix {
    /** Total 0.5-1.5 Hz acceleration power in dB of (m/s^2)^2 from `swayCov` (features/frames.py, sway_db). */
    fun swayDb(cov: Mat3): Double {
        val tr = max(cov.m[0] + cov.m[4] + cov.m[8], 1e-12)
        return (10.0 * log10(tr)).toFloat().toDouble()
    }

    class WalkResult(val mean: DoubleArray, val variance: DoubleArray)

    /** Posterior (mean, variance) of a random walk (Kalman filter + RTS smoother). */
    fun smoothWalkVar(y: DoubleArray, r: DoubleArray, q: DoubleArray): WalkResult {
        val n = y.size
        if (n == 0) return WalkResult(DoubleArray(0), DoubleArray(0))
        val m = DoubleArray(n)
        val p = DoubleArray(n)
        val mPred = DoubleArray(n)
        val pPred = DoubleArray(n)
        var mean = 0.0
        var variance = 1.0
        for (t in 0 until n) {
            mPred[t] = mean
            pPred[t] = variance
            val k = variance / (variance + r[t])
            mean += k * (y[t] - mean)
            variance *= 1 - k
            m[t] = mean
            p[t] = variance
            variance += q[t]
        }
        val ps = p.copyOf()
        for (t in n - 2 downTo 0) {
            val c = if (pPred[t + 1] > 0.0) p[t] / pPred[t + 1] else 0.0
            m[t] += c * (m[t + 1] - mPred[t + 1])
            ps[t] = max(p[t] + c * c * (ps[t + 1] - pPred[t + 1]), 0.0)
        }
        return WalkResult(m, ps)
    }

    fun smoothWalk(y: DoubleArray, r: DoubleArray, q: DoubleArray): DoubleArray = smoothWalkVar(y, r, q).mean

    /** Verified long calm non-chime stands safe to anchor gravity/drift on (model/along.py, still_hold_mask). */
    fun stillHoldMask(
        c: AlongConstants, s: List<AlongSecond>, isStop: BooleanArray,
        pStopped: DoubleArray, v: DoubleArray, vSd: DoubleArray,
    ): BooleanArray {
        val L = s.size
        val cand = BooleanArray(L) { t ->
            val maxDb = if (s[t].phone == 0) c.holdSwayMaxDbRest else c.holdSwayMaxDbHeld
            !isStop[t] && pStopped[t] > 0.9 && v[t] < 0.25 && vSd[t] < 0.5 &&
                swayDb(s[t].sway) <= maxDb && s[t].phone != 2 && s[t].turning < c.calmTurning && s[t].liveOK
        }
        val out = BooleanArray(L)
        var t = 0
        while (t < L) {
            if (!cand[t]) { t += 1; continue }
            var end = t
            while (end < L && cand[end]) end += 1
            if (end - t >= c.holdAnchorMinS) {
                for (k in (t + c.holdAnchorTrimS) until (end - c.holdAnchorTrimS)) out[k] = true
            }
            t = end
        }
        return out
    }

    /**
     * The headings `u` (one per step), the unknown ones filled from the nearest known one,
     * first backwards from the first and then forwards, along the curves where the phone
     * rests. `s`: the seconds, one more than steps. null: none is known.
     */
    fun fill(u: List<Vec3?>, s: List<AlongSecond>): List<Vec3>? {
        val first = u.indexOfFirst { it != null }
        if (first < 0) return null
        val out = MutableList(u.size) { u[it] ?: Vec3() }
        fun turned(q: Quat, v: Vec3): Vec3 {
            val r = q.rotate(v)
            return r / max(r.length, 1e-9)
        }
        fun rests(t: Int) = s[t].phone == 0 && s[t + 1].phone == 0
        for (t in first - 1 downTo 0) out[t] = if (rests(t)) turned(s[t + 1].turnedBy!!.conjugate, out[t + 1]) else out[t + 1]
        for (t in first + 1 until u.size) {
            if (u[t] == null) out[t] = if (rests(t - 1)) turned(s[t].turnedBy!!, out[t - 1]) else out[t - 1]
        }
        return out
    }

    class Smoothed(
        val a: DoubleArray, val sd: DoubleArray,  // per step: the acceleration along the track, and how good it is
        val u: List<Vec3>,  // the headings, the right way round
        val across: DoubleArray,
    )

    /**
     * model/along.py, smooth_along on a prefix. s, isStop, v, vSd, pMoving (v >= 3 m/s): per
     * second; u: per step, one fewer. flipBelow: the headings are turned round if the
     * readings and the believed speed changes agree by less than this.
     */
    fun smooth(
        c: AlongConstants, s: List<AlongSecond>, isStop: BooleanArray, stillHold: BooleanArray, u: List<Vec3>,
        v: DoubleArray, vSd: DoubleArray, pMoving: DoubleArray, flipBelow: Double,
    ): Smoothed {
        val L = s.size
        val M = u.size
        val calmStop = BooleanArray(L) { isStop[it] && s[it].turning < c.calmTurning && s[it].liveOK }
        val few = calmStop.count { it } < 2
        val turning = DoubleArray(M) { max(s[it].turning, s[it + 1].turning) }
        val turn = DoubleArray(M) { turnBetween(s[it].liveQ, s[it + 1].liveQ) }

        // gravity: a random walk pinned at the stops (and verified non-chime holds)
        val rG = DoubleArray(L) { t ->
            var r = if (few) {
                if (isStop[t] && s[t].liveOK) square(0.07 / c.g) + square(c.zeroSdPerRad * s[t].turning / c.g) else 1e6
            } else {
                if (calmStop[t]) square(0.03 / c.g) + square(0.2 * s[t].turning / c.g) else 1e6
            }
            if (stillHold[t]) r = min(r, square(c.holdAnchorSd / c.g) + square(0.2 * s[t].turning / c.g))
            r
        }
        val qG = DoubleArray(L) { square(c.zeroWalk / c.g) }
        val g = List(3) { k -> smoothWalk(DoubleArray(L) { s[it].acc[k] }, rG, qG) }
        val h = List(M) { ((s[it].acc + s[it + 1].acc) * 0.5 - Vec3(g[0][it], g[1][it], g[2][it])) * c.g }

        // which way round
        val dv = DoubleArray(M) { v[it + 1] - v[it] }
        val usable = BooleanArray(M) { !isStop[it] && turning[it] < c.calmTurning && abs(dv[it]) <= c.maxDv && s[it].liveOK }
        var agree = 0.0
        var telling = false
        for (t in 0 until M) {
            if (usable[t] && pMoving[t] > 0.7) {
                telling = true
                agree -= (h[t] dot u[t]) * dv[t]
            }
        }
        val signed = if (telling && agree < flipBelow) u.map { -it } else u
        val a = DoubleArray(M) { -(h[it] dot signed[it]) }

        // what is left of gravity along the track, and across it
        val sure = BooleanArray(M) { usable[it] && pMoving[it] > 0.85 && pMoving[it + 1] > 0.85 && vSd[it] < 2 && vSd[it + 1] < 2 }
        val q = DoubleArray(M) { square(c.zeroWalk) + square(c.zeroWalkPerRad * turn[it]) }
        val loose = DoubleArray(M) { square(0.25) + square(c.zeroSdPerRad * turning[it]) }
        val restRes = smoothWalkVar(
            DoubleArray(M) { if (!(calmStop[it] || stillHold[it]) && sure[it]) a[it] - dv[it] else 0.0 },
            DoubleArray(M) { if (calmStop[it]) square(0.03) else if (stillHold[it]) square(c.holdAnchorSd) else if (sure[it]) loose[it] else 1e6 }, q,
        )
        val rest = restRes.mean
        val pRes = restRes.variance
        val side = DoubleArray(M) {
            val up = Vec3(g[0][it], g[1][it], g[2][it])
            h[it] dot ((up / max(up.length, 1e-9)) cross signed[it])
        }
        val sideRest = smoothWalk(side, DoubleArray(M) { if (calmStop[it] || stillHold[it]) square(0.03) else loose[it] }, q)
        return Smoothed(
            DoubleArray(M) { a[it] - rest[it] },
            DoubleArray(M) { sqrt(square(c.accelSd) + square(c.accelSdPerRad * turning[it]) + pRes[it]) },
            signed, DoubleArray(M) { side[it] - sideRest[it] },
        )
    }
}
