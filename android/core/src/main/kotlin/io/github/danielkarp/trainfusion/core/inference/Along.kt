package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * What the tracker believes, for showing. It is in the gyro frame, on the tracker's own
 * horizontal basis; [screen] turns it onto the phone's screen for an attitude of the phone,
 * so that the dial can follow the phone between beliefs ([LiveDial]).
 * A port of ios/TrainRecorder/Inference/Along.swift's AccelDial.
 */
data class AccelDial(
    /** P(the reading for a train speeding up is at the angle `turned + 2 pi k / count` on the basis), per k. */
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

/**
 * The train's along-track acceleration out of the phone's horizontal acceleration in the gyro
 * frame, whatever the phone is doing: model/along.py's `Live`, step for step (a port of
 * ios/TrainRecorder/Inference/Along.swift's AlongLive).
 *
 * Each second the phone reads, across the vertical, h = -u x (the train's acceleration) + b +
 * noise: u the direction the train is heading in, b the zero. Neither is known beforehand;
 * this keeps a belief about both that each second's reading updates:
 *  - u is one of `dirs` directions, each with a probability;
 *  - b is a Gaussian (a Kalman filter), kept by tilting the vertical the readings are taken across.
 * [step] is given how likely each speed change is from everything else, returns how likely
 * the reading is under each (u and b summed out), and takes up what the reading says of u and
 * b. The reasons for each rule are in model/along.py and model/README.md.
 *
 * [copy] copies the belief (the engine steps a copy through the seconds whose measurements
 * aren't all in yet), as Swift's value semantics do.
 */
class AlongLive private constructor(
    private val c: Map<String, Double>,
    private val g: Double,
    private val dv: DoubleArray, private val dv2: DoubleArray,  // the distinct speed changes of a step, m/s^2
    private val realIdx: IntArray,  // those a train can make (|dv| <= MAX_DV)
    private val dvReal: DoubleArray, private val dv2Real: DoubleArray,
    private val eps: Double, private val sdOut: Double,  // share and sd of readings that say nothing
    private val dirs: Int,
    private val mix: Double,
    private var turned: Double,  // how far the directions have been turned with the track, rad
    private val n0: DoubleArray, private val n1: DoubleArray,  // the reading's direction for a train speeding up (-u), per direction
    private val p: DoubleArray,
    private var up: Vec3, private var e1: Vec3, private var e2: Vec3,
    private var P: Mat2,
    y: Vec2,
) {
    /** The latest step's reading on the basis (e1, e2) as it was then, m/s^2, about the zero believed. */
    var y: Vec2 = y
        private set

    fun copy() = AlongLive(c, g, dv, dv2, realIdx, dvReal, dv2Real, eps, sdOut, dirs, mix, turned, n0.copyOf(), n1.copyOf(),
        p.copyOf(), up, e1, e2, P, y)

    companion object {
        /** dv: the distinct speed changes of a step. first: the first second's reading (g, in the gyro frame). */
        operator fun invoke(constants: Map<String, Double>, outlier: Double, sdOutlier: Double, dv: DoubleArray, first: Vec3): AlongLive {
            val maxDv = constants.getValue("MAX_DV")
            val realIdx = dv.indices.filter { abs(dv[it]) <= maxDv }.toIntArray()
            val dirs = constants.getValue("DIRS").toInt()
            val walk = constants.getValue("AXIS_WALK")
            val bin = 2 * PI / dirs
            val up = first / first.length
            var e = up cross Vec3(1.0, 0.0, 0.0)
            if (e.length < 0.1) e = up cross Vec3(0.0, 1.0, 0.0)
            val e1 = e / e.length
            val s = constants.getValue("ZERO_START_SD")
            return AlongLive(
                c = constants, g = constants.getValue("G"),
                dv = dv, dv2 = DoubleArray(dv.size) { dv[it] * dv[it] },
                realIdx = realIdx, dvReal = DoubleArray(realIdx.size) { dv[realIdx[it]] },
                dv2Real = DoubleArray(realIdx.size) { dv[realIdx[it]] * dv[realIdx[it]] },
                eps = outlier, sdOut = sdOutlier, dirs = dirs, mix = walk * walk / (2 * bin * bin), turned = 0.0,
                n0 = DoubleArray(dirs), n1 = DoubleArray(dirs), p = DoubleArray(dirs) { 1.0 / dirs },
                up = up, e1 = e1, e2 = up cross e1, P = Mat2.diagonal(s * s, s * s), y = Vec2(),
            ).also { it.directions() }
        }
    }

    private fun k(name: String) = c.getValue(name)

    private fun directions() {
        for (k in 0 until dirs) {
            val ang = 2 * PI * k / dirs + turned
            n0[k] = cos(ang)
            n1[k] = sin(ang)
        }
    }

    /** The mean of the reading's direction for a train speeding up, over the belief. */
    private val mean: Vec2
        get() {
            var x = 0.0
            var y = 0.0
            for (k in 0 until dirs) {
                x += p[k] * n0[k]
                y += p[k] * n1[k]
            }
            return Vec2(x, y)
        }

    /** The direction believed (on the basis the readings are taken on), and whether it counts as known. */
    class U(val u: Vec2, val known: Boolean)

    val u: U
        get() {
            val m = mean
            val r = m.length
            return U(-m / max(r, 1e-9), r > k("KNOWN"))
        }

    /**
     * The direction believed as a unit vector in the gyro frame, null while not known
     * (model/along.py, Live.u_frame): what the station layer's compass reads.
     */
    val uFrame: Vec3?
        get() {
            val u2 = u
            return if (u2.known) u2.u.x * e1 + u2.u.y * e2 else null
        }

    /** The belief for showing ([AccelDial]). attitude: the phone's in the gyro frame at `time`, seconds into the recording. */
    fun dial(attitude: Quat, time: Double): AccelDial {
        var axisOut: Vec2? = null
        if (axis > k("KNOWN")) {
            var a = 0.0
            var b = 0.0
            for (k in 0 until dirs) {
                a += p[k] * (n0[k] * n0[k] - n1[k] * n1[k])
                b += p[k] * 2 * n0[k] * n1[k]
            }
            val half = atan2(b, a) / 2
            axisOut = Vec2(cos(half), sin(half))
        }
        val mu = mean
        val r = mu.length
        return AccelDial(
            belief = p.copyOf(), turned = turned, e1 = e1, e2 = e2, down = up, g = g, reading = y,
            zero = Vec3(P.a, P.b, P.d), axis = axisOut, forward = if (r > k("KNOWN")) mu / r else null,
            attitude = attitude, time = time,
        )
    }

    /** How well the axis is known, whichever end is the front: the resultant length of the belief over twice the angle. */
    private val axis: Double
        get() {
            var a = 0.0
            var b = 0.0
            for (k in 0 until dirs) {
                a += p[k] * (n0[k] * n0[k] - n1[k] * n1[k])
                b += p[k] * 2 * n0[k] * n1[k]
            }
            return hypot(a, b)
        }

    /** Give up this share of what is believed of u. */
    fun forget(share: Double) {
        val s = min(max(share, 0.0), 1.0)
        for (k in 0 until dirs) p[k] = (1 - s) * p[k] + s / dirs
    }

    private class Inverse(val inv: Mat2, val logDet: Double)

    /** inv(P + v I) and log det(P + v I). */
    private fun inverse(v: Double): Inverse {
        val a = P.a + v
        val b = P.b
        val d = P.d + v
        val det = a * d - b * b
        return Inverse(Mat2.rows(Vec2(d / det, -b / det), Vec2(-b / det, a / det)), ln(det))
    }

    private class Gauss(val log: DoubleArray, val inv: Array<Mat2>, val ny: DoubleArray, val nn: DoubleArray)

    /**
     * What a reading says of each direction and speed change: log N(y_k - dv n_k; 0, P + v I +
     * cross a_k a_k') up to a constant, [direction * D + speed change], y_k the reading less
     * that direction's own sideways acceleration and a_k = (-n1, n0) across it; with what the
     * zero's update needs, per direction.
     */
    private fun logGauss(v: Double, yk: Array<Vec2>, dv: DoubleArray, dv2: DoubleArray, cross: Double): Gauss {
        val D = dv.size
        val out = DoubleArray(dirs * D)
        val ny = DoubleArray(dirs)
        val nn = DoubleArray(dirs)
        val inv = Array(dirs) { k ->
            val c0 = n0[k]
            val c1 = n1[k]
            val a = P.a + v + cross * c1 * c1
            val b = P.b - cross * c0 * c1
            val d = P.d + v + cross * c0 * c0
            val det = a * d - b * b
            val half = 0.5 * ln(det)
            val i00 = d / det
            val i01 = -b / det
            val i11 = a / det
            val y = yk[k]
            val iy = Vec2(i00 * y.x + i01 * y.y, i01 * y.x + i11 * y.y)
            val yiy = y dot iy
            ny[k] = c0 * iy.x + c1 * iy.y
            nn[k] = i00 * c0 * c0 + 2 * i01 * c0 * c1 + i11 * c1 * c1
            for (i in 0 until D) out[k * D + i] = -0.5 * (yiy - 2 * ny[k] * dv[i] + nn[k] * dv2[i]) - half
            Mat2(i00, i01, i01, i11)
        }
        return Gauss(out, inv, ny, nn)
    }

    private fun logGaussZero(v: Double, y: Vec2): Pair<Double, Mat2> {
        val iv = inverse(v)
        return Pair(-0.5 * (y dot (iv.inv * y)) - 0.5 * iv.logDet, iv.inv)
    }

    /**
     * One step of the model, t -> t + 1. acc: the reading (g), averaged over the two seconds;
     * turning: the larger of their turning rates (rad/s rms); turn: the net angle the phone
     * turned by (rad); v: the speed believed at t; w: how likely each speed change of a moving
     * train is from everything but this reading; wStill: how likely that the train stands
     * through the step with its doors open; wNone: that nothing is known of the speed change.
     * dq: with the phone resting, how its attitude in the frame turned over the step; null
     * otherwise. allDv: false when the speed changes no train makes have no weight this step
     * (no re-anchor). Returns the reading's likelihood under each speed change (any scale).
     */
    fun step(
        acc: Vec3, turning: Double, turn: Double, v: Double, w: DoubleArray, wStill: Double,
        wNone: Double, dq: Quat?, allDv: Boolean,
    ): DoubleArray {
        val y = Vec2(g * (acc dot e1), g * (acc dot e2))
        this.y = y
        // the curve: with a resting phone, turn u with the phone's attitude in the frame, and
        // take out of the reading, per direction, the sideways acceleration that would go with
        // it, CROSS_GAIN x v x w (otherwise u follows curves only through its random walk)
        var turnU = 0.0
        if (dq != null) {
            val then = dq.rotate(e1)
            val tu = atan2(then dot e2, then dot e1)
            if (abs(tu) < k("CROSS_MAX_TURN")) turnU = tu
        }
        val lateral = k("CROSS_GAIN") * v * turnU
        val crossSd = k("CROSS_REL_SD") * v * turnU
        val cross = crossSd * crossSd
        val yk = Array(dirs) { y - lateral * Vec2(-n1[it], n0[it]) }

        val dvUse = if (allDv) dv else dvReal
        val dv2Use = if (allDv) dv2 else dv2Real
        val D = dvUse.size
        val sd = k("ACCEL_SD")
        val perRad = k("ACCEL_SD_PER_RAD_S")
        val zeroPerRad = k("ZERO_SD_PER_RAD_S")
        val zeroDv = k("ZERO_DV_SD")
        val logl = logGauss(sd * sd + (perRad * turning) * (perRad * turning), yk, dvUse, dv2Use, cross).log
        val logo = logGaussZero(sdOut * sdOut, y).first
        var top = max(logl.max(), logo)
        val lo = exp(logo - top)
        val fUse = DoubleArray(D)
        for (k in 0 until dirs) {
            if (p[k] <= 0) continue
            for (d in 0 until D) fUse[d] += p[k] * exp(logl[k * D + d] - top)
        }
        for (d in 0 until D) fUse[d] = (1 - eps) * fUse[d] + eps * lo
        var factor = fUse
        if (!allDv) {
            factor = DoubleArray(dv.size) { eps * lo }
            for ((i, d) in realIdx.withIndex()) factor[d] = fUse[i]
        }

        // for u and b the reading is taken as looser than that: the model's speed changes of
        // one second are themselves rough
        val varC = sd * sd + (zeroPerRad * turning) * (zeroPerRad * turning) + zeroDv * zeroDv
        val gc = logGauss(varC, yk, dvUse, dv2Use, cross)
        val logc = gc.log
        val inv = gc.inv
        val ny = gc.ny
        val nn = gc.nn
        // ... except for a train that stands with its doors open: no speed change, exactly, so
        // the reading is the zero. This is what pins the zero at every stop
        val (logs, invS) = logGaussZero(sd * sd + (zeroPerRad * turning) * (zeroPerRad * turning), y)
        var logcMax = logc.max()
        if (!allDv && (0 until dirs).any { abs(ny[it] / nn[it]) > k("MAX_DV") }) {
            // a speed change no train makes would fit best: keep wNone on the scale of the whole grid
            logcMax = logGauss(varC, yk, dv, dv2, cross).log.max()
        }
        top = max(max(logcMax, logo), logs)
        val joint = DoubleArray(dirs * D)
        var total = 0.0
        var wSum = 0.0
        for (x in w) wSum += x
        for (k in 0 until dirs) {
            for (d in 0 until D) {
                val x = (1 - eps) * p[k] * (if (allDv) w[d] else w[realIdx[d]]) * exp(logc[k * D + d] - top)
                joint[k * D + d] = x
                total += x
            }
        }
        var still = (1 - eps) * wStill * exp(logs - top)
        var out = eps * exp(logo - top) * (wSum + wStill)
        var stood = 0.0  // P(the train stood through the step with its doors open)
        val Z = total + still + out + wNone  // (nothing known: fits as well as the best)
        if (Z.isFinite() && Z > 0) {
            still /= Z
            stood = still
            out /= Z
            // a speed change no train makes says nothing of u or b
            val w0 = DoubleArray(dirs)
            val w1 = DoubleArray(dirs)
            val w2 = DoubleArray(dirs)
            var rSum = 0.0
            for (k in 0 until dirs) {
                if (allDv) {
                    for (d in realIdx) {
                        val x = joint[k * D + d] / Z
                        w0[k] += x; w1[k] += x * dv[d]; w2[k] += x * dv2[d]
                    }
                } else {
                    for (d in 0 until D) {
                        val x = joint[k * D + d] / Z
                        w0[k] += x; w1[k] += x * dvReal[d]; w2[k] += x * dv2Real[d]
                    }
                }
                rSum += w0[k]
            }
            val rest = 1 - rSum
            var pSum = 0.0
            for (k in 0 until dirs) { p[k] = w0[k] + p[k] * rest; pSum += p[k] }
            for (k in 0 until dirs) p[k] /= pSum
            forget(k("AXIS_RESET") * out)
            // the zero: each (direction, speed change)'s Kalman update, weighed, as one Gaussian
            val Ks = P * invS
            val ksY = Ks * y
            var shift = still * ksY
            var second = still * Mat2.outer(ksY, ksY)
            var gained = still * Ks  // the Kalman gains, weighed
            for (k in 0 until dirs) {
                val K = P * inv[k]
                val nk = Vec2(n0[k], n1[k])
                val y = yk[k]
                shift += K * (w0[k] * y - w1[k] * nk)
                val yn = Mat2.outer(y, nk)
                val ee = w0[k] * Mat2.outer(y, y) - w1[k] * (yn + yn.transpose) + w2[k] * Mat2.outer(nk, nk)
                second += K * ee * K.transpose
                gained += w0[k] * K
            }
            var next = P - gained * P + second - Mat2.outer(shift, shift)
            next = 0.5 * (next + next.transpose)
            P = next
            // ... kept by tilting the vertical, and carrying the basis along
            val tilted = up + (shift.x * e1 + shift.y * e2) / g
            up = tilted / tilted.length
            val flat = e1 - (e1 dot up) * up
            e1 = flat / flat.length
            e2 = up cross e1
        }
        val zw = k("ZERO_WALK")
        val zwr = k("ZERO_WALK_PER_RAD") * turn
        val walk = zw * zw + zwr * zwr
        P += Mat2.diagonal(walk, walk)
        // (u can't turn while the train stands)
        val moving = 1 - stood
        val mix = this.mix * moving
        val q = DoubleArray(dirs)
        for (k in 0 until dirs) q[k] = (1 - 2 * mix) * p[k] + mix * (p[(k + dirs - 1) % dirs] + p[(k + 1) % dirs])
        val forget = k("SIGN_FORGET") * moving
        for (k in 0 until dirs) p[k] = (1 - forget) * q[k] + forget * q[(k + dirs / 2) % dirs]
        if (turnU != 0.0) {
            turned += turnU
            directions()
        }
        return factor
    }
}
