package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** The bits of Swift's simd the model needs: 3-vectors, 3×3 matrices, quaternions. */
data class Vec3(val x: Double = 0.0, val y: Double = 0.0, val z: Double = 0.0) {
    operator fun plus(o: Vec3) = Vec3(x + o.x, y + o.y, z + o.z)
    operator fun minus(o: Vec3) = Vec3(x - o.x, y - o.y, z - o.z)
    operator fun times(s: Double) = Vec3(x * s, y * s, z * s)
    operator fun div(s: Double) = Vec3(x / s, y / s, z / s)
    operator fun unaryMinus() = Vec3(-x, -y, -z)
    operator fun get(i: Int) = when (i) { 0 -> x; 1 -> y; else -> z }
    infix fun dot(o: Vec3) = x * o.x + y * o.y + z * o.z
    infix fun cross(o: Vec3) = Vec3(y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x)
    val lengthSquared: Double get() = this dot this
    val length: Double get() = sqrt(lengthSquared)
    fun normalized() = this / length
}

/** Row-major 3×3. */
class Mat3(val m: DoubleArray = DoubleArray(9)) {
    /** this += a bᵀ */
    fun addOuter(a: Vec3, b: Vec3) {
        for (r in 0..2) for (c in 0..2) m[3 * r + c] += a[r] * b[c]
    }

    operator fun times(v: Vec3) = Vec3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z,
    )
}

/**
 * A quaternion as (x, y, z, w), as phone-sensor-fusion/common/dsp.py has them (Along.swift's
 * `Quat`). `a * b` rotates by b, then by a (quatMul).
 */
data class Quat(val x: Double, val y: Double, val z: Double, val w: Double) {
    operator fun times(o: Quat) = Quat(
        w * o.x + x * o.w + y * o.z - z * o.y,
        w * o.y - x * o.z + y * o.w + z * o.x,
        w * o.z + x * o.y - y * o.x + z * o.w,
        w * o.w - x * o.x - y * o.y - z * o.z,
    )

    val conjugate: Quat get() = Quat(-x, -y, -z, w)

    val inverse: Quat
        get() {
            val n = x * x + y * y + z * z + w * w
            return Quat(-x / n, -y / n, -z / n, w / n)
        }

    /** simd_act: rotates `v` by this quaternion (q v q⁻¹). */
    fun act(v: Vec3): Vec3 {
        val r = this * Quat(v.x, v.y, v.z, 0.0) * inverse
        return Vec3(r.x, r.y, r.z)
    }

    operator fun div(s: Double) = Quat(x / s, y / s, z / s, w / s)
    infix fun dot(o: Quat) = x * o.x + y * o.y + z * o.z + w * o.w
    val length: Double get() = sqrt(this dot this)

    /** quatRotate: `v` turned by this unit quaternion, as Along.swift computes it. */
    fun rotate(v: Vec3): Vec3 {
        val u = Vec3(x, y, z)
        val t = (u cross v) * 2.0
        return v + t * w + (u cross t)
    }

    companion object {
        val IDENTITY = Quat(0.0, 0.0, 0.0, 1.0)
    }
}

/** A value as the pipeline's float32 arrays hold it. */
fun single(x: Double): Double = x.toFloat().toDouble()
fun single(v: Vec3) = Vec3(single(v.x), single(v.y), single(v.z))
fun single(m: Mat3) = Mat3(DoubleArray(9) { single(m.m[it]) })
fun single(q: Quat) = Quat(single(q.x), single(q.y), single(q.z), single(q.w))

/** The angle (rad) between two attitudes: the net turn from one to the other (model/along.py, turned). */
fun turnBetween(a: Quat, b: Quat): Double = 2 * acos(min(max(abs(a dot b), 0.0), 1.0))

data class Vec2(val x: Double = 0.0, val y: Double = 0.0) {
    operator fun plus(o: Vec2) = Vec2(x + o.x, y + o.y)
    operator fun minus(o: Vec2) = Vec2(x - o.x, y - o.y)
    operator fun times(s: Double) = Vec2(x * s, y * s)
    operator fun div(s: Double) = Vec2(x / s, y / s)
    operator fun unaryMinus() = Vec2(-x, -y)
    infix fun dot(o: Vec2) = x * o.x + y * o.y
    val length: Double get() = sqrt(x * x + y * y)
}

operator fun Double.times(v: Vec2) = Vec2(this * v.x, this * v.y)
operator fun Double.times(v: Vec3) = Vec3(this * v.x, this * v.y, this * v.z)

/**
 * A 2×2 matrix by rows: [[a, b], [c, d]]. (Swift's simd_double2x2 is by columns: its
 * `m[i, j]` is column i, row j, so its `m[1, 0]` is `b` here.)
 */
data class Mat2(val a: Double, val b: Double, val c: Double, val d: Double) {
    operator fun plus(o: Mat2) = Mat2(a + o.a, b + o.b, c + o.c, d + o.d)
    operator fun minus(o: Mat2) = Mat2(a - o.a, b - o.b, c - o.c, d - o.d)
    operator fun times(s: Double) = Mat2(a * s, b * s, c * s, d * s)
    operator fun times(v: Vec2) = Vec2(a * v.x + b * v.y, c * v.x + d * v.y)
    operator fun times(o: Mat2) = Mat2(
        a * o.a + b * o.c, a * o.b + b * o.d,
        c * o.a + d * o.c, c * o.b + d * o.d,
    )
    val transpose: Mat2 get() = Mat2(a, c, b, d)

    companion object {
        val ZERO = Mat2(0.0, 0.0, 0.0, 0.0)
        fun diagonal(x: Double, y: Double) = Mat2(x, 0.0, 0.0, y)
        fun rows(r0: Vec2, r1: Vec2) = Mat2(r0.x, r0.y, r1.x, r1.y)
        fun columns(c0: Vec2, c1: Vec2) = Mat2(c0.x, c1.x, c0.y, c1.y)
        /** a bᵀ */
        fun outer(u: Vec2, v: Vec2) = Mat2(u.x * v.x, u.x * v.y, u.y * v.x, u.y * v.y)
    }
}

operator fun Double.times(m: Mat2) = m * this

/** Swift's `.rounded()`: to nearest, halves away from zero (Kotlin's round() goes to even). */
fun roundHalfAway(x: Double): Double = if (x >= 0) floor(x + 0.5) else ceil(x - 0.5)

/** The index of the first largest element, as Swift's `indices.max(by:)` finds it. */
inline fun argmaxFirst(n: Int, value: (Int) -> Double): Int {
    var best = 0
    for (i in 1 until n) if (value(best) < value(i)) best = i
    return best
}

/** The index of the first smallest element, as Swift's `min(by:)` finds it. */
inline fun argminFirst(n: Int, value: (Int) -> Double): Int {
    var best = 0
    for (i in 1 until n) if (value(i) < value(best)) best = i
    return best
}

internal fun Double.absValue() = abs(this)
