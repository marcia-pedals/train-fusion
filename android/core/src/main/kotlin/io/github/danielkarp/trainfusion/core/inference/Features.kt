package io.github.danielkarp.trainfusion.core.inference

import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * One second of measurements: what phone-sensor-fusion/features/frames.py computes,
 * recomputed here from the live streams. Second n covers recording time [n, n+1).
 */
class Frame(val second: Int) {
    /**
     * A tenth of a second of measurements (features/frames10hz.py), for the stop events. Each
     * depends only on samples up to its end.
     */
    class Tick {
        // the strongest and second strongest partial of each chime, and the close chime's
        // fundamental: dB over the spectrum around it, at their highest in the tick
        var openP1 = 0f
        var openP2 = 0f
        var closeP1 = 0f
        var closeP2 = 0f
        var closeFund = 0f
        var rumbleDb = 0f
        var vibDb = 0f
        var swayDb = 0f  // 0.5-1.5 Hz acceleration, dB of (m/s^2)^2
        var gyroRms = 0f  // log10 rad/s, over the last 0.5 s
        var acc = Vec3()  // mean specific force in the gyro frame, g
    }

    val ticks = List(10) { Tick() }

    var openChime = 0f
    var closeChime = 0f  // fraction of the second each chime is present
    var toneSpec = FloatArray(0)  // audio line spectrum, dB over the local floor
    var toneRaw = FloatArray(0)  // the audio's power spectrum (dB), averaged over the second: for display only
    var rumbleDb = 0f
    var vibDb = 0f  // |acceleration| level in 2..10 Hz, dB
    var gyroRms = 0f  // log10 rad/s
    var accMean = Vec3()  // g
    var gyroMean = Vec3()  // rad/s
    // the gyro frame: axes that don't turn with the phone (the accelerometer's readings
    // turned back by the rotation measured since the start), without looking ahead
    var accLive = Vec3()  // mean specific force in it, g
    var liveQ = Quat.IDENTITY  // the phone's attitude in it at the second's middle
    var liveOK = true  // whether that frame can be used yet
    // the carbody's sway across the track in it: the covariance over the second of the
    // acceleration in 0.5-1.5 Hz ((m/s^2)^2)
    var swayCov = Mat3()
    var attitude: Quat? = null  // the OS's: phone axes -> world (x magnetic north, y west, z up), at the second's middle
    var magAccuracy: Int? = null  // the magnetometer's calibration then: -1 uncalibrated, 0 low, 1 medium, 2 high
}

/**
 * Turns the sensor streams into [Frame]s. Feed it samples in time order per stream.
 * Numbers the pipeline keeps as float32 are rounded to that here too.
 * A second comes out in two parts: almost everything as soon as the second is over
 * ([makePromptFrame]), and the accelerometer line spectrum about 3 s later
 * ([makeAccelSpec]), because its 5 s window is centred on the second.
 * The motion sensors may come at any rate ([Resampler] brings them to the model's 100 Hz).
 * Not thread-safe: use from one thread. A port of ios/TrainRecorder/Inference/Features.swift.
 *
 * Accelerometer samples are in g with iOS's sign (a phone lying face up reads z = -1),
 * gyroscope in rad/s, all on phone axes; times are seconds since the recording started.
 *
 * `deviceMotion`: whether the OS's fused device motion is fed ([addDeviceMotion]): the gyro
 * frame is then integrated from the gyro less the bias that the fused rotation rate shows
 * (`liveBias`), and seconds wait for it. Without, the bias is taken from the still seconds
 * so far.
 */
class FeatureExtractor(model: Model, val deviceMotion: Boolean = true) {
    private val d = model.dsp
    private val fs = d.fs
    private val gyroStill = model.motion.getValue("GYRO_STILL")
    private val gyroStillMin = model.motion.getValue("GYRO_STILL_MIN").toInt()
    private val liveQuietRms = model.motion.getValue("LIVE_QUIET_RMS")
    private val liveBiasInit = model.motion.getValue("LIVE_BIAS_INIT").toInt()
    private val liveBiasJump = model.motion.getValue("LIVE_BIAS_JUMP")
    private val liveBiasSlew = model.motion.getValue("LIVE_BIAS_SLEW")
    private val liveReanchorAC = model.motion.getValue("LIVE_REANCHOR_AC")
    private val gravity = model.along.getValue("G")

    // audio, 16 kHz, sample k at recording time k / fs
    private val decimator = Decimator(d.decimate_taps)
    private val a16 = FloatBuf(1 shl 16)
    private var a16Base = 0  // index of a16[0] in the whole stream
    private var fed48 = 0L  // 48 kHz samples received so far (including padding)
    private val rumble = SOSFilter(d.rumble_sos)
    private val rumbleSum = ArrayList<Double>()  // per second, sum of filtered^2
    private val rumbleTicks = ArrayList<Double>()  // the same per 0.1 s
    private var rumbleCount = 0  // 16 kHz samples filtered so far
    private val hops = HashMap<Int, ChimeHop>()  // the chimes' spectrum frames that a later second may need again
    private val chimeSpec = SegmentSpectrum(d.chime.window, d.chime.nwin, d.fs.toFloat())
    private val toneSpec = SegmentSpectrum(d.tone.window, d.tone.nfft, d.fs.toFloat())
    private val chimeDb = FloatArray(d.chime.nwin / 2 + 1)
    private val toneDb = FloatArray(d.tone.bins)
    private val toneMed = FloatArray(d.tone.bins)
    private val tonePool = FloatArray(d.tone.bins)

    // IMU, resampled to 100 Hz from t = 0
    private val accel = Resampler()
    private val gyro = Resampler()
    private val rot = Resampler()  // the OS's bias-corrected rotation rate
    // The gyro's bias as the OS has it (the gyro less the OS's rate), followed over quiet
    // seconds: the frame integrates the gyro less this (features/frames.py, live_gyro_rate),
    // and the OS's rate until there is one.
    private var liveBias: Vec3? = null
    private val firstBiases = ArrayList<Vec3>()  // what the first quiet seconds showed, until there are enough for a bias
    private val newBiases = ArrayList<Vec3>()  // what quiet seconds have shown that is a jump from the bias, if it may be believed
    private var lastQuiet = false  // whether the second before was quiet by the OS's rate
    private var frameQ = Quat.IDENTITY  // the phone's attitude in the gyro frame, at the next sample to integrate
    private val gyroLow = List(3) { SOSFilter(d.gyro_sos) }  // per axis: the low-pass before the gyro's level
    private val sway = List(3) { SOSFilter(d.sway_sos) }  // per axis of the gyro frame
    private var firstGyro: Vec3? = null  // where those filters start from
    private var firstAcc: Vec3? = null
    private val stillMedians = List(3) { ArrayList<Double>() }  // per axis, sorted: the gyro's median in each still second so far
    private var stillBias = doubleArrayOf(0.0, 0.0, 0.0)
    private val mag = FloatBuf(4096)  // |accel|, aligned with accel.out
    private var firstMag: Float? = null
    private val vib = SOSFilter(d.vib_sos)
    private val vibSum = ArrayList<Double>()
    private val vibFromFirst = SOSFilter(d.vib_sos)  // filtered from the first reading on rather than from 0
    private val vibTicks = ArrayList<Double>()  // that per 0.1 s
    private var recentGyro = emptyList<Vec3>()  // the last 0.5 s, low-passed
    private val accelSpec = SegmentSpectrum(d.accel.window, d.accel.nfft, 100f)
    private val accDb = FloatArray(d.accel.bins)
    private val accMed = FloatArray(d.accel.bins)
    private val accSeg = FloatArray(d.accel.nwin)

    /**
     * The accelerometer's power spectrum (dB) behind the latest [makeAccelSpec], before the
     * local floor was taken out: for display only.
     */
    var accelRaw = FloatArray(0)
        private set

    /**
     * Called with each accelerometer and rotation-rate sample as it is fed (for a replay's
     * [LiveDial]; a recording in progress gives it its samples as they are measured).
     */
    var onAccel: ((Double, Vec3) -> Unit)? = null
    var onRotationRate: ((Double, Vec3) -> Unit)? = null

    private class Attitude(val t: Double, val q: Quat, val accuracy: Int)

    private val attitude = ArrayDeque<Attitude>()
    private var attitudeFlip: Boolean? = null  // whether the quaternion has to be inverted to be phone -> world
    private var flipKeep = 0.0
    private var flipFlip = 0.0
    private var flipN = 0

    var nextPrompt = 0  // the next second whose prompt part is due
        private set
    var nextLate = 0  // the next second whose accelerometer spectrum is due
        private set

    // MARK: feeding

    /**
     * 48 kHz mono samples whose first sample was captured at recording time `t` (null:
     * straight after the previous buffer). Gaps are filled with silence.
     */
    fun addAudio48k(x: FloatArray, offset: Int = 0, count: Int = x.size - offset, t: Double?) {
        if (t != null) {
            val want = roundHalfAway(t * 48000).toLong()
            if (want - fed48 > 2400 || fed48 == 0L) {  // the start offset, or a gap of > 50 ms
                val pad = maxOf(want - fed48, 0L)
                var left = pad
                val zeros = FloatArray(48000)
                while (left > 0) {
                    val k = minOf(left, zeros.size.toLong()).toInt()
                    feed(zeros, 0, k)
                    left -= k
                }
            }
        }
        feed(x, offset, count)
    }

    /**
     * Audio already at the model's rate (`fs`), straight after what came before: for
     * generated audio (the sample ride), which needn't be made at 48 kHz to be decimated.
     */
    fun addAudio16k(x: FloatArray, offset: Int = 0, count: Int = x.size - offset) {
        val before = a16.size
        a16.append(x, offset, count)
        fed48 += 3L * count
        filterRumble(before)
    }

    private fun feed(x: FloatArray, offset: Int, count: Int) {
        if (count <= 0) return
        fed48 += count
        val before = a16.size
        decimator.process(x, offset, count, a16)
        filterRumble(before)
    }

    private fun filterRumble(before: Int) {
        for (i in before until a16.size) {
            val y = rumble.step(a16[i].toDouble())
            val sec = rumbleCount / fs
            if (sec >= rumbleSum.size) rumbleSum.add(0.0)
            rumbleSum[sec] = rumbleSum[sec] + y * y
            val tick = rumbleCount / (fs / 10)
            if (tick >= rumbleTicks.size) rumbleTicks.add(0.0)
            rumbleTicks[tick] = rumbleTicks[tick] + y * y
            rumbleCount += 1
        }
    }

    fun addAccel(t: Double, v: Vec3) {
        onAccel?.invoke(t, v)
        val before = accel.out.size
        accel.add(t, v)
        for (i in before until accel.out.size) {
            val m = accel.out[i].length
            if (firstMag == null) firstMag = m.toFloat()
            mag.append(m.toFloat())
            val k = accel.base + i
            val y = vib.step(m)
            if (k / 100 >= vibSum.size) vibSum.add(0.0)
            vibSum[k / 100] = vibSum[k / 100] + y * y
            val yTick = vibFromFirst.step(m - firstMag!!)
            if (k / 10 >= vibTicks.size) vibTicks.add(0.0)
            vibTicks[k / 10] = vibTicks[k / 10] + yTick * yTick
        }
    }

    fun addGyro(t: Double, v: Vec3) = gyro.add(t, v)

    /**
     * One sample of the OS's device motion: its attitude quaternion (x, y, z, w), its
     * rotation rate with the gyro's bias out (rad/s), gravity (phone axes, in g, iOS's sign)
     * and the magnetometer's calibration accuracy.
     */
    fun addDeviceMotion(t: Double, attitude: Quat, rotationRate: Vec3, gravity: Vec3, magAccuracy: Int) {
        val q = attitude / attitude.length
        if (attitudeFlip == null) {
            // whichever sense of the quaternion sends gravity straight down is phone -> world
            flipKeep += q.rotate(gravity).z
            flipFlip += q.conjugate.rotate(gravity).z
            flipN += 1
            if (flipN >= 100) attitudeFlip = flipKeep > flipFlip
        }
        this.attitude.addLast(Attitude(t, q, magAccuracy))
        onRotationRate?.invoke(t, rotationRate)
        rot.add(t, rotationRate)
    }

    // MARK: producing

    /** Whether the prompt part of second `nextPrompt` can be made from what has arrived. */
    val promptReady: Boolean
        get() {
            val n = nextPrompt
            return a16Base + a16.size >= (n + 1) * fs + d.chime.nwin &&
                accel.count >= 100 * (n + 1) && gyro.count >= 100 * (n + 1) &&
                (!deviceMotion || rot.count >= 100 * (n + 1))
        }

    /** Everything but the accelerometer line spectrum (`accelSpec` is left empty). */
    fun makePromptFrame(): Frame {
        val n = nextPrompt
        val f = Frame(n)
        chimes(n, f)
        tone(n, f)
        f.rumbleDb = (10 * log10(rumbleSum[n] / fs + 1e-16)).toFloat()
        f.vibDb = (10 * log10(vibSum[n] / 100 + 1e-16)).toFloat()
        for (i in 0 until 10) {
            f.ticks[i].rumbleDb = (10 * log10(rumbleTicks[10 * n + i] / (fs / 10) + 1e-16)).toFloat()
            f.ticks[i].vibDb = (10 * log10(vibTicks[10 * n + i] / 10 + 1e-16)).toFloat()
        }
        val swayTicks = DoubleArray(10)

        // the gyro frame (features/frames.py, gyro_frame): each accelerometer sample turned
        // back by the rotation integrated up to it
        f.liveOK = deviceMotion || stillMedians[0].size >= gyroStillMin
        var sumSq = 0.0
        var accSum = Vec3()
        var gyroSum = Vec3()
        var liveSum = Vec3()
        var rotSum = Vec3()
        var rotSq = 0.0
        for (k in (100 * n) until (100 * n + 100)) {
            val a = accel[k]
            val g = gyro[k]
            accSum += a
            gyroSum += g
            sumSq += g.lengthSquared
            if (k == 100 * n + 50) f.liveQ = single(frameQ)
            val acc = frameQ.rotate(a)
            liveSum += acc
            val tick = (k - 100 * n) / 10
            f.ticks[tick].acc += acc / 10.0
            val rate: Vec3
            if (deviceMotion) {
                val r = rot[k]
                rotSum += r
                rotSq += r.lengthSquared
                rate = liveBias?.let { g - it } ?: r
            } else {
                rate = Vec3(g.x - stillBias[0], g.y - stillBias[1], g.z - stillBias[2])
            }
            // the carbody's sway (features/frames.py, sway_cov)
            val shake = filtered(sway, acc - (firstAcc ?: acc.also { firstAcc = it })) * gravity
            f.swayCov.addOuter(shake, shake)
            swayTicks[tick] += shake.lengthSquared
            val ang = rate / 100.0
            val th = ang.length
            val half = if (th > 1e-12) sin(th / 2) / th else 0.5
            val q = frameQ * Quat(half * ang.x, half * ang.y, half * ang.z, cos(th / 2))
            frameQ = q / q.length
        }
        f.accMean = single(accSum / 100.0)
        f.gyroMean = single(gyroSum / 100.0)
        f.accLive = single(liveSum / 100.0)
        f.swayCov = single(Mat3(DoubleArray(9) { f.swayCov.m[it] / 100 }))
        // the AC part only: less each axis's mean over the second, so neither the gyro's bias
        // nor a curve's steady yaw counts; and below 10 Hz only, so that a surface's rocking
        // doesn't (features/frames.py, gyro_ac_rms)
        val raw = List(100) { gyro[100 * n + it] }
        val start = firstGyro ?: raw[0].also { firstGyro = it }
        val low = raw.map { filtered(gyroLow, it - start) }
        f.gyroRms = (0.5 * log10(variance(low) + 1e-12)).toFloat()
        for (i in 0 until 10) {
            recentGyro = (recentGyro + low.subList(10 * i, 10 * i + 10)).takeLast(50)
            f.ticks[i].gyroRms = (0.5 * log10(variance(recentGyro) + 1e-12)).toFloat()
            f.ticks[i].swayDb = (10 * log10(maxOf(swayTicks[i] / 10, 1e-12))).toFloat()
        }
        if (deviceMotion) {
            // from the next second on: after two quiet seconds running the bias moves towards
            // what this second shows, a little at most, and not at all if that is a jump;
            // unless enough seconds running show the same jump with the phone lying still and
            // the OS's rate at zero, as it is if its bias is right
            val quiet = sqrt(rotSq / 100) < liveQuietRms
            if (quiet && lastQuiet) {
                val shown = (gyroSum - rotSum) / 100.0
                val bias = liveBias
                if (bias != null) {
                    val diff = shown - bias
                    if (diff.length <= liveBiasJump) {
                        val sl = liveBiasSlew
                        liveBias = bias + Vec3(diff.x.coerceIn(-sl, sl), diff.y.coerceIn(-sl, sl), diff.z.coerceIn(-sl, sl))
                        newBiases.clear()
                    } else if (sqrt(variance(raw)) < liveReanchorAC && (rotSum / 100.0).length < liveBiasJump) {
                        if (newBiases.isNotEmpty() && (shown - newBiases[0]).length > liveBiasJump) newBiases.clear()
                        newBiases.add(shown)
                        if (newBiases.size >= liveBiasInit) {
                            liveBias = median(newBiases)
                            newBiases.clear()
                        }
                    }
                } else {
                    // the median of the first few, so that one bad second can't set it
                    firstBiases.add(shown)
                    if (firstBiases.size >= liveBiasInit) liveBias = median(firstBiases)
                }
            }
            lastQuiet = quiet
        }
        if (!deviceMotion && sqrt(sumSq / 100) < gyroStill) {
            // a still second shows the gyro's bias: from the next second on it is the median
            // over the still seconds so far (features/frames.py, still_bias)
            val x = DoubleArray(100)
            for (axis in 0..2) {
                for (i in 0 until 100) x[i] = gyro[100 * n + i][axis]
                x.sort()
                val m = (x[49] + x[50]) / 2
                val list = stillMedians[axis]
                val at = list.indexOfFirst { it > m }.let { if (it < 0) list.size else it }
                list.add(at, m)
                val c = list.size
                stillBias[axis] = if (c % 2 == 1) list[c / 2] else (list[c / 2 - 1] + list[c / 2]) / 2
            }
        }

        // the OS's attitude at the second's middle: the first sample from then on
        val centre = n + 0.5
        if (attitudeFlip == null && flipN > 0) attitudeFlip = flipKeep > flipFlip
        attitudeFlip?.let { flip ->
            while (attitude.size >= 2 && attitude[0].t < centre) attitude.removeFirst()
            attitude.firstOrNull()?.let { a ->
                f.attitude = single(if (flip) a.q.conjugate else a.q)
                f.magAccuracy = a.accuracy
            }
        }

        nextPrompt += 1
        // drop what no later second needs
        val keepAudio = nextPrompt * fs - d.chime.nwin - a16Base
        if (keepAudio > fs) {
            a16.removeFirst(keepAudio)
            a16Base += keepAudio
        }
        if (100 * nextPrompt - gyro.base > 500) gyro.trim(100 * nextPrompt)
        if (100 * nextPrompt - rot.base > 500) rot.trim(100 * nextPrompt)
        return f
    }

    private fun filtered(f: List<SOSFilter>, x: Vec3) = Vec3(f[0].step(x.x), f[1].step(x.y), f[2].step(x.z))

    /** The mean squared distance from the mean. */
    private fun variance(x: List<Vec3>): Double {
        var mean = Vec3()
        for (v in x) mean += v
        mean /= x.size.toDouble()
        var sum = 0.0
        for (v in x) sum += (v - mean).lengthSquared
        return sum / x.size
    }

    /** Per axis. */
    private fun median(x: List<Vec3>): Vec3 {
        fun of(axis: Int): Double {
            val s = x.map { it[axis] }.sorted()
            val m = s.size
            return if (m % 2 == 1) s[m / 2] else (s[m / 2 - 1] + s[m / 2]) / 2
        }
        return Vec3(of(0), of(1), of(2))
    }

    /** Whether the accelerometer line spectrum of second `nextLate` can be made. */
    val lateReady: Boolean
        get() = nextLate < nextPrompt && accel.count >= 100 * nextLate + d.accel.nwin - 206

    /** The accelerometer line spectrum of second `nextLate`: 5.12 s centred on its middle. */
    fun makeAccelSpec(): FloatArray {
        val n = nextLate
        val start = 100 * n - 206
        for (i in 0 until d.accel.nwin) {
            val k = start + i
            accSeg[i] = if (k < 0) (firstMag ?: 1f) else mag[maxOf(k, accel.base) - accel.base]
        }
        accelSpec.db(accSeg, 0, accDb)
        accelRaw = accDb.copyOf()
        Filters.median(accDb, d.accel.median, accMed)
        for (i in accDb.indices) accDb[i] -= accMed[i]
        val out = FloatArray(accDb.size)
        Filters.maximum(accDb, d.accel.pool, out)
        nextLate += 1
        val keepImu = 100 * nextLate - 300
        if (keepImu - accel.base > 500) {
            mag.removeFirst(keepImu - accel.base)
            accel.trim(keepImu)
        }
        return out
    }

    private fun chimes(n: Int, f: Frame) {
        // STFT frames whose middle falls in this second
        val c = d.chime
        val lo = maxOf(0, ceil((fs * n - c.nwin / 2).toDouble() / c.hop).toInt())
        val hi = (fs * (n + 1) - c.nwin / 2 - 1) / c.hop
        val on = intArrayOf(0, 0)
        var total = 0
        if (hi >= lo) {
            for (i in lo..hi) {
                val h = hop(i)
                total += 1
                if (h.open.count { it > c.db } >= c.min_partials) on[0] += 1
                // not the door-close chime: a horn, which has its partials but not its fundamental
                if (h.close.count { it > c.db } >= c.min_partials && h.closeFund > c.fundamental_db) on[1] += 1
            }
        }
        // the ticks: the frames that end in each (by the last sample: none from after it)
        for (i in 0 until 10) {
            val end = fs / 10 * (10 * n + i)
            val first = maxOf(0, (end - c.nwin + c.hop - 1) / c.hop)
            val last = (end + fs / 10 - c.nwin - 1) / c.hop
            if (end + fs / 10 <= c.nwin || first > last) continue
            val t = f.ticks[i]
            t.openP1 = Float.NEGATIVE_INFINITY; t.openP2 = Float.NEGATIVE_INFINITY
            t.closeP1 = Float.NEGATIVE_INFINITY; t.closeP2 = Float.NEGATIVE_INFINITY; t.closeFund = Float.NEGATIVE_INFINITY
            for (k in first..last) {
                val h = hop(k)
                val o = h.open.sortedDescending()
                val cl = h.close.sortedDescending()
                t.openP1 = maxOf(t.openP1, o[0]); t.openP2 = maxOf(t.openP2, o[1])
                t.closeP1 = maxOf(t.closeP1, cl[0]); t.closeP2 = maxOf(t.closeP2, cl[1]); t.closeFund = maxOf(t.closeFund, h.closeFund)
            }
        }
        val done = (fs * (n + 1) - c.nwin) / c.hop  // the next second's start after this
        hops.keys.removeAll { it < done }
        f.openChime = on[0].toFloat() / maxOf(total, 1)
        f.closeChime = on[1].toFloat() / maxOf(total, 1)
    }

    /** How far each of the chimes' partials stands out in one frame of their spectrum, dB. */
    private class ChimeHop(
        val open: List<Float>,  // all 0 if it is no door-open chime: a tone an octave below, whose even harmonics land on its partials
        val close: List<Float>,
        val closeFund: Float,
    )

    private fun hop(i: Int): ChimeHop = hops.getOrPut(i) {
        val c = d.chime
        chimeSpec.db(a16.data, i * c.hop - a16Base, chimeDb)
        val vetoed = c.open_veto.isNotEmpty() && c.open_veto.all { prominence(it) > c.db }
        ChimeHop(c.open.map { if (vetoed) 0f else prominence(it) }, c.close.map(::prominence), prominence(c.close_fundamental))
    }

    /** dB of the strongest bin at a partial over the median of the bins to either side. */
    private fun prominence(b: Model.Bins): Float {
        var peak = Float.NEGATIVE_INFINITY
        for (k in b.`in`) if (chimeDb[k] > peak) peak = chimeDb[k]
        val side = FloatArray(b.side.size) { chimeDb[b.side[it]] }
        side.sort()
        val m = side.size
        return peak - if (m % 2 == 1) side[m / 2] else (side[m / 2 - 1] + side[m / 2]) / 2
    }

    private fun tone(n: Int, f: Frame) {
        val t = d.tone
        val hop = t.hop!!
        val per = fs / hop
        val spec = FloatArray(t.bins)
        val raw = FloatArray(t.bins)
        for (i in (per * n) until (per * n + per)) {
            val s = i * hop - a16Base
            toneSpec.db(a16.data, s, toneDb)
            for (k in raw.indices) raw[k] += toneDb[k]
            Filters.median(toneDb, t.median, toneMed)
            for (k in toneDb.indices) toneDb[k] -= toneMed[k]
            Filters.maximum(toneDb, t.pool, tonePool)
            for (k in spec.indices) spec[k] += tonePool[k]
        }
        val scale = 1f / per
        for (k in spec.indices) { spec[k] *= scale; raw[k] *= scale }
        f.toneSpec = spec
        f.toneRaw = raw
    }
}
