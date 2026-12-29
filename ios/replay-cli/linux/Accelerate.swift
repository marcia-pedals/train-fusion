import Foundation

public typealias vDSP_Length = UInt
public typealias FFTRadix = Int32
public typealias FFTDirection = Int32
public let kFFTRadix2: Int = 0
public let FFT_FORWARD: Int = 1

public struct DSPComplex {
    public var real: Float
    public var imag: Float
    public init(real: Float = 0, imag: Float = 0) {
        self.real = real
        self.imag = imag
    }
}

public struct DSPSplitComplex {
    public var realp: UnsafeMutablePointer<Float>
    public var imagp: UnsafeMutablePointer<Float>
    public init(realp: UnsafeMutablePointer<Float>, imagp: UnsafeMutablePointer<Float>) {
        self.realp = realp
        self.imagp = imagp
    }
}

final class FFTPlan {
    let maxN: Int
    var cache: [Int: (cosT: [Double], sinT: [Double], rev: [Int])] = [:]

    init(log2n: Int) {
        self.maxN = 1 << log2n
        _ = tables(for: maxN)
    }

    func tables(for n: Int) -> (cosT: [Double], sinT: [Double], rev: [Int]) {
        if let t = cache[n] { return t }
        var cosT = [Double](repeating: 0, count: n / 2)
        var sinT = [Double](repeating: 0, count: n / 2)
        for k in 0..<(n / 2) {
            let ang = -2.0 * Double.pi * Double(k) / Double(n)
            cosT[k] = cos(ang)
            sinT[k] = sin(ang)
        }
        let bits = n.trailingZeroBitCount
        var rev = [Int](repeating: 0, count: n)
        for i in 0..<n {
            var x = i, r = 0
            for _ in 0..<bits {
                r = (r << 1) | (x & 1)
                x >>= 1
            }
            rev[i] = r
        }
        let t = (cosT, sinT, rev)
        cache[n] = t
        return t
    }
}

public typealias FFTSetup = UnsafeMutableRawPointer

public func vDSP_create_fftsetup(_ log2n: vDSP_Length, _ radix: FFTRadix) -> FFTSetup? {
    let plan = FFTPlan(log2n: Int(log2n))
    return Unmanaged.passRetained(plan).toOpaque()
}

public func vDSP_destroy_fftsetup(_ setup: FFTSetup?) {
    guard let setup else { return }
    Unmanaged<FFTPlan>.fromOpaque(setup).release()
}

public func vDSP_ctoz(
    _ c: UnsafePointer<DSPComplex>, _ ic: Int,
    _ z: UnsafeMutablePointer<DSPSplitComplex>, _ iz: Int,
    _ n: vDSP_Length
) {
    // In vDSP, ic is a stride in Floats (ic == 2 => 1 DSPComplex per step).
    let stepC = ic / 2
    let rp = z.pointee.realp
    let ip = z.pointee.imagp
    for k in 0..<Int(n) {
        let v = c[k * stepC]
        rp[k * iz] = v.real
        ip[k * iz] = v.imag
    }
}

public func vDSP_fft_zrip(
    _ setup: FFTSetup, _ io: UnsafeMutablePointer<DSPSplitComplex>,
    _ stride: Int, _ log2n: vDSP_Length, _ dir: FFTDirection
) {
    precondition(stride == 1 && dir == FFTDirection(FFT_FORWARD))
    let n = 1 << Int(log2n)
    let half = n / 2
    let plan = Unmanaged<FFTPlan>.fromOpaque(setup).takeUnretainedValue()
    let (cosT, sinT, rev) = plan.tables(for: n)
    let rp = io.pointee.realp
    let ip = io.pointee.imagp

    var re = [Double](repeating: 0, count: n)
    var im = [Double](repeating: 0, count: n)
    for k in 0..<half {
        re[rev[2 * k]] = Double(rp[k])
        re[rev[2 * k + 1]] = Double(ip[k])
    }

    var size = 2
    while size <= n {
        let h = size / 2
        let step = n / size
        var start = 0
        while start < n {
            var k = 0
            for j in start..<(start + h) {
                let c = cosT[k]
                let s = sinT[k]
                let l = j + h
                let tr = re[l] * c - im[l] * s
                let ti = re[l] * s + im[l] * c
                re[l] = re[j] - tr
                im[l] = im[j] - ti
                re[j] += tr
                im[j] += ti
                k += step
            }
            start += size
        }
        size <<= 1
    }

    // Match vDSP's packed real FFT output: 2x true DFT, re[0] = 2*DC, im[0] = 2*Nyquist.
    rp[0] = Float(2.0 * re[0])
    ip[0] = Float(2.0 * re[half])
    for k in 1..<half {
        rp[k] = Float(2.0 * re[k])
        ip[k] = Float(2.0 * im[k])
    }
}

public func vDSP_svesq(
    _ a: UnsafePointer<Float>, _ ia: Int,
    _ c: UnsafeMutablePointer<Float>, _ n: vDSP_Length
) {
    var sum = 0.0
    for i in 0..<Int(n) {
        let v = Double(a[i * ia])
        sum += v * v
    }
    c.pointee = Float(sum)
}

public func vDSP_meanv(
    _ a: UnsafePointer<Float>, _ ia: Int,
    _ c: UnsafeMutablePointer<Float>, _ n: vDSP_Length
) {
    var sum = 0.0
    for i in 0..<Int(n) { sum += Double(a[i * ia]) }
    c.pointee = Float(sum / Double(n))
}

public func vDSP_vsadd(
    _ a: UnsafePointer<Float>, _ ia: Int,
    _ b: UnsafePointer<Float>,
    _ c: UnsafeMutablePointer<Float>, _ ic: Int, _ n: vDSP_Length
) {
    let s = b.pointee
    for i in 0..<Int(n) { c[i * ic] = a[i * ia] + s }
}

public func vDSP_vmul(
    _ a: UnsafePointer<Float>, _ ia: Int,
    _ b: UnsafePointer<Float>, _ ib: Int,
    _ c: UnsafeMutablePointer<Float>, _ ic: Int, _ n: vDSP_Length
) {
    for i in 0..<Int(n) { c[i * ic] = a[i * ia] * b[i * ib] }
}

public func vDSP_vclr(_ c: UnsafeMutablePointer<Float>, _ ic: Int, _ n: vDSP_Length) {
    for i in 0..<Int(n) { c[i * ic] = 0 }
}

public func vDSP_vadd(
    _ a: UnsafePointer<Float>, _ ia: Int,
    _ b: UnsafePointer<Float>, _ ib: Int,
    _ c: UnsafeMutablePointer<Float>, _ ic: Int, _ n: vDSP_Length
) {
    for i in 0..<Int(n) { c[i * ic] = a[i * ia] + b[i * ib] }
}

public func vDSP_vsub(
    _ b: UnsafePointer<Float>, _ ib: Int,
    _ a: UnsafePointer<Float>, _ ia: Int,
    _ c: UnsafeMutablePointer<Float>, _ ic: Int, _ n: vDSP_Length
) {
    // vDSP_vsub computes C = A - B (second input minus first input).
    for i in 0..<Int(n) { c[i * ic] = a[i * ia] - b[i * ib] }
}

public func vDSP_vsmul(
    _ a: UnsafePointer<Float>, _ ia: Int,
    _ b: UnsafePointer<Float>,
    _ c: UnsafeMutablePointer<Float>, _ ic: Int, _ n: vDSP_Length
) {
    let s = b.pointee
    for i in 0..<Int(n) { c[i * ic] = a[i * ia] * s }
}

public func vDSP_desamp(
    _ a: UnsafePointer<Float>, _ df: Int,
    _ f: UnsafePointer<Float>,
    _ c: UnsafeMutablePointer<Float>,
    _ n: vDSP_Length, _ p: vDSP_Length
) {
    let np = Int(p)
    for k in 0..<Int(n) {
        let base = k * df
        var s: Float = 0
        for j in 0..<np { s += a[base + j] * f[j] }
        c[k] = s
    }
}
