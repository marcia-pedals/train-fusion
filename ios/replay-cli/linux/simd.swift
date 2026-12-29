import Foundation

@inlinable
public func simd_dot(_ a: SIMD2<Double>, _ b: SIMD2<Double>) -> Double {
    a.x * b.x + a.y * b.y
}

@inlinable
public func simd_dot(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double {
    a.x * b.x + a.y * b.y + a.z * b.z
}

@inlinable
public func simd_dot(_ a: SIMD4<Double>, _ b: SIMD4<Double>) -> Double {
    a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
}

@inlinable
public func simd_cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
    SIMD3(a.y * b.z - a.z * b.y,
          a.z * b.x - a.x * b.z,
          a.x * b.y - a.y * b.x)
}

@inlinable
public func simd_length_squared(_ v: SIMD2<Double>) -> Double { simd_dot(v, v) }

@inlinable
public func simd_length_squared(_ v: SIMD3<Double>) -> Double { simd_dot(v, v) }

@inlinable
public func simd_length_squared(_ v: SIMD4<Double>) -> Double { simd_dot(v, v) }

@inlinable
public func simd_length(_ v: SIMD2<Double>) -> Double { simd_dot(v, v).squareRoot() }

@inlinable
public func simd_length(_ v: SIMD3<Double>) -> Double { simd_dot(v, v).squareRoot() }

@inlinable
public func simd_length(_ v: SIMD4<Double>) -> Double { simd_dot(v, v).squareRoot() }

@inlinable
public func simd_clamp(_ x: Double, _ lo: Double, _ hi: Double) -> Double {
    min(max(x, lo), hi)
}

@inlinable
public func simd_clamp(_ x: SIMD2<Double>, _ lo: SIMD2<Double>, _ hi: SIMD2<Double>) -> SIMD2<Double> {
    SIMD2(min(max(x.x, lo.x), hi.x), min(max(x.y, lo.y), hi.y))
}

@inlinable
public func simd_clamp(_ x: SIMD3<Double>, _ lo: SIMD3<Double>, _ hi: SIMD3<Double>) -> SIMD3<Double> {
    SIMD3(min(max(x.x, lo.x), hi.x), min(max(x.y, lo.y), hi.y), min(max(x.z, lo.z), hi.z))
}

@inlinable
public func simd_clamp(_ x: SIMD4<Double>, _ lo: SIMD4<Double>, _ hi: SIMD4<Double>) -> SIMD4<Double> {
    SIMD4(min(max(x.x, lo.x), hi.x), min(max(x.y, lo.y), hi.y),
          min(max(x.z, lo.z), hi.z), min(max(x.w, lo.w), hi.w))
}

public struct simd_double2x2: Sendable {
    public var columns: (SIMD2<Double>, SIMD2<Double>)

    public init() {
        columns = (SIMD2<Double>(0, 0), SIMD2<Double>(0, 0))
    }

    public init(columns: (SIMD2<Double>, SIMD2<Double>)) {
        self.columns = columns
    }

    public subscript(_ col: Int, _ row: Int) -> Double {
        get {
            switch col {
            case 0: return columns.0[row]
            case 1: return columns.1[row]
            default: preconditionFailure("column out of range")
            }
        }
        set {
            switch col {
            case 0: columns.0[row] = newValue
            case 1: columns.1[row] = newValue
            default: preconditionFailure("column out of range")
            }
        }
    }

    public var transpose: simd_double2x2 {
        simd_double2x2(columns: (
            SIMD2(columns.0.x, columns.1.x),
            SIMD2(columns.0.y, columns.1.y)
        ))
    }

    public static func * (_ m: simd_double2x2, _ v: SIMD2<Double>) -> SIMD2<Double> {
        m.columns.0 * v.x + m.columns.1 * v.y
    }

    public static func * (_ a: simd_double2x2, _ b: simd_double2x2) -> simd_double2x2 {
        simd_double2x2(columns: (a * b.columns.0, a * b.columns.1))
    }
}

public struct simd_double3x3: Sendable {
    public var columns: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)

    public init() {
        let z = SIMD3<Double>(0, 0, 0)
        columns = (z, z, z)
    }

    public init(columns: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)) {
        self.columns = columns
    }

    public subscript(_ col: Int, _ row: Int) -> Double {
        get {
            switch col {
            case 0: return columns.0[row]
            case 1: return columns.1[row]
            case 2: return columns.2[row]
            default: preconditionFailure("column out of range")
            }
        }
        set {
            switch col {
            case 0: columns.0[row] = newValue
            case 1: columns.1[row] = newValue
            case 2: columns.2[row] = newValue
            default: preconditionFailure("column out of range")
            }
        }
    }

    public static func += (_ a: inout simd_double3x3, _ b: simd_double3x3) {
        a.columns.0 += b.columns.0
        a.columns.1 += b.columns.1
        a.columns.2 += b.columns.2
    }

    public static func * (_ m: simd_double3x3, _ s: Double) -> simd_double3x3 {
        simd_double3x3(columns: (m.columns.0 * s, m.columns.1 * s, m.columns.2 * s))
    }

    public static func * (_ m: simd_double3x3, _ v: SIMD3<Double>) -> SIMD3<Double> {
        m.columns.0 * v.x + m.columns.1 * v.y + m.columns.2 * v.z
    }
}
