import Foundation

/// 8비트 RGB 이미지와, 파이썬 쪽 OpenCV 처리와 같은 결과를 내는 최소한의 연산.
public struct RGBImage: Sendable, Equatable {
    public let width: Int, height: Int
    public var pixels: [UInt8]  // R, G, B 순서로 행 우선

    public init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(pixels.count == width * height * 3)
        self.width = width; self.height = height; self.pixels = pixels
    }

    public func flipped() -> RGBImage {
        var out = pixels
        for y in 0..<height {
            for x in 0..<width {
                let s = (y * width + width - 1 - x) * 3, d = (y * width + x) * 3
                out[d] = pixels[s]; out[d + 1] = pixels[s + 1]; out[d + 2] = pixels[s + 2]
            }
        }
        return RGBImage(width: width, height: height, pixels: out)
    }

    /// 출력 (x, y) 마다 map 이 알려 주는 입력 위치를 양선형 보간. 밖은 가장자리 값 반복.
    func remapped(width w: Int, height h: Int, _ map: (Int, Int) -> (Double, Double)) -> RGBImage {
        var out = [UInt8](repeating: 0, count: w * h * 3)
        pixels.withUnsafeBufferPointer { src in
            for y in 0..<h {
                for x in 0..<w {
                    var (sx, sy) = map(x, y)
                    sx = min(max(sx, -1), Double(width)); sy = min(max(sy, -1), Double(height))
                    let fx0 = sx.rounded(.down), fy0 = sy.rounded(.down)
                    let fx = sx - fx0, fy = sy - fy0
                    let x0 = min(max(Int(fx0), 0), width - 1), x1 = min(max(Int(fx0) + 1, 0), width - 1)
                    let y0 = min(max(Int(fy0), 0), height - 1), y1 = min(max(Int(fy0) + 1, 0), height - 1)
                    for c in 0..<3 {
                        let a = Double(src[(y0 * width + x0) * 3 + c]), b = Double(src[(y0 * width + x1) * 3 + c])
                        let d = Double(src[(y1 * width + x0) * 3 + c]), e = Double(src[(y1 * width + x1) * 3 + c])
                        let v = (a * (1 - fx) + b * fx) * (1 - fy) + (d * (1 - fx) + e * fx) * fy
                        out[(y * w + x) * 3 + c] = UInt8(min(max(v.rounded(), 0), 255))
                    }
                }
            }
        }
        return RGBImage(width: w, height: h, pixels: out)
    }

    /// 0~255 밝기 (OpenCV RGB2GRAY 와 같은 가중치)
    var gray: [Float] {
        (0..<(width * height)).map { (i: Int) -> Float in
            let r = Float(pixels[i * 3]), g = Float(pixels[i * 3 + 1]), b = Float(pixels[i * 3 + 2])
            let v: Float = 0.299 * r + 0.587 * g + 0.114 * b
            return v.rounded()
        }
    }

    /// Lab (L 0~100, a, b). OpenCV 8비트 변환처럼 정수로 반올림한 뒤 되돌린 값.
    var lab: (L: [Float], a: [Float], b: [Float]) {
        let n = width * height
        var L = [Float](repeating: 0, count: n), A = L, B = L
        let lin = (0..<256).map { i -> Double in
            let v = Double(i) / 255
            return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
        }
        func f(_ t: Double) -> Double { t > 0.008856 ? cbrt(t) : 7.787 * t + 16.0 / 116 }
        for i in 0..<n {
            let r = lin[Int(pixels[i * 3])], g = lin[Int(pixels[i * 3 + 1])], b = lin[Int(pixels[i * 3 + 2])]
            let X = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456
            let Y = 0.212671 * r + 0.715160 * g + 0.072169 * b
            let Z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754
            let l = Y > 0.008856 ? 116 * cbrt(Y) - 16 : 903.3 * Y
            L[i] = Float((l * 255 / 100).rounded() * 100 / 255)
            A[i] = Float((500 * (f(X) - f(Y))).rounded())
            B[i] = Float((200 * (f(Y) - f(Z))).rounded())
        }
        return (L, A, B)
    }
}

/// 이미지와 같은 크기의 참/거짓 지도.
struct Mask {
    let width: Int, height: Int
    var on: [Bool]

    init(width: Int, height: Int) {
        self.width = width; self.height = height
        on = [Bool](repeating: false, count: width * height)
    }

    /// 점들의 볼록 껍질 안쪽(경계 포함)을 채움.
    mutating func fillHull(_ points: [(Int, Int)]) {
        let hull = convexHull(points)
        guard let top = hull.map(\.1).min(), let bottom = hull.map(\.1).max() else { return }
        for y in max(top, 0)...max(min(bottom, height - 1), max(top, 0)) where y < height {
            var lo = Double.infinity, hi = -Double.infinity
            for i in hull.indices {
                let (x0, y0) = hull[i], (x1, y1) = hull[(i + 1) % hull.count]
                if y0 == y1 {
                    if y == y0 { lo = min(lo, Double(min(x0, x1))); hi = max(hi, Double(max(x0, x1))) }
                } else if y >= min(y0, y1) && y <= max(y0, y1) {
                    // 8방향 선: 한 행에서 선이 지나는 x 범위(위아래 반 칸)까지 포함
                    let slope = Double(x1 - x0) / Double(y1 - y0)
                    for dy in [-0.5, 0.5] {
                        let yy = min(max(Double(y) + dy, Double(min(y0, y1))), Double(max(y0, y1)))
                        let edge = Double(x0) + slope * (yy - Double(y0))
                        let mid = Double(x0) + slope * (Double(y) - Double(y0))
                        let v = abs(slope) > 1 ? edge : mid
                        lo = min(lo, v); hi = max(hi, v)
                    }
                }
            }
            guard lo <= hi else { continue }
            let a = max(Int(lo.rounded()), 0), b = min(Int(hi.rounded()), width - 1)
            if a <= b { for x in a...b { on[y * width + x] = true } }
        }
    }

    /// 정사각 창 팽창(grow) 또는 침식. 이미지 밖은 무시.
    func morph(size: Int, grow: Bool) -> Mask {
        let r = size / 2
        func pass(_ src: [Bool], horizontal: Bool) -> [Bool] {
            var out = src
            for y in 0..<height {
                for x in 0..<width {
                    var v = !grow
                    for k in -r...r {
                        let xx = horizontal ? x + k : x, yy = horizontal ? y : y + k
                        guard xx >= 0, yy >= 0, xx < width, yy < height else { continue }
                        if src[yy * width + xx] == grow { v = grow; break }
                    }
                    out[y * width + x] = v
                }
            }
            return out
        }
        var m = self
        m.on = pass(pass(on, horizontal: true), horizontal: false)
        return m
    }

    func combine(_ other: Mask, _ op: (Bool, Bool) -> Bool) -> Mask {
        var m = self
        for i in on.indices { m.on[i] = op(on[i], other.on[i]) }
        return m
    }

    /// 행마다의 중심선 기준 거울상과 합집합.
    func symmetrized(midline mid: [Double]) -> Mask {
        var m = self
        for y in 0..<height {
            for x in 0..<width where !on[y * width + x] {
                let sx = Int((2 * mid[y] - Double(x)).rounded(.toNearestOrEven))
                if sx >= 0 && sx < width && on[y * width + sx] { m.on[y * width + x] = true }
            }
        }
        return m
    }
}

func convexHull(_ input: [(Int, Int)]) -> [(Int, Int)] {
    let pts = input.sorted { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
    guard pts.count > 2 else { return pts }
    func cross(_ o: (Int, Int), _ a: (Int, Int), _ b: (Int, Int)) -> Int {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    }
    func half(_ seq: [(Int, Int)]) -> [(Int, Int)] {
        var h = [(Int, Int)]()
        for p in seq {
            while h.count >= 2 && cross(h[h.count - 2], h[h.count - 1], p) <= 0 { h.removeLast() }
            h.append(p)
        }
        h.removeLast()
        return h
    }
    let hull = half(pts) + half(pts.reversed())
    return hull.isEmpty ? [pts[0]] : hull
}

/// 3x3 필터 (가장자리는 OpenCV 기본값인 reflect-101).
func filter3(_ src: [Float], width: Int, height: Int, _ k: [Float]) -> [Float] {
    func r(_ i: Int, _ n: Int) -> Int { i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i) }
    var out = src
    for y in 0..<height {
        for x in 0..<width {
            var s: Float = 0
            for j in 0..<3 {
                let row = r(y + j - 1, height) * width
                for i in 0..<3 where k[j * 3 + i] != 0 { s += k[j * 3 + i] * src[row + r(x + i - 1, width)] }
            }
            out[y * width + x] = s
        }
    }
    return out
}
