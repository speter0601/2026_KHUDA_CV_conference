import Foundation

/// 얼굴 랜드마크 기하 계산. 파이썬 khuda_cv/face.py 와 같은 규칙.
/// 부호: yaw > 0 = 본인 왼뺨이 더 보임(왼얼). 입력은 거울 반전하지 않은 원본 좌표.
public typealias Vec3 = SIMD3<Double>

public struct HeadPose: Equatable, Sendable {
    public var yaw: Double, pitch: Double, roll: Double
    public init(yaw: Double, pitch: Double, roll: Double) {
        self.yaw = yaw; self.pitch = pitch; self.roll = roll
    }

    /// MediaPipe 얼굴 변환 행렬의 회전 부분(행 우선 R[행][열])을 도 단위 각도로.
    public init(rotation R: [[Double]]) {
        let deg = 180 / Double.pi
        pitch = atan2(R[2][1], R[2][2]) * deg
        yaw = -asin(-max(-1, min(1, R[2][0]))) * deg
        roll = atan2(R[1][0], R[0][0]) * deg
    }
}

public enum FaceIndex {
    public static let midline = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16,
                                 17, 18, 200, 199, 175, 152]
    static let rightEye = [33, 133, 159, 145], leftEye = [263, 362, 386, 374]
    static let brow = [[70, 63, 105, 66, 107], [300, 293, 334, 296, 336]]
    static let cheek = [[234, 93, 132], [454, 323, 361]]
    static let jaw = [[172, 136, 150], [397, 365, 379]]
    static let eyes = [[70, 63, 105, 66, 107, 55, 193, 245, 128, 121, 120, 119, 118, 117, 111, 35, 124, 46, 53, 52, 65],
                       [300, 293, 334, 296, 336, 285, 417, 465, 357, 350, 349, 348, 347, 346, 340, 265, 353, 276, 283,
                        282, 295]]
    static let nose = [[168, 193, 245, 188, 174, 236, 198, 209, 49, 48, 64, 98, 97, 2, 326, 327, 294, 278, 279, 429,
                        420, 456, 399, 412, 465, 417]]
    static let mouth = [[0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267]]
    static let oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
                       148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
}

/// MediaPipe 표준 얼굴(468점)과 좌우 짝 번호.
public struct CanonicalFace: Decodable, Sendable {
    let vertices: [[Double]]
    public let mirror: [Int]

    public static let shared: CanonicalFace = {
        let url = Bundle.module.url(forResource: "canonical_face", withExtension: "json")!
        return try! JSONDecoder().decode(CanonicalFace.self, from: Data(contentsOf: url))
    }()

    var points: [Vec3] { vertices.map { Vec3($0[0], $0[1], $0[2]) } }
}

func mean(_ v: [Vec3]) -> Vec3 { v.reduce(.zero, +) / Double(max(v.count, 1)) }
func mean(_ v: [Double]) -> Double { v.reduce(0, +) / Double(max(v.count, 1)) }
func dot(_ a: Vec3, _ b: Vec3) -> Double { (a * b).sum() }
func norm(_ a: Vec3) -> Double { dot(a, a).squareRoot() }

/// 표본 표준편차 (ddof = 1)
func sampleSD(_ v: [Double]) -> Double {
    guard v.count > 1 else { return 0 }
    let m = mean(v)
    return (v.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(v.count - 1)).squareRoot()
}

/// src 를 dst 에 회전+이동(원하면 크기도)으로 맞춘 결과. 반사 없음. Horn 사원수 방법.
public func rigidAlign(_ src: [Vec3], to dst: [Vec3], scaling: Bool) -> [Vec3] {
    let ms = mean(src), md = mean(dst)
    var H = [[Double]](repeating: [0, 0, 0], count: 3)
    var srcNorm = 0.0
    for (p, q) in zip(src, dst) {
        let a = p - ms, b = q - md
        srcNorm += dot(a, a)
        for i in 0..<3 { for j in 0..<3 { H[i][j] += a[i] * b[j] } }
    }
    let N: [[Double]] = [
        [H[0][0] + H[1][1] + H[2][2], H[1][2] - H[2][1], H[2][0] - H[0][2], H[0][1] - H[1][0]],
        [H[1][2] - H[2][1], H[0][0] - H[1][1] - H[2][2], H[0][1] + H[1][0], H[2][0] + H[0][2]],
        [H[2][0] - H[0][2], H[0][1] + H[1][0], -H[0][0] + H[1][1] - H[2][2], H[1][2] + H[2][1]],
        [H[0][1] - H[1][0], H[2][0] + H[0][2], H[1][2] + H[2][1], -H[0][0] - H[1][1] + H[2][2]],
    ]
    let (value, q) = largestEigen(N)
    let (w, x, y, z) = (q[0], q[1], q[2], q[3])
    let r0 = Vec3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y))
    let r1 = Vec3(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x))
    let r2 = Vec3(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    // 최대 고윳값 = Σ dst·(R src) → 최소제곱 크기 = 최대 고윳값 / Σ|src|²
    let s = scaling && srcNorm > 0 ? value / srcNorm : 1
    return src.map { p in
        let a = p - ms
        return Vec3(dot(r0, a), dot(r1, a), dot(r2, a)) * s + md
    }
}

/// 대칭 4x4 행렬의 가장 큰 고윳값과 고유벡터 (Jacobi 회전).
func largestEigen(_ input: [[Double]]) -> (Double, [Double]) {
    let n = input.count
    var A = input
    var V = (0..<n).map { i in (0..<n).map { $0 == i ? 1.0 : 0.0 } }
    for _ in 0..<60 {
        var off = 0.0, scale = 0.0
        for i in 0..<n { for j in 0..<n { if i == j { scale += A[i][j] * A[i][j] } else { off += A[i][j] * A[i][j] } } }
        if off <= 1e-28 * max(scale, 1e-300) { break }
        for p in 0..<(n - 1) {
            for q in (p + 1)..<n where A[p][q] != 0 {
                let theta = (A[q][q] - A[p][p]) / (2 * A[p][q])
                let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                let c = 1 / (t * t + 1).squareRoot(), s = t * c
                for k in 0..<n {
                    let a = A[k][p], b = A[k][q]
                    A[k][p] = c * a - s * b; A[k][q] = s * a + c * b
                }
                for k in 0..<n {
                    let a = A[p][k], b = A[q][k]
                    A[p][k] = c * a - s * b; A[q][k] = s * a + c * b
                }
                for k in 0..<n {
                    let a = V[k][p], b = V[k][q]
                    V[k][p] = c * a - s * b; V[k][q] = s * a + c * b
                }
            }
        }
    }
    let best = (0..<n).max { A[$0][$0] < A[$1][$1] }!
    return (A[best][best], (0..<n).map { V[$0][best] })
}

/// 픽셀 좌표 랜드마크를 표준 얼굴 좌표계로 정렬 (자세·크기·위치 제거).
public func frontalize(_ landmarks: [Vec3]) -> [Vec3] {
    rigidAlign(landmarks.prefix(468).map { Vec3($0.x, -$0.y, -$0.z) }, to: CanonicalFace.shared.points, scaling: true)
}

/// y = a·x + b 최소제곱 직선.
func fitLine(_ x: [Double], _ y: [Double]) -> (a: Double, b: Double) {
    let mx = mean(x), my = mean(y)
    var sxy = 0.0, sxx = 0.0
    for (u, v) in zip(x, y) { sxy += (u - mx) * (v - my); sxx += (u - mx) * (u - mx) }
    let a = sxx > 0 ? sxy / sxx : 0
    return (a, my - a * mx)
}

/// 깊이 카메라로 잰 실제 얼굴 점(미터)의 좌우 차이. 대칭면을 따로 가정하지 않도록
/// 거울상을 원래 얼굴에 강체 정렬한 뒤 남는 차이를 본다. 판정에는 쓰지 않는 참고 값.
public struct DepthAsymmetry: Codable, Sendable, Equatable {
    /// 거울상과 원래 얼굴의 평균 거리 (mm)
    public var meanMM: Double
    /// 광대·턱선이 본인 왼쪽에서 더 튀어나온 정도 (mm, 음수면 오른쪽)
    public var cheekMM: Double
    public var jawMM: Double

    /// points: MediaPipe 번호 → 3D 점 (x 는 본인 왼쪽, y 위, z 앞쪽). 깊이가 없는 점은 nil.
    public init?(points: [Vec3?]) {
        let mirror = CanonicalFace.shared.mirror
        guard points.count >= 468 else { return nil }
        let idx = (0..<468).filter { points[$0] != nil && points[mirror[$0]] != nil }
        guard idx.count >= 200 else { return nil }
        let P = idx.map { points[$0]! }
        let reflected = idx.map { i -> Vec3 in let m = points[mirror[i]]!; return Vec3(-m.x, m.y, m.z) }
        let aligned = rigidAlign(reflected, to: P, scaling: false)
        let center = mean(P)
        var diff = [Int: Double](), total = 0.0
        for (k, i) in idx.enumerated() {
            let d = P[k] - aligned[k]
            total += norm(d)
            let out = P[k] - center
            diff[i] = dot(d, out / max(norm(out), 1e-9)) * 1000
        }
        func region(_ left: [Int]) -> Double? {
            let v = left.compactMap { diff[$0] }
            return v.isEmpty ? nil : mean(v)
        }
        guard let c = region(FaceIndex.cheek[1]), let j = region(FaceIndex.jaw[1]) else { return nil }
        meanMM = total / Double(idx.count) * 1000
        cheekMM = c
        jawMM = j
    }

    public init(meanMM: Double, cheekMM: Double, jawMM: Double) {
        self.meanMM = meanMM; self.cheekMM = cheekMM; self.jawMM = jawMM
    }

    public static func average(_ v: [DepthAsymmetry]) -> DepthAsymmetry? {
        guard !v.isEmpty else { return nil }
        return .init(meanMM: mean(v.map(\.meanMM)), cheekMM: mean(v.map(\.cheekMM)), jawMM: mean(v.map(\.jawMM)))
    }
}
