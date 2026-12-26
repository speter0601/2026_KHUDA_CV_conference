import Foundation

/// 정렬 크롭, 반쪽 얼굴 합성, 좌우 차이 특징. 파이썬 crop.py · halfface.py 와 같은 계산.
public enum HalfFace {
    public static let cropSize = 224
    static let margin = 1.6

    /// 크롭 (x, y) → 원본 위치: 원본 = 중심 + 회전·확대(크롭 − 크롭 중심)
    private struct CropFrame {
        let center: Vec3, ca: Double, sa: Double
        let half = Double(cropSize) / 2

        func toSource(_ x: Double, _ y: Double) -> (Double, Double) {
            let dx = x - half, dy = y - half
            return (center.x + ca * dx - sa * dy, center.y + sa * dx + ca * dy)
        }

        func toCrop(_ p: Vec3) -> Vec3 {
            let k = ca * ca + sa * sa, dx = p.x - center.x, dy = p.y - center.y
            return Vec3((ca * dx + sa * dy) / k + half, (ca * dy - sa * dx) / k + half, p.z / k.squareRoot())
        }
    }

    /// 두 눈을 수평으로, 얼굴 높이의 1.6배 정사각형.
    private static func cropFrame(_ landmarks: [Vec3]) -> CropFrame {
        let pts = Array(landmarks.prefix(468))
        let re = mean(FaceIndex.rightEye.map { pts[$0] }), le = mean(FaceIndex.leftEye.map { pts[$0] })
        let angle = atan2(le.y - re.y, le.x - re.x)
        let c = mean(pts)
        let xs = pts.map(\.x), ys = pts.map(\.y)
        let faceH = (ys.max()! - ys.min()!) / max(cos(angle), 0.5)
        let side = max(faceH, xs.max()! - xs.min()!) * margin
        let size = Double(cropSize), inv = side / size
        return CropFrame(center: c, ca: cos(angle) * inv, sa: sin(angle) * inv)
    }

    public static func alignCrop(_ img: RGBImage, landmarks: [Vec3]) -> RGBImage {
        let f = cropFrame(landmarks)
        return img.remapped(width: cropSize, height: cropSize) { f.toSource(Double($0), Double($1)) }
    }

    /// 원본 랜드마크를 정렬 크롭 좌표로.
    public static func alignLandmarks(_ landmarks: [Vec3]) -> [Vec3] {
        let f = cropFrame(landmarks)
        return landmarks.map(f.toCrop)
    }

    static func midline(_ lm: [Vec3], height: Int) -> [Double] {
        let p = FaceIndex.midline.map { lm[$0] }
        let (a, b) = fitLine(p.map(\.y), p.map(\.x))
        return (0..<height).map { a * Double($0) + b }
    }

    /// (LL, RR) 본인 왼쪽/오른쪽 반쪽만으로 만든 대칭 얼굴. 본인 왼쪽 = 이미지 오른쪽.
    public static func composites(_ img: RGBImage, landmarks: [Vec3]) -> (ll: RGBImage, rr: RGBImage) {
        let mid = midline(landmarks, height: img.height)
        func make(_ keepRight: Bool) -> RGBImage {
            img.remapped(width: img.width, height: img.height) { x, y in
                let fx = Double(x)
                let keep = keepRight ? fx >= mid[y] : fx <= mid[y]
                return (keep ? fx : 2 * mid[y] - fx, Double(y))
            }
        }
        return (make(true), make(false))
    }

    static func hull(_ lm: [Vec3], _ polys: [[Int]], _ w: Int, _ h: Int, dilate: Bool) -> Mask {
        var m = Mask(width: w, height: h)
        for p in polys { m.fillHull(p.map { (Int(lm[$0].x), Int(lm[$0].y)) }) }
        return dilate ? m.morph(size: 3, grow: true) : m
    }

    static func ovalMask(_ lm: [Vec3], _ w: Int, _ h: Int) -> Mask {
        hull(lm, [FaceIndex.oval], w, h, dilate: false).symmetrized(midline: midline(lm, height: h))
    }

    /// 얼굴 윤곽 안, 눈·눈썹, 피부(눈·코·입 제외)
    static func regions(_ lm: [Vec3], _ w: Int, _ h: Int) -> (oval: Mask, eyes: Mask, skin: Mask) {
        let oval = ovalMask(lm, w, h), mid = midline(lm, height: h)
        func part(_ p: [[Int]]) -> Mask { hull(lm, p, w, h, dilate: true).symmetrized(midline: mid) }
        let eyes = part(FaceIndex.eyes).combine(oval) { $0 && $1 }
        let nose = part(FaceIndex.nose), mouth = part(FaceIndex.mouth)
        var skin = oval
        for i in skin.on.indices { skin.on[i] = oval.on[i] && !eyes.on[i] && !nose.on[i] && !mouth.on[i] }
        return (oval, eyes, skin)
    }

    /// 얼굴 윤곽 밖(머리카락·배경)을 회색으로.
    public static func maskOutsideFace(_ img: RGBImage, landmarks: [Vec3]) -> RGBImage {
        let oval = ovalMask(landmarks, img.width, img.height)
        var out = img
        for i in oval.on.indices where !oval.on[i] {
            out.pixels[i * 3] = 128; out.pixels[i * 3 + 1] = 128; out.pixels[i * 3 + 2] = 128
        }
        return out
    }

    /// 조명 좌우 지수: (본인 왼쪽 밝기 − 오른쪽 밝기) / 평균. + 면 왼쪽이 더 밝음.
    public static func lightIndex(_ img: RGBImage, landmarks: [Vec3]) -> Double {
        let mask = hull(landmarks, [Array(0..<468)], img.width, img.height, dilate: false)
        let gray = img.gray, mid = midline(landmarks, height: img.height)
        var l = (0.0, 0), r = (0.0, 0), all = (0.0, 0)
        for y in 0..<img.height {
            for x in 0..<img.width where mask.on[y * img.width + x] {
                let v = Double(gray[y * img.width + x])
                all.0 += v; all.1 += 1
                if Double(x) > mid[y] { l.0 += v; l.1 += 1 } else if Double(x) < mid[y] { r.0 += v; r.1 += 1 }
            }
        }
        guard l.1 > 0, r.1 > 0 else { return 0 }
        return (l.0 / Double(l.1) - r.0 / Double(r.1)) / max(all.0 / Double(all.1), 1)
    }

    /// 모양 차이 (본인 왼쪽 − 오른쪽, 눈 사이 거리 단위) + 반쪽 밝기.
    public static func sideFeatures(landmarks: [Vec3], crop: RGBImage) -> [String: Double] {
        let A = frontalize(landmarks)
        let x0 = mean(FaceIndex.midline.map { A[$0].x })
        let X = A.map { abs($0.x - x0) }
        let iod = norm(A[33] - A[263])
        let sgn: Double = A[263].x > x0 ? 1 : -1
        func eye(_ out: Int, _ inn: Int, _ top: Int, _ bot: Int) -> (w: Double, h: Double, y: Double) {
            (norm(A[out] - A[inn]), norm(A[top] - A[bot]), (A[out].y + A[inn].y) / 2)
        }
        let r = eye(33, 133, 159, 145), l = eye(263, 362, 386, 374)
        func my(_ i: [Int]) -> Double { mean(i.map { A[$0].y }) }
        func mx(_ i: [Int]) -> Double { mean(i.map { X[$0] }) }
        var f: [String: Double] = [
            "eye_open": l.h / l.w - r.h / r.w,
            "eye_width": (l.w - r.w) / iod,
            "eye_height_pos": (l.y - r.y) / iod,
            "brow_raise": ((my(FaceIndex.brow[1]) - l.y) - (my(FaceIndex.brow[0]) - r.y)) / iod,
            "mouth_corner": (A[291].y - A[61].y) / iod,
            "cheek_width": (mx(FaceIndex.cheek[1]) - mx(FaceIndex.cheek[0])) / iod,
            "jaw_width": (mx(FaceIndex.jaw[1]) - mx(FaceIndex.jaw[0])) / iod,
            "nose_wing": (X[327] - X[98]) / iod,
            "nose_tip_shift": sgn * (A[1].x - x0) / iod,
        ]
        let mirror = CanonicalFace.shared.mirror
        let left = (0..<468).filter { sgn * (A[$0].x - x0) > 0.02 * iod }
        f["half_width"] = mean(left.map { X[$0] - X[mirror[$0]] }) / iod
        f["brightness"] = lightIndex(crop, landmarks: landmarks)
        return f
    }

    /// 외형 차이 (피부 밝기·음영·색·질감·윤곽, 본인 왼쪽 − 오른쪽). 잴 수 없으면 NaN.
    public static func appearanceFeatures(_ img: RGBImage, landmarks lm: [Vec3]) -> [String: Double] {
        let w = img.width, h = img.height
        let (L, A, B) = img.lab
        let mid = midline(lm, height: h)
        let (oval, eyes, skin) = regions(lm, w, h)
        let blur = filter3(L, width: w, height: h, [1, 2, 1, 2, 4, 2, 1, 2, 1].map { $0 / 16 })
        let lap = filter3(blur, width: w, height: h, [0, 1, 0, 1, -4, 1, 0, 1, 0])
        let gx = filter3(L, width: w, height: h, [-1, 0, 1, -2, 0, 2, -1, 0, 1])
        let gy = filter3(L, width: w, height: h, [-1, -2, -1, 0, 0, 0, 1, 2, 1])
        let band = oval.morph(size: 7, grow: true).combine(oval.morph(size: 7, grow: false)) { $0 && !$1 }
        let skinL = skin.on.indices.filter { skin.on[$0] }.map { Double(L[$0]) }
        let Lm = skinL.isEmpty ? mean(L.map(Double.init)) : mean(skinL)

        func popSD(_ v: [Double]) -> Double {
            let m = mean(v)
            return mean(v.map { ($0 - m) * ($0 - m) }).squareRoot()
        }
        func side(_ left: Bool) -> [String: Double]? {
            var Ls = [Double](), dist = [Double](), a = 0.0, b = 0.0, tex = 0.0
            var edge = [Double](), eyeL = [Double]()
            for y in 0..<h {
                for x in 0..<w {
                    let d = Double(x) - mid[y]
                    guard left ? d > 0 : d < 0 else { continue }
                    let i = y * w + x
                    if skin.on[i] {
                        Ls.append(Double(L[i])); dist.append(abs(d))
                        a += Double(A[i]); b += Double(B[i]); tex += Double(abs(lap[i]))
                    }
                    if band.on[i] { edge.append(Double((gx[i] * gx[i] + gy[i] * gy[i]).squareRoot())) }
                    if eyes.on[i] { eyeL.append(Double(L[i])) }
                }
            }
            guard Ls.count >= 30 else { return nil }
            let n = Double(Ls.count)
            return ["L_mean": mean(Ls), "L_std": popSD(Ls), "shade_slope": -fitLine(dist, Ls).a,
                    "redness": a / n, "yellowness": b / n, "skin_texture": tex / n,
                    "shadow_frac": Double(Ls.filter { $0 < Lm - 15 }.count) / n,
                    "highlight_frac": Double(Ls.filter { $0 > Lm + 15 }.count) / n,
                    "contour_edge": edge.isEmpty ? .nan : mean(edge),
                    "eye_contrast": eyeL.count > 10 ? popSD(eyeL) : .nan]
        }
        guard let l = side(true), let r = side(false) else { return [:] }
        return l.merging(r) { $0 - $1 }
    }

    /// 정면 사진 한 장의 합성 6장: 중심선 0, −2, +2 px 마다 (LL, RR), 얼굴 밖은 회색.
    public static func frontComposites(_ crop: RGBImage, landmarks: [Vec3]) -> [RGBImage] {
        [0.0, -2, 2].flatMap { dx -> [RGBImage] in
            let lm = landmarks.map { Vec3($0.x + dx, $0.y, $0.z) }
            let (ll, rr) = composites(crop, landmarks: lm)
            return [maskOutsideFace(ll, landmarks: lm), maskOutsideFace(rr, landmarks: lm)]
        }
    }
}
