import Foundation

/// 셀카 조명 진단과 보정. 파이썬 khuda_cv/lighting.py 와 같은 계산 (근거: docs/lighting.md).
/// 사용자 사진을 보기 좋게 하는 용도이고, 왼얼/오얼 판정에는 쓰지 않는다.
/// 어느 쪽 빛이 유리한지는 아직 모른다(한 사람 예비 결과뿐, docs/lighting.md). 그래서 안내는 늘 "빛을 정면에서"로 한다.
public struct LightReport: Sendable, Equatable {
    /// 이하면 고른 빛 / 이상이면 보정보다 다시 찍기 (EV, 2배 = 1EV)
    public static let sideOK = 0.5, sideReshoot = 2.0
    static let maxLocal = 2.0, maxGlobal = 1.0, yawEV = 0.06, highlightTarget = 0.60

    public var sideEV: Double  // 본인 왼쪽 − 오른쪽
    public var excessEV: Double  // 고개 각도 때문에 생기는 음영을 뺀 조명 몫
    public var zero: SIMD2<Double>, full: SIMD2<Double>  // 그라디언트 시작(효과 0)과 끝 (0~1 좌표)
    public var backlightEV: Double
    public var clipped: Double
    public var exposure: Double
    public var localExposure: Double

    public var isUneven: Bool { abs(excessEV) > Self.sideOK }
    public var isBacklit: Bool { backlightEV > 1.5 }
    public var shouldReshoot: Bool { abs(excessEV) > Self.sideReshoot || clipped > 0.05 }
    public var needsCorrection: Bool { exposure != 0 || localExposure != 0 }

    /// 보정 세기를 0~1 로 줄인 값 (0 이면 원본 그대로)
    public func scaled(_ s: Double) -> LightReport {
        var r = self
        r.exposure *= s
        r.localExposure *= s
        return r
    }

    /// 고개 각도의 음영을 뺀 좌우 밝기 차 (EV, + 면 본인 왼쪽이 밝음). 촬영 중 안내용.
    public static func sideExcess(_ img: RGBImage, landmarks: [Vec3], yaw: Double) -> Double {
        let skin = HalfFace.regions(landmarks, img.width, img.height).skin
        return sideEV(luminance(img), skin, HalfFace.midline(landmarks, height: img.height)) - yawEV * yaw
    }

    /// strength: 좌우 차이를 얼마나 메울지 (0~1). 얼굴이 너무 작으면 nil.
    public init?(_ img: RGBImage, landmarks: [Vec3], yaw: Double, strength: Double = 1) {
        let w = img.width, h = img.height
        let (oval, _, skin) = HalfFace.regions(landmarks, w, h)
        let idx = skin.on.indices.filter { skin.on[$0] }
        guard idx.count >= 100 else { return nil }
        let Y = luminance(img), mid = HalfFace.midline(landmarks, height: h)
        sideEV = Self.sideEV(Y, skin, mid)
        let excess = sideEV - Self.yawEV * yaw
        excessEV = excess

        // 얼굴 가로축을 따라 밝은 쪽 끝 → 어두운 쪽 끝
        let y0 = idx.first! / w, y1 = idx.last! / w
        var u = SIMD2(Double(y1 - y0), mid[y0] - mid[y1])
        u /= (u * u).sum().squareRoot()
        if excess < 0 { u = -u }
        let pts = idx.map { SIMD2(Double($0 % w), Double($0 / w)) }
        let center = pts.reduce(.zero, +) / Double(pts.count)
        let t = pts.map { (($0 - center) * u).sum() }.sorted()
        let size = SIMD2(Double(w), Double(h))
        zero = (center + u * quantile(sorted: t, 0.95)) / size
        full = (center + u * quantile(sorted: t, 0.05)) / size

        let skinY = idx.map { Double(Y[$0]) }.sorted()
        let faceIdx = oval.on.indices.filter { oval.on[$0] }
        clipped = Double(faceIdx.filter { i in (0..<3).allSatisfy { img.pixels[i * 3 + $0] >= 250 } }.count) / Double(faceIdx.count)
        let near = oval.morph(size: 9, grow: true)
        let bg = near.on.indices.filter { !near.on[$0] }.map { ev(Y[$0]) }
        backlightEV = bg.count > 100 ? median(bg) - median(idx.map { ev(Y[$0]) }) : 0

        localExposure = abs(excess) > Self.sideOK ? min(abs(excess) * strength, Self.maxLocal) : 0
        let e = log2(Self.highlightTarget / max(quantile(sorted: skinY, 0.95), 1e-3))
        let limited = min(max(e, -Self.maxGlobal), Self.maxGlobal)
        exposure = abs(limited) < 0.2 ? 0 : limited
    }

    private static func sideEV(_ Y: [Float], _ skin: Mask, _ mid: [Double]) -> Double {
        var l = [Double](), r = [Double]()
        for i in skin.on.indices where skin.on[i] {
            if Double(i % skin.width) > mid[i / skin.width] { l.append(ev(Y[i])) } else { r.append(ev(Y[i])) }
        }
        return l.count > 30 && r.count > 30 ? median(l) - median(r) : 0
    }

    /// 어두운 쪽을 밝히고 전체 노출을 맞춘 사진. 원본 해상도 그대로.
    public func corrected(_ img: RGBImage) -> RGBImage {
        let w = img.width, h = img.height, row = w * 3
        let z = zero * SIMD2(Double(w), Double(h)), d = full * SIMD2(Double(w), Double(h)) - z
        let L2 = (d * d).sum()
        let local = L2 > 1 ? localExposure : 0
        // 그라디언트 위치 0~1 을 1024 단계로 나눈 밝기 배수
        let steps = 1024
        let gain = (0...steps).map { Float(pow(2, exposure + local * Double($0) / Double(steps))) }
        var out = img.pixels
        out.withUnsafeMutableBufferPointer { buf in
            let px = SendablePointer(buf.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: h) { y in
                let p = px.pointer + y * row
                for x in 0..<w {
                    let m = L2 > 1 ? ((Double(x) - z.x) * d.x + (Double(y) - z.y) * d.y) / L2 : 0
                    let g = gain[Int(min(max(m, 0), 1) * Double(steps) + 0.5)]
                    for c in 0..<3 {
                        let v = min(toLinear[Int(p[x * 3 + c])] * g, 1)
                        p[x * 3 + c] = toSRGB[Int(v * 65535 + 0.5)]
                    }
                }
            }
        }
        return RGBImage(width: w, height: h, pixels: out)
    }

    /// 이 사진 전용 라이트룸 프리셋(.xmp). 어두운 쪽만 밝히는 마스크는 모바일 라이트룸에서 유료 기능.
    public func lightroomPreset(name: String) -> String {
        func uid() -> String { UUID().uuidString.replacingOccurrences(of: "-", with: "") }
        func f6(_ v: Double) -> String { String(format: "%.6f", v) }
        let safe = name.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
        let attributes = [
            ("PresetType", "Normal"), ("UUID", uid()), ("SupportsAmount", "True"), ("SupportsColor", "True"),
            ("SupportsMonochrome", "True"), ("SupportsHighDynamicRange", "True"), ("SupportsNormalDynamicRange", "True"),
            ("SupportsSceneReferred", "True"), ("SupportsOutputReferred", "True"), ("Version", "15.0"),
            ("ProcessVersion", "11.0"), ("Exposure2012", String(format: "%+.2f", exposure)), ("HasSettings", "True"),
        ].map { "crs:\($0.0)=\"\($0.1)\"" }.joined(separator: "\n   ")
        let mask = localExposure == 0 ? "" : """

               <crs:MaskGroupBasedCorrections>
                <rdf:Seq>
                 <rdf:li>
                  <rdf:Description crs:What="Correction" crs:CorrectionAmount="1" crs:CorrectionActive="true"
                   crs:CorrectionName="어두운 쪽 밝히기" crs:CorrectionSyncID="\(uid())"
                   crs:LocalExposure2012="\(f6(localExposure / 4))">
                   <crs:CorrectionMasks>
                    <rdf:Seq>
                     <rdf:li crs:What="Mask/Gradient" crs:MaskActive="true" crs:MaskName="Linear Gradient 1"
                      crs:MaskBlendMode="0" crs:MaskInverted="false" crs:MaskSyncID="\(uid())" crs:MaskValue="1"
                      crs:ZeroX="\(f6(zero.x))" crs:ZeroY="\(f6(zero.y))" crs:FullX="\(f6(full.x))" crs:FullY="\(f6(full.y))"/>
                    </rdf:Seq>
                   </crs:CorrectionMasks>
                  </rdf:Description>
                 </rdf:li>
                </rdf:Seq>
               </crs:MaskGroupBasedCorrections>
            """
        return """
            <x:xmpmeta xmlns:x="adobe:ns:meta/">
             <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
              <rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
               \(attributes)>
               <crs:Name>
                <rdf:Alt>
                 <rdf:li xml:lang="x-default">\(safe)</rdf:li>
                </rdf:Alt>
               </crs:Name>\(mask)
              </rdf:Description>
             </rdf:RDF>
            </x:xmpmeta>

            """
    }
}

private struct SendablePointer: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<UInt8>
    init(_ p: UnsafeMutablePointer<UInt8>) { pointer = p }
}

private let toLinear: [Float] = (0..<256).map { i in
    let v = Double(i) / 255
    return Float(v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4))
}

private let toSRGB: [UInt8] = (0...65535).map { i in
    let v = Double(i) / 65535
    let y = v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1 / 2.4) - 0.055
    return UInt8(min(max(y, 0), 1) * 255 + 0.5)
}

private func luminance(_ img: RGBImage) -> [Float] {
    (0..<(img.width * img.height)).map { (i: Int) -> Float in
        let r = toLinear[Int(img.pixels[i * 3])], g = toLinear[Int(img.pixels[i * 3 + 1])]
        let b = toLinear[Int(img.pixels[i * 3 + 2])]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }
}

private func ev(_ y: Float) -> Double { log2(max(Double(y), 1e-3)) }

private func quantile(sorted v: [Double], _ q: Double) -> Double {
    let p = q * Double(v.count - 1), i = Int(p)
    return i + 1 < v.count ? v[i] + (v[i + 1] - v[i]) * (p - Double(i)) : v[i]
}

private func median(_ v: [Double]) -> Double { quantile(sorted: v.sorted(), 0.5) }
