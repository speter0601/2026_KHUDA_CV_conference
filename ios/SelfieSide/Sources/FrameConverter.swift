import ARKit
import CoreImage
import SideCore

/// 카메라 프레임·사진을 "세로로 선, 거울 반전하지 않은" RGB 로 바꾼다.
/// 본인 왼쪽 뺨은 결과 이미지의 오른쪽에 온다 (연구 코드와 같은 규칙).
final class FrameConverter: @unchecked Sendable {
    private let context = CIContext(options: [.workingColorSpace: NSNull()])

    /// 세로로 들었을 때 가로로 누운 센서 영상을 세우는 회전. 반전은 하지 않는다.
    static let upright = CGImagePropertyOrientation.right

    func rgb(_ buffer: CVPixelBuffer, longSide: CGFloat = 960) -> RGBImage? {
        rgb(CIImage(cvPixelBuffer: buffer).oriented(Self.upright), longSide: longSide)
    }

    func rgb(_ image: CIImage, longSide: CGFloat) -> RGBImage? {
        let e = image.extent
        let s = min(longSide / max(e.width, e.height), 1)
        let scaled = image.transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY))
            .transformed(by: CGAffineTransform(scaleX: s, y: s))
        let w = Int(e.width * s), h = Int(e.height * s)
        guard w > 0, h > 0 else { return nil }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        rgba.withUnsafeMutableBytes {
            context.render(scaled, toBitmap: $0.baseAddress!, rowBytes: w * 4, bounds: CGRect(x: 0, y: 0, width: w, height: h),
                           format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        }
        var px = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) { px[i * 3] = rgba[i * 4]; px[i * 3 + 1] = rgba[i * 4 + 1]; px[i * 3 + 2] = rgba[i * 4 + 2] }
        return RGBImage(width: w, height: h, pixels: px)
    }

    func jpeg(_ buffer: CVPixelBuffer) -> Data? {
        context.jpegRepresentation(of: CIImage(cvPixelBuffer: buffer).oriented(Self.upright),
                                   colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                                   options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.95])
    }
}

/// 한 프레임에서 뽑아 둔 것. ARFrame 을 오래 붙잡으면 카메라가 멈추므로 바로 복사한다.
struct FrameData: @unchecked Sendable {
    var image: RGBImage
    var milliseconds: Int
    var depth: DepthSampler?
    var ar: ARReading?
}

/// ARKit 이 잰 값. 판정에는 쓰지 않고 화면·보고서에 함께 남겨 비교한다.
struct ARReading: Codable, Sendable {
    var yaw: Double  // + 왼얼 (MediaPipe 와 부호를 맞춤)
    var distanceCM: Double
    /// ARKit 이 추정한 가장 강한 빛의 방향 벡터를 얼굴 기준으로 본 값 (x 는 본인 왼쪽). 부호 뜻은 실측으로 확인해야 함.
    var light: [Double]?
    var lightIntensity: Double?
}

/// 앞면 깊이 지도에서 랜드마크 위치의 3D 점을 얼굴 좌표계(x 본인 왼쪽, y 위, z 앞)로 읽는다.
struct DepthSampler {
    private let depth: [Float], width: Int, height: Int
    private let intrinsics: simd_float3x3, imageSize: CGSize
    private let cameraToFace: simd_float4x4

    init?(frame: ARFrame, face: ARFaceAnchor) {
        guard let data = frame.capturedDepthData?.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32) else { return nil }
        let map = data.depthDataMap
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return nil }
        width = CVPixelBufferGetWidth(map)
        height = CVPixelBufferGetHeight(map)
        let row = CVPixelBufferGetBytesPerRow(map)
        var v = [Float](repeating: .nan, count: width * height)
        for y in 0..<height {
            let p = base.advanced(by: y * row).assumingMemoryBound(to: Float.self)
            for x in 0..<width { v[y * width + x] = p[x] }
        }
        depth = v
        intrinsics = frame.camera.intrinsics
        imageSize = frame.camera.imageResolution
        cameraToFace = face.transform.inverse * frame.camera.transform
    }

    /// landmarks: 세로로 세운 이미지(크기 size)의 픽셀 좌표
    func points(_ landmarks: [Vec3], imageWidth: Int, imageHeight: Int) -> [Vec3?] {
        landmarks.map { p in
            // 세운 이미지 (u, v) → 센서 이미지: x = v, y = 1 − u  (.right 회전의 역)
            let sx = p.y / Double(imageHeight), sy = 1 - p.x / Double(imageWidth)
            let dx = Int(sx * Double(width)), dy = Int(sy * Double(height))
            guard dx >= 0, dy >= 0, dx < width, dy < height else { return nil }
            let z = depth[dy * width + dx]
            guard z.isFinite, z > 0.1, z < 1.5 else { return nil }
            let px = Float(sx * imageSize.width), py = Float(sy * imageSize.height)
            // ARKit 카메라 좌표: x 오른쪽, y 위, z 뒤쪽
            let cam = simd_float4((px - intrinsics[2][0]) / intrinsics[0][0] * z,
                                  -(py - intrinsics[2][1]) / intrinsics[1][1] * z, -z, 1)
            let f = cameraToFace * cam
            return Vec3(Double(f.x), Double(f.y), Double(f.z))
        }
    }
}

extension ARReading {
    init(frame: ARFrame, face: ARFaceAnchor) {
        let camInFace = face.transform.inverse * frame.camera.transform.columns.3
        // 카메라가 본인 왼쪽(+x)에서 보이면 왼뺨이 더 보이는 것 → yaw +
        yaw = Double(atan2(camInFace.x, camInFace.z)) * 180 / .pi
        distanceCM = Double(simd_length(simd_float3(camInFace.x, camInFace.y, camInFace.z))) * 100
        if let l = frame.lightEstimate as? ARDirectionalLightEstimate {
            let d = face.transform.inverse * simd_float4(l.primaryLightDirection, 0)
            light = [Double(d.x), Double(d.y), Double(d.z)]
            lightIntensity = Double(l.primaryLightIntensity)
        }
    }
}
