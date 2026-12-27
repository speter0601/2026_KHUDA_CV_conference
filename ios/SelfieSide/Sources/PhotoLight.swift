import CoreImage
import SideCore
import UIKit

/// 찍은 사진 한 장과 조명 진단. 보정은 원본을 바꾸지 않고 필요할 때 새로 만든다.
struct PhotoLight: Sendable {
    let original: Data
    let preview: RGBImage
    let report: LightReport?

    static func load(_ data: Data, analyzer: Analyzer, converter: FrameConverter) throws -> PhotoLight? {
        guard let ci = CIImage(data: data, options: [.applyOrientationProperty: true]),
              let small = converter.rgb(ci, longSide: 1280) else { return nil }
        return PhotoLight(original: data, preview: small, report: try analyzer.light(photo: small))
    }

    func previewImage(strength: Double) -> UIImage? {
        guard let report, strength > 0 else { return Self.image(preview) }
        return Self.image(report.scaled(strength).corrected(preview))
    }

    /// 원본 해상도로 보정한 JPEG. 세기가 0 이면 찍은 그대로.
    func jpeg(strength: Double, converter: FrameConverter) -> Data? {
        guard let report, report.needsCorrection, strength > 0 else { return original }
        guard let ci = CIImage(data: original, options: [.applyOrientationProperty: true]),
              let full = converter.rgb(ci, longSide: .greatestFiniteMagnitude) else { return nil }
        return Self.image(report.scaled(strength).corrected(full))?.jpegData(compressionQuality: 0.95)
    }

    /// 라이트룸으로 보낼 파일: 회전 정보가 없는 원본 사진과 이 사진 전용 프리셋
    func lightroomFiles(strength: Double, converter: FrameConverter) throws -> [URL] {
        guard let report, let ci = CIImage(data: original, options: [.applyOrientationProperty: true]),
              let full = converter.rgb(ci, longSide: .greatestFiniteMagnitude),
              let jpeg = Self.image(full)?.jpegData(compressionQuality: 0.95) else { throw CocoaError(.fileWriteUnknown) }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lightroom", isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let photo = dir.appendingPathComponent("selfie.jpg"), preset = dir.appendingPathComponent("selfie_light.xmp")
        try jpeg.write(to: photo)
        try Data(report.scaled(strength).lightroomPreset(name: "셀카 조명 보정").utf8).write(to: preset)
        return [photo, preset]
    }

    private static func image(_ img: RGBImage) -> UIImage? {
        guard let p = CGDataProvider(data: Data(img.pixels) as CFData),
              let cg = CGImage(width: img.width, height: img.height, bitsPerComponent: 8, bitsPerPixel: 24,
                               bytesPerRow: img.width * 3, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: p, decode: nil,
                               shouldInterpolate: true, intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: cg)
    }
}
