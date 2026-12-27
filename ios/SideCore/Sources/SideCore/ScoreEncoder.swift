import CoreML
import CoreVideo
import Foundation

/// Core ML 점수 인코더 (224x224 RGB → L2 정규화 임베딩 512).
public final class ScoreEncoder: @unchecked Sendable {
    private let model: MLModel

    public init(model: MLModel) { self.model = model }

    public func embed(_ crops: [RGBImage]) throws -> [[Float]] {
        let inputs = try crops.map {
            try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: Self.pixelBuffer($0))])
        }
        let out = try model.predictions(fromBatch: MLArrayBatchProvider(array: inputs))
        return try (0..<out.count).map { i in
            guard let a = out.features(at: i).featureValue(for: "embedding")?.multiArrayValue else {
                throw CocoaError(.coderValueNotFound)
            }
            return (0..<a.count).map { a[$0].floatValue }
        }
    }

    static func pixelBuffer(_ img: RGBImage) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, img.width, img.height, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &pb)
        guard let pb else { throw CocoaError(.coderInvalidValue) }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let row = CVPixelBufferGetBytesPerRow(pb)
        let dst = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
        for y in 0..<img.height {
            for x in 0..<img.width {
                let s = (y * img.width + x) * 3, d = y * row + x * 4
                dst[d] = img.pixels[s + 2]; dst[d + 1] = img.pixels[s + 1]; dst[d + 2] = img.pixels[s]; dst[d + 3] = 255
            }
        }
        return pb
    }
}
