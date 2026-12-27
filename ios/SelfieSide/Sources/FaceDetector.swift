import Foundation
import MediaPipeTasksVision
import SideCore

struct DetectedFace {
    var landmarks: [Vec3]  // 픽셀 좌표 (z 는 x 와 같은 단위)
    var pose: HeadPose
}

/// 연구와 같은 MediaPipe 얼굴 모델. 영상용과 사진(크롭)용을 따로 둔다.
final class FaceDetector {
    private let video: FaceLandmarker
    private let still: FaceLandmarker
    /// 사진용은 카메라 큐와 사진 보정에서 함께 쓴다
    private let stillLock = NSLock()

    init(modelPath: String) throws {
        func make(_ mode: VisionRunningMode) throws -> FaceLandmarker {
            try FaceLandmarker(options: FaceLandmarkerOptions(
                baseOptions: BaseOptions(modelAssetPath: modelPath), runningMode: mode,
                outputFacialTransformationMatrixes: true))
        }
        video = try make(.video)
        still = try make(.image)
    }

    func detect(frame: RGBImage, milliseconds: Int) throws -> DetectedFace? {
        convert(try video.detect(videoFrame: Self.image(frame), timestampInMilliseconds: milliseconds), frame)
    }

    func detect(photo: RGBImage) throws -> DetectedFace? {
        convert(try stillLock.withLock { try still.detect(image: Self.image(photo)) }, photo)
    }

    private static func image(_ img: RGBImage) throws -> MPImage {
        var rgba = [UInt8](repeating: 255, count: img.width * img.height * 4)
        for i in 0..<(img.width * img.height) {
            rgba[i * 4] = img.pixels[i * 3]
            rgba[i * 4 + 1] = img.pixels[i * 3 + 1]
            rgba[i * 4 + 2] = img.pixels[i * 3 + 2]
        }
        return try MPImage(rgbaData: rgba, width: img.width, height: img.height)
    }

    private func convert(_ r: FaceLandmarkerResult, _ img: RGBImage) -> DetectedFace? {
        guard let lms = r.faceLandmarks.first, let m = r.facialTransformationMatrixes.first else { return nil }
        let w = Double(img.width), h = Double(img.height)
        let R = (0..<3).map { i in (0..<3).map { Double(m.value(atRow: i, column: $0)) } }
        return DetectedFace(landmarks: lms.map { Vec3(Double($0.x) * w, Double($0.y) * h, Double($0.z) * w) },
                            pose: HeadPose(rotation: R))
    }
}
