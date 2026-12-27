import CoreImage
import CoreML
import SideCore
import UIKit

struct LiveReading: Sendable {
    var pose: HeadPose?
    var used = false
    /// 고개 각도의 음영을 뺀 좌우 밝기 차 (EV, + 면 본인 왼쪽이 밝음)
    var light: Double?
    var ar: ARReading?
}

/// 프레임 → 각도·점수 → 판정. process 는 한 큐에서 차례로 불린다.
final class Analyzer: @unchecked Sendable {
    private let lock = NSLock()
    private var _coach: SideCoach
    private let params: CoachParams
    private let faces: FaceDetector
    private let encoder: ScoreEncoder
    private var lastFront = 0, lastTurn = 0
    private var _depth = [DepthAsymmetry]()
    private var generation = 0
    private var sideConflicts = 0

    var coach: SideCoach { lock.withLock { _coach } }
    var depth: DepthAsymmetry? { lock.withLock { DepthAsymmetry.average(_depth) } }

    static func missing(_ name: String) -> NSError {
        NSError(domain: "SelfieSide", code: 1, userInfo: [NSLocalizedDescriptionKey:
            "앱에 \(name) 파일이 없어요. scripts/export_ios.py 를 실행한 뒤 다시 빌드해 주세요."])
    }

    init() throws {
        let b = Bundle.main
        guard let p = b.url(forResource: "coach_params", withExtension: "json") else { throw Self.missing("coach_params.json") }
        guard let m = b.url(forResource: "ScorerEncoder", withExtension: "mlmodelc") else { throw Self.missing("ScorerEncoder.mlpackage") }
        guard let t = b.path(forResource: "face_landmarker", ofType: "task") else { throw Self.missing("face_landmarker.task") }
        params = try CoachParams.load(p)
        encoder = ScoreEncoder(model: try MLModel(contentsOf: m))
        faces = try FaceDetector(modelPath: t)
        _coach = SideCoach(params: params)
    }

    func reset(keepSessions: Bool) {
        lock.withLock {
            _coach.reset(keepSessions: keepSessions)
            generation += 1
            if !keepSessions { _depth = [] }
        }
    }

    func process(_ frame: FrameData, measuring: Bool) throws -> LiveReading {
        guard let face = try faces.detect(frame: frame.image, milliseconds: frame.milliseconds) else { return LiveReading() }
        var out = LiveReading(pose: face.pose, ar: frame.ar)
        out.light = LightReport.sideExcess(HalfFace.alignCrop(frame.image, landmarks: face.landmarks),
                                           landmarks: HalfFace.alignLandmarks(face.landmarks), yaw: face.pose.yaw)
        try checkSide(face.pose.yaw, frame.ar?.yaw)
        let (now, gen) = lock.withLock { (_coach, generation) }
        guard measuring, now.wants(face.pose) else { return out }
        if now.phase == .front {
            guard frame.milliseconds - lastFront >= 250, let s = try frontSample(frame.image, face) else { return out }
            lastFront = frame.milliseconds
            let d = frame.depth.flatMap {
                DepthAsymmetry(points: $0.points(face.landmarks, imageWidth: frame.image.width, imageHeight: frame.image.height))
            }
            lock.withLock {
                guard gen == generation else { return }
                _coach.add(front: s)
                if let d { _depth.append(d) }
            }
        } else {
            // 웹과 같은 간격. 너무 촘촘하면 거의 같은 사진만 모여 흔들림을 작게 본다
            guard frame.milliseconds - lastTurn >= 120 else { return out }
            lastTurn = frame.milliseconds
            let s = try score(frame.image, face)
            lock.withLock { if gen == generation { _coach.add(turn: face.pose, score: s) } }
        }
        out.used = true
        return out
    }

    /// 좌우가 뒤집히면 왼얼사와 오얼사가 바뀌므로, ARKit 이 따로 잰 방향과 계속 비교한다.
    private func checkSide(_ yaw: Double, _ arYaw: Double?) throws {
        guard let arYaw, abs(yaw) > 12, abs(arYaw) > 12 else { return }
        sideConflicts = yaw * arYaw < 0 ? sideConflicts + 1 : 0
        if sideConflicts >= 10 {
            throw NSError(domain: "SelfieSide", code: 2, userInfo: [NSLocalizedDescriptionKey:
                "카메라 영상의 좌우가 얼굴 추적과 반대예요. 결과를 믿지 말고 개발자에게 알려 주세요."])
        }
    }

    /// 원본과 좌우 반전 점수의 평균 (모델 자체의 좌우 편향 제거)
    private func score(_ img: RGBImage, _ face: DetectedFace) throws -> Double {
        let crop = HalfFace.alignCrop(img, landmarks: face.landmarks)
        let e = try encoder.embed([crop, crop.flipped()])
        return (params.score(e[0]) + params.score(e[1])) / 2
    }

    private func frontSample(_ img: RGBImage, _ face: DetectedFace) throws -> FrontSample? {
        let crop = HalfFace.alignCrop(img, landmarks: face.landmarks)
        guard let c = try faces.detect(photo: crop) else { return nil }
        let e = try encoder.embed(HalfFace.frontComposites(crop, landmarks: c.landmarks))
        let f = HalfFace.sideFeatures(landmarks: c.landmarks, crop: crop)
            .merging(HalfFace.appearanceFeatures(crop, landmarks: c.landmarks)) { a, _ in a }
        return FrontSample(embeddings: e, light: HalfFace.lightIndex(crop, landmarks: c.landmarks), features: f)
    }

    /// 찍은 사진의 조명 진단. 얼굴을 못 찾으면 nil
    func light(photo: RGBImage) throws -> LightReport? {
        guard let f = try faces.detect(photo: photo) else { return nil }
        return LightReport(photo, landmarks: f.landmarks, yaw: f.pose.yaw)
    }

    /// 고른 셀카들. mirrored: 거울 모드로 저장된 사진이면 되돌려서 분석
    func analyze(selfies: [Data], mirrored: Bool, converter: FrameConverter) throws -> SelfieSummary {
        var rows = [(yaw: Double, score: Double)]()
        for d in selfies {
            guard let ci = CIImage(data: d, options: [.applyOrientationProperty: true]),
                  let rgb = converter.rgb(ci, longSide: 1280) else { continue }
            let img = mirrored ? rgb.flipped() : rgb
            guard let f = try faces.detect(photo: img) else { continue }
            rows.append((f.pose.yaw, try score(img, f)))
        }
        let s = SelfieSummary(photos: rows)
        lock.withLock { _coach.set(selfies: s) }
        return s
    }
}
