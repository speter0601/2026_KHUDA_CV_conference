import CoreGraphics
import CoreML
import XCTest
@testable import SideCore

/// 파이썬(scripts/export_ios.py --fixtures)이 계산한 정답과 비교.
final class SideCoreTests: XCTestCase {
    struct ImageFixture: Decodable {
        let width, height: Int
        let rgb, crop, LL, RR, maskedLL: Data
        let landmarks, cropLandmarks: [[Double]]
        let light: Double
        let features: [String: Double]
        let embedding: [Double]
    }
    struct CoachFixture: Decodable {
        struct Front: Decodable { let light: Double; let dE: [Double]; let feats: [String: Double] }
        struct Session: Decodable { let front: [Front]; let turn: [[Double]] }
        struct Expected: Decodable {
            let score, z, light: Double
            let verdict: String
            let reasons: [String]
            let bestAngle, habit: String?
            let habitAgree: Bool?
            let warning: Bool
            let evidence: [String: [Double]]
        }
        struct Case: Decodable { let sessions: [Session]; let selfies: [[Double]]; let expected: Expected }
        let params: CoachParams
        let cases: [Case]
    }
    struct Euler: Decodable { let R: [[Double]]; let ypr: [Double] }

    func load<T: Decodable>(_ name: String, _ type: T.Type) throws -> T {
        let url = try XCTUnwrap(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures"))
        return try JSONDecoder().decode(T.self, from: Data(contentsOf: url))
    }

    func vec(_ v: [[Double]]) -> [Vec3] { v.map { Vec3($0[0], $0[1], $0[2]) } }

    func assertClose(_ a: RGBImage, _ b: Data, mean limit: Double, _ name: String, line: UInt = #line) {
        let e = [UInt8](b)
        XCTAssertEqual(a.pixels.count, e.count, line: line)
        let d = zip(a.pixels, e).reduce(0.0) { $0 + abs(Double($1.0) - Double($1.1)) } / Double(e.count)
        print("[\(name)] 픽셀 평균 차이 \(d)")
        XCTAssertLessThan(d, limit, name, line: line)
    }

    func testEuler() throws {
        for e in try load("euler", [Euler].self) {
            let p = HeadPose(rotation: e.R)
            for (a, b) in zip([p.yaw, p.pitch, p.roll], e.ypr) { XCTAssertEqual(a, b, accuracy: 1e-9) }
        }
    }

    func testImagePipeline() throws {
        let f = try load("image", ImageFixture.self)
        let img = RGBImage(width: f.width, height: f.height, pixels: [UInt8](f.rgb))
        assertClose(HalfFace.alignCrop(img, landmarks: vec(f.landmarks)), f.crop, mean: 0.6, "정렬 크롭")
        let crop = RGBImage(width: 224, height: 224, pixels: [UInt8](f.crop)), lm = vec(f.cropLandmarks)
        let (ll, rr) = HalfFace.composites(crop, landmarks: lm)
        assertClose(ll, f.LL, mean: 0.6, "왼쪽 합성")
        assertClose(rr, f.RR, mean: 0.6, "오른쪽 합성")
        assertClose(HalfFace.maskOutsideFace(ll, landmarks: lm), f.maskedLL, mean: 0.8, "얼굴 밖 가림")
        XCTAssertEqual(HalfFace.lightIndex(crop, landmarks: lm), f.light, accuracy: 0.004)
        XCTAssertEqual(HalfFace.frontComposites(crop, landmarks: lm).count, 2)

        let got = HalfFace.sideFeatures(landmarks: lm, crop: crop)
            .merging(HalfFace.appearanceFeatures(crop, landmarks: lm)) { a, _ in a }
        XCTAssertEqual(got.count, f.features.count)
        // 허용 오차는 특징별 사람 간 퍼짐보다 훨씬 작게
        let loose: [String: Double] = ["L_mean": 0.5, "L_std": 0.4, "redness": 0.3, "yellowness": 0.3, "skin_texture": 0.1,
                                       "shadow_frac": 0.02, "highlight_frac": 0.02, "contour_edge": 3, "eye_contrast": 0.6,
                                       "shade_slope": 0.02, "brightness": 0.004]
        for (k, v) in f.features.sorted(by: { $0.key < $1.key }) {
            let g = try XCTUnwrap(got[k], k)
            print("[\(k)] 파이썬 \(v) 스위프트 \(g)")
            XCTAssertEqual(g, v, accuracy: loose[k] ?? 1e-5, k)
        }
    }

    struct LightFixture: Decodable {
        struct Case: Decodable {
            let rgb, corrected: Data
            let yaw, strength, sideEV, excessEV, backlightEV, clipped, exposure, localExposure: Double
            let zero, full: [Double]
            let reshoot: Bool
            let preset: String
        }
        let landmarks: [[Double]]
        let cases: [Case]
    }

    func testLightingMatchesPython() throws {
        let f = try load("light", LightFixture.self), lm = vec(f.landmarks)
        XCTAssertTrue(f.cases.contains { $0.reshoot })
        for (n, c) in f.cases.enumerated() {
            let img = RGBImage(width: 224, height: 224, pixels: [UInt8](c.rgb))
            let r = try XCTUnwrap(LightReport(img, landmarks: lm, yaw: c.yaw, strength: c.strength))
            print("[조명 \(n)] 파이썬 \(c.excessEV) \(c.exposure) \(c.localExposure) 스위프트 \(r.excessEV) \(r.exposure) \(r.localExposure)")
            for (a, b) in [(r.sideEV, c.sideEV), (r.excessEV, c.excessEV), (r.backlightEV, c.backlightEV),
                           (r.exposure, c.exposure), (r.localExposure, c.localExposure)] {
                XCTAssertEqual(a, b, accuracy: 0.03)
            }
            for (a, b) in [(r.zero.x, c.zero[0]), (r.zero.y, c.zero[1]), (r.full.x, c.full[0]), (r.full.y, c.full[1])] {
                XCTAssertEqual(a, b, accuracy: 0.01)
            }
            XCTAssertEqual(r.clipped, c.clipped, accuracy: 0.01)
            XCTAssertEqual(r.shouldReshoot, c.reshoot)
            XCTAssertEqual(LightReport.sideExcess(img, landmarks: lm, yaw: c.yaw), r.excessEV, accuracy: 1e-9)
            assertClose(r.corrected(img), c.corrected, mean: 1.5, "조명 보정 \(n)")
            // 프리셋: 매번 바뀌는 ID 와 숫자를 빼면 글자까지 같아야 함
            func shape(_ s: String) -> String {
                s.replacingOccurrences(of: "\"[0-9A-F]{32}\"", with: "ID", options: .regularExpression)
                    .replacingOccurrences(of: "[+-]?[0-9]+\\.[0-9]+", with: "N", options: .regularExpression)
            }
            XCTAssertEqual(shape(r.lightroomPreset(name: "시험 & 프리셋")), shape(c.preset))
        }
    }

    func testAlignedLandmarks() throws {
        let f = try load("image", ImageFixture.self)
        // 크롭에서 다시 찾은 랜드마크와 몇 픽셀 안에서 맞아야 함
        let moved = HalfFace.alignLandmarks(vec(f.landmarks)), found = vec(f.cropLandmarks)
        let d = zip(moved, found).map { hypot($0.x - $1.x, $0.y - $1.y) }
        XCTAssertLessThan(d.reduce(0, +) / Double(d.count), 3)
    }

    func testCoachMatchesPython() throws {
        let f = try load("coach", CoachFixture.self)
        for c in f.cases {
            var coach = SideCoach(params: f.params)
            if !c.selfies.isEmpty { coach.set(selfies: SelfieSummary(photos: c.selfies.map { ($0[0], $0[1]) })) }
            for (i, s) in c.sessions.enumerated() {
                if i > 0 { coach.reset(keepSessions: true) }
                coach.load(front: s.front.map {
                    FrontSample(light: $0.light, dE: $0.dE, features: $0.feats)
                }, turn: s.turn.map { (HeadPose(yaw: $0[0], pitch: $0[1], roll: 0), $0[2]) })
                coach.finishSession()
            }
            let v = try XCTUnwrap(coach.verdict), e = c.expected
            print("[판정] 파이썬 \(e.verdict) \(e.score) 스위프트 \(v.label) \(v.score)")
            XCTAssertEqual(v.score, e.score, accuracy: 1e-6)
            XCTAssertEqual(v.z, e.z, accuracy: 1e-8)
            XCTAssertEqual(v.label, e.verdict)
            XCTAssertEqual(v.light, e.light, accuracy: 1e-9)
            XCTAssertEqual(v.reasons, e.reasons)
            XCTAssertEqual(v.target?.text, e.bestAngle)
            XCTAssertEqual(v.habit, e.habit)
            XCTAssertEqual(v.habitAgrees, e.habitAgree)
            XCTAssertEqual(v.warning != nil, e.warning)
            XCTAssertEqual(v.evidence.count, e.evidence.count)
            for x in v.evidence {
                let want = try XCTUnwrap(e.evidence[x.kind.rawValue])
                XCTAssertEqual(x.value, want[0], accuracy: 1e-9)
                XCTAssertEqual(x.se, want[1], accuracy: 1e-9)
                XCTAssertEqual(x.z, want[2], accuracy: 1e-8)
            }
        }
    }

    func testPhasesAdvance() throws {
        let f = try load("coach", CoachFixture.self)
        var coach = SideCoach(params: f.params)
        let s = f.cases[0].sessions[0]
        XCTAssertFalse(coach.wants(HeadPose(yaw: 15, pitch: 0, roll: 0)))
        for x in s.front {
            coach.add(front: FrontSample(light: x.light, dE: x.dE, features: x.feats))
        }
        XCTAssertEqual(coach.phase, .left)
        XCTAssertNil(coach.verdict)
        for i in 0..<24 { coach.add(turn: HeadPose(yaw: 8 + Double(i % 20), pitch: 0, roll: 0), score: 3.2) }
        XCTAssertEqual(coach.phase, .right)
        for i in 0..<24 { coach.add(turn: HeadPose(yaw: -8 - Double(i % 20), pitch: 0, roll: 0), score: 3) }
        XCTAssertEqual(coach.phase, .done)
        XCTAssertNotNil(coach.verdict)
    }

    /// 파이썬 `python -m khuda_cv.coach` 의 점검과 같은 상황
    func testNeedsSameAngles() throws {
        var coach = SideCoach(params: try load("coach", CoachFixture.self).params)
        coach.set(selfies: SelfieSummary(photos: [(10, 3.7), (10, 3.7), (-10, 3), (-10, 3)]))
        for _ in 0..<8 { coach.add(front: FrontSample(light: 0, dE: [Double](repeating: 0, count: 8), features: [:])) }
        func turn(_ yaws: [Double]) { for y in yaws { coach.add(turn: HeadPose(yaw: y, pitch: 0, roll: 0), score: 3) } }
        turn((0..<24).map { 8 + 6 * Double($0) / 23 })
        XCTAssertNil(coach.missingAngle)
        turn((0..<30).map { -21 - 13 * Double($0) / 29 })
        XCTAssertEqual(coach.missingAngle, 10...15)
        turn([Double](repeating: -12, count: 5))
        XCTAssertEqual(coach.phase, .right, "같은 각도의 사진이 모자라면 셀카가 있어도 판정하지 않는다")
        XCTAssertNil(coach.verdict)
        turn([-12])
        XCTAssertEqual(coach.phase, .done)
        XCTAssertEqual(coach.verdict?.label, "차이 거의 없음", "셀카만으로 판정이 생기지 않는다")
    }

    func testDepthAsymmetry() throws {
        let base = CanonicalFace.shared.points.map { $0 / 100 }  // cm → m
        // 대칭 얼굴을 돌리고 옮겨도 0
        let c = cos(0.3), s = sin(0.3)
        func move(_ p: Vec3) -> Vec3 { Vec3(c * p.x + s * p.z + 0.02, p.y - 0.01, -s * p.x + c * p.z + 0.3) }
        let sym = try XCTUnwrap(DepthAsymmetry(points: base.map(move)))
        XCTAssertLessThan(sym.meanMM, 0.2)
        // 본인 왼쪽(+x) 광대만 3mm 바깥으로
        var bumped = base
        for i in [454, 323, 361] { bumped[i].x += 0.003 }
        let a = try XCTUnwrap(DepthAsymmetry(points: bumped.map(move)))
        XCTAssertGreaterThan(a.cheekMM - sym.cheekMM, 1.5)
        XCTAssertNil(DepthAsymmetry(points: [Vec3?](repeating: nil, count: 478)))
    }

    func testSelfies() {
        let s = SelfieSummary(photos: [(10, 3.4), (20, 3.6), (-10, 3.0), (-20, 3.2), (0, 3)])
        XCTAssertEqual(s.count, 5)
        XCTAssertEqual(s.diff ?? 0, 0.4, accuracy: 1e-9)
        XCTAssertEqual(s.se ?? 0, 0.1, accuracy: 1e-9)
        XCTAssertNil(SelfieSummary(photos: [(10, 3)]).diff)
    }

    /// 아이폰용 점수 모델이 파이썬 CLIP 과 같은 임베딩을 내는지 (모델 파일이 있을 때만).
    func testEncoderMatchesPython() async throws {
        let ios = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = ios.appendingPathComponent("SelfieSide/Resources/ScorerEncoder.mlpackage")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "ScorerEncoder.mlpackage 없음")
        let f = try load("image", ImageFixture.self)
        let encoder = try ScoreEncoder(model: MLModel(contentsOf: await MLModel.compileModel(at: url)))
        let crop = RGBImage(width: 224, height: 224, pixels: [UInt8](f.crop))
        let start = Date()
        let e = try encoder.embed([crop, crop])
        print("인코더 2장 \(Date().timeIntervalSince(start)) 초")
        let cosine = zip(e[1], f.embedding).reduce(0.0) { $0 + Double($1.0) * $1.1 }
        print("임베딩 코사인 유사도 \(cosine)")
        XCTAssertGreaterThan(cosine, 0.999)
    }
}
