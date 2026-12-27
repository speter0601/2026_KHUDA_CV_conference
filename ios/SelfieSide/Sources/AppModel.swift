import Photos
import SideCore
import SwiftUI

@MainActor @Observable
final class AppModel {
    enum Screen { case home, measure, result, shoot, photo }

    var screen = Screen.home
    var reading = LiveReading()
    var coach: SideCoach?
    var depth: DepthAsymmetry?
    var error: String?
    var selfieNote: String?
    var mirroredSelfies = false
    var photo: PhotoLight?
    var photoPreview: UIImage?
    var strength = 1.0  // 조명 보정 세기 0~1
    var saved = false
    var isSaving = false
    var lightroomFiles: [URL]?
    var hold = 0.0  // 자동 촬영까지 0~1
    var isLoading = true

    let camera = CameraController()
    private var analyzer: Analyzer?
    private var holdStart: Date?
    private var capturing = false
    /// 화면 상태를 카메라 큐에서 읽기 위한 사본
    private let measuring = Flag()

    static let holdSeconds = 3.0

    var verdict: Verdict? { coach?.verdict }

    /// 촬영 안내 목표. 추천 각도가 없으면 안내하지 않는다.
    var target: AngleTarget? { verdict?.target }

    func load() async {
        guard analyzer == nil else { return }
        do {
            let a = try await Task.detached(priority: .userInitiated) { try Analyzer() }.value
            analyzer = a
            coach = a.coach
            let measuring = measuring
            camera.onFrame = { [weak self] frame in
                do {
                    let r = try a.process(frame, measuring: measuring.value)
                    let c = a.coach, d = a.depth
                    Task { @MainActor in self?.update(r, c, d) }
                } catch {
                    Task { @MainActor in self?.error = "분석 중 문제가 생겼어요. (\(error.localizedDescription))" }
                }
            }
            camera.onFailure = { [weak self] m in Task { @MainActor in self?.error = m } }
        } catch { self.error = error.localizedDescription }
        isLoading = false
    }

    func startMeasuring(again: Bool = false) {
        guard CameraController.isSupported else {
            error = "이 기기에서는 얼굴 추적을 쓸 수 없어요."
            return
        }
        analyzer?.reset(keepSessions: again)
        coach = analyzer?.coach
        measuring.value = true
        go(.measure)
        camera.start()
    }

    func startShooting() {
        resetHold()
        go(.shoot)
        camera.start()
    }

    func goHome() { go(.home) }

    private func go(_ s: Screen) {
        if s != .measure { measuring.value = false }
        if s != .measure && s != .shoot { camera.stop() }
        screen = s
        UIApplication.shared.isIdleTimerDisabled = s == .measure || s == .shoot
    }

    private func update(_ r: LiveReading, _ c: SideCoach, _ d: DepthAsymmetry?) {
        reading = r
        if screen == .measure {
            if coach?.phase != c.phase { UINotificationFeedbackGenerator().notificationOccurred(.success) }
            coach = c
            depth = d
            if c.phase == .done { go(.result) }
        } else if screen == .shoot {
            updateHold()
        }
    }

    var isInTarget: Bool {
        guard let t = target, let p = reading.pose else { return false }
        return t.yaw.contains(p.yaw) && abs(p.pitch) <= 12
    }

    private func updateHold() {
        guard isInTarget, !capturing else { return resetHold() }
        let start = holdStart ?? Date()
        holdStart = start
        hold = min(Date().timeIntervalSince(start) / Self.holdSeconds, 1)
        if hold >= 1 { shoot() }
    }

    private func resetHold() { holdStart = nil; hold = 0 }

    func shoot() {
        guard !capturing else { return }
        capturing = true
        Task {
            let d = await camera.capture()
            var shot: PhotoLight?
            if let d, let analyzer {
                let conv = camera.converter
                shot = try? await Task.detached { try PhotoLight.load(d, analyzer: analyzer, converter: conv) }.value
            }
            capturing = false
            resetHold()
            guard screen == .shoot else { return }
            guard let shot else { error = "사진을 찍지 못했어요. 다시 시도해 주세요."; return }
            UINotificationFeedbackGenerator().notificationOccurred(.success)
            photo = shot
            strength = shot.report?.needsCorrection == true ? 1 : 0
            saved = false
            await renderPhoto()
            go(.photo)
        }
    }

    /// 지금 세기로 미리보기를 다시 그림
    func renderPhoto() async {
        guard let photo else { return }
        let s = strength
        let img = await Task.detached { photo.previewImage(strength: s) }.value
        if s == strength { photoPreview = img }
    }

    func prepareLightroom() async {
        guard let photo else { return }
        let s = strength, conv = camera.converter
        do { lightroomFiles = try await Task.detached { try photo.lightroomFiles(strength: s, converter: conv) }.value }
        catch { self.error = "라이트룸 파일을 만들지 못했어요. (\(error.localizedDescription))" }
    }

    func savePhoto() async {
        guard let photo, !isSaving else { return }
        isSaving = true
        defer { isSaving = false }
        let s = strength, conv = camera.converter
        guard let data = await Task.detached(operation: { photo.jpeg(strength: s, converter: conv) }).value else {
            error = "사진을 만들지 못했어요."
            return
        }
        guard await PHPhotoLibrary.requestAuthorization(for: .addOnly) == .authorized else {
            error = "설정에서 사진 추가를 허용해 주세요."
            return
        }
        do {
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: nil)
            }
            saved = s == strength
        } catch { self.error = "사진을 저장하지 못했어요. (\(error.localizedDescription))" }
    }

    func analyze(selfies: [Data]) async {
        guard let analyzer else { return }
        selfieNote = "셀카를 분석하고 있어요"
        let mirrored = mirroredSelfies, conv = camera.converter
        do {
            let s = try await Task.detached { try analyzer.analyze(selfies: selfies, mirrored: mirrored, converter: conv) }.value
            coach = analyzer.coach
            selfieNote = "\(s.count)장 분석: 왼얼 \(s.left)장, 오얼 \(s.right)장"
                + (s.diff == nil ? "\n왼얼과 오얼이 2장씩 있어야 판정에 반영돼요." : "")
        } catch { selfieNote = nil; self.error = error.localizedDescription }
    }

    /// 연구용 측정 기록 (사진은 들어가지 않음)
    var report: String {
        struct Report: Encodable {
            var date = Date()
            var verdict: Verdict?
            var sessions: Int
            var curve: [[Double]]
            var depth3D: DepthAsymmetry?
            var lastAR: ARReading?
            var lastPoseYaw: Double?
        }
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        let r = Report(verdict: verdict, sessions: coach?.sessionCount ?? 0,
                       curve: coach?.judge.curve.map { [$0.yaw, $0.score] } ?? [], depth3D: depth,
                       lastAR: reading.ar, lastPoseYaw: reading.pose?.yaw)
        return (try? e.encode(r)).map { String(decoding: $0, as: UTF8.self) } ?? "{}"
    }
}

/// 여러 스레드에서 읽는 참/거짓 값
final class Flag: @unchecked Sendable {
    private let lock = NSLock()
    private var v = false
    var value: Bool {
        get { lock.withLock { v } }
        set { lock.withLock { v = newValue } }
    }
}
