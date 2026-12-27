import ARKit

/// 앞면 카메라 세션. 처리가 끝날 때까지 새 프레임은 건너뛴다.
final class CameraController: NSObject, ARSessionDelegate, @unchecked Sendable {
    let session = ARSession()
    let converter = FrameConverter()
    /// 카메라 큐에서 호출됨. 이 함수가 끝나야 다음 프레임을 받는다.
    var onFrame: ((FrameData) -> Void)?
    var onFailure: ((String) -> Void)?
    private let work = DispatchQueue(label: "selfieside.frames", qos: .userInitiated)
    private let lock = NSLock()
    private var busy = false

    static var isSupported: Bool { ARFaceTrackingConfiguration.isSupported }

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = DispatchQueue(label: "selfieside.camera", qos: .userInitiated)
    }

    func start() {
        let c = ARFaceTrackingConfiguration()
        c.isLightEstimationEnabled = true
        c.maximumNumberOfTrackedFaces = 1
        session.run(c, options: [.resetTracking, .removeExistingAnchors])
    }

    func stop() { session.pause() }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard let onFrame, begin() else { return }
        let face = frame.anchors.compactMap { $0 as? ARFaceAnchor }.first { $0.isTracked }
        guard let image = converter.rgb(frame.capturedImage) else { return end() }
        let data = FrameData(image: image, milliseconds: Int(frame.timestamp * 1000),
                             depth: face.flatMap { DepthSampler(frame: frame, face: $0) },
                             ar: face.map { ARReading(frame: frame, face: $0) })
        work.async { [self] in
            onFrame(data)
            end()
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        onFailure?((error as? ARError)?.code == .cameraUnauthorized
            ? "설정에서 카메라 사용을 허용해 주세요." : "카메라를 시작하지 못했어요. (\(error.localizedDescription))")
    }

    private func begin() -> Bool {
        lock.withLock { if busy { return false }; busy = true; return true }
    }

    private func end() { lock.withLock { busy = false } }

    /// 가능한 가장 큰 사진 한 장. 고해상도 촬영이 안 되면 지금 프레임을 쓴다.
    func capture() async -> Data? {
        if let f = try? await session.captureHighResolutionFrame(), let d = converter.jpeg(f.capturedImage) { return d }
        return session.currentFrame.flatMap { converter.jpeg($0.capturedImage) }
    }
}
