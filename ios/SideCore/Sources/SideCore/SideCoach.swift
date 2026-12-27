import Foundation

/// 연구에서 만든 값 (scripts/export_ios.py 가 만드는 coach_params.json).
public struct CoachParams: Decodable, Sendable {
    public struct Angle: Decodable, Sendable { let yaw, pitch, roll: Double }
    public struct Feature: Decodable, Sendable { let key, ko: String; let coef, p, mean, sd: Double }
    public struct Concept: Decodable, Sendable { let ko: String; let mean, sd, rho: Double; let text: [Double] }
    let coef: [Double]
    let intercept: Double
    let g: Angle
    let lightGamma: Double
    let features: [Feature]
    let concepts: [Concept]

    public static func load(_ url: URL) throws -> CoachParams {
        try JSONDecoder().decode(CoachParams.self, from: Data(contentsOf: url))
    }

    /// CLIP 임베딩 → 점수 (대략 1~5)
    public func score(_ embedding: [Float]) -> Double {
        zip(coef, embedding).reduce(intercept) { $0 + $1.0 * Double($1.1) }
    }
}

/// 정면 프레임 한 장에서 잰 값.
public struct FrontSample: Sendable {
    public var D: Double  // 왼쪽 반쪽 점수 − 오른쪽 반쪽 점수
    public var pose: HeadPose
    public var light: Double
    public var dE: [Double]  // 왼쪽 반쪽 임베딩 − 오른쪽 반쪽 임베딩
    public var features: [String: Double]

    public init(D: Double, pose: HeadPose, light: Double, dE: [Double], features: [String: Double]) {
        self.D = D; self.pose = pose; self.light = light; self.dE = dE; self.features = features
    }

    /// embeddings: HalfFace.frontComposites 순서(LL, RR 이 세 쌍)
    public init(embeddings e: [[Float]], params: CoachParams, pose: HeadPose, light: Double, features: [String: Double]) {
        let s = e.map(params.score)
        self.init(D: (s[0] - s[1] + s[2] - s[3] + s[4] - s[5]) / 3, pose: pose, light: light,
                  dE: zip(e[0], e[1]).map { Double($0) - Double($1) }, features: features)
    }
}

public struct Evidence: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable, CaseIterable { case front, turn, selfie }
    public var kind: Kind
    public var value: Double, se: Double
    public var sessions: Int
    public var z: Double { value / se }

    public var name: String {
        switch kind {
        case .front: "정면 반쪽 비교"
        case .turn: "실제로 돌린 비교"
        case .selfie: "고른 셀카 비교"
        }
    }
}

public struct AngleTarget: Codable, Sendable, Equatable {
    public var yaw: ClosedRange<Double>  // 부호 있는 yaw (+ 왼얼)
    public var score: Double?
    public var isLeft: Bool { yaw.lowerBound > 0 }

    public var text: String {
        let lo = min(abs(yaw.lowerBound), abs(yaw.upperBound)), hi = max(abs(yaw.lowerBound), abs(yaw.upperBound))
        // 파이썬 '.0f' 처럼 .5 는 짝수로
        func r(_ v: Double) -> Int { Int(v.rounded(.toNearestOrEven)) }
        let tail = score.map { String(format: "° 돌릴 때 점수가 가장 높음 (%.2f점)", $0) } ?? "° 돌리기"
        return "\(isLeft ? "왼뺨" : "오른뺨")이 보이게 \(r(lo))~\(r(hi))\(tail)"
    }
}

public struct Verdict: Codable, Sendable {
    public var index: Double  // 왼얼 우세 지수 0~100
    public var z: Double
    public var label: String
    public var evidence: [Evidence]
    public var light: Double
    public var reasons: [String]
    public var target: AngleTarget?
    public var habit: String?
    public var habitAgrees: Bool?
    public var warning: String?

    public static func label(for index: Double) -> String {
        switch index {
        case 95...: "왼얼사"
        case ...5: "오얼사"
        case 84...: "약한 왼얼사"
        case ...16: "약한 오얼사"
        default: "차이 거의 없음"
        }
    }
}

/// 같은 |yaw| 구간끼리 왼얼 − 오얼 점수 비교 (파이썬 judge.py).
public struct SideJudge: Sendable {
    static let yawRange = 7.0...35.0, maxPitch = 20.0, binWidth = 5.0, autocorr = 3.0
    let minFrames: Int
    private(set) var left = [Int: [Double]](), right = [Int: [Double]]()

    init(minFrames: Int) { self.minFrames = minFrames }

    static func accepts(yaw: Double, pitch: Double) -> Bool { yawRange.contains(abs(yaw)) && abs(pitch) <= maxPitch }

    mutating func add(yaw: Double, pitch: Double, score: Double) {
        guard Self.accepts(yaw: yaw, pitch: pitch) else { return }
        let b = Int(abs(yaw) / Self.binWidth)
        if yaw > 0 { left[b, default: []].append(score) } else { right[b, default: []].append(score) }
    }

    var counts: (left: Int, right: Int) {
        (left.values.reduce(0) { $0 + $1.count }, right.values.reduce(0) { $0 + $1.count })
    }

    /// 부호 있는 yaw 구간 중앙값 → 평균 점수
    public var curve: [(yaw: Double, score: Double)] {
        (left.map { ((Double($0.key) + 0.5) * Self.binWidth, mean($0.value)) }
            + right.map { (-(Double($0.key) + 0.5) * Self.binWidth, mean($0.value)) }).sorted { $0.0 < $1.0 }
            .map { (yaw: $0.0, score: $0.1) }
    }

    func result() -> (diff: Double, se: Double)? {
        let n = counts
        guard n.left >= minFrames, n.right >= minFrames else { return nil }
        var num = 0.0, den = 0.0, v = 0.0
        for (b, L) in left {
            guard let R = right[b] else { continue }
            let w = Double(min(L.count, R.count))
            let sL = sampleSD(L), sR = sampleSD(R)
            num += w * (mean(L) - mean(R))
            den += w
            v += w * w * (sL * sL / max(Double(L.count) / Self.autocorr, 1) + sR * sR / max(Double(R.count) / Self.autocorr, 1))
        }
        guard den > 0 else { return nil }
        return (num / den, v.squareRoot() / den)
    }
}

/// 새 사람 판정: 정면 스캔 → 왼뺨 → 오른뺨 → 결론 (파이썬 coach.py 와 같은 계산).
public struct SideCoach: Sendable {
    public enum Phase: String, Sendable { case front, left, right, done }
    struct Session: Sendable { var evidence: [Evidence]; var light: Double; var reasons: [String] }

    static let lightGammaFront = -0.085
    static let tauFront = 0.172 / 2.0.squareRoot(), tauTurn = 0.133 / 2.0.squareRoot()
    static let weights: [Evidence.Kind: Double] = [.turn: 2, .front: 1, .selfie: 0.5]

    public let params: CoachParams
    public let frontCount: Int, sideCount: Int
    public private(set) var phase = Phase.front
    public private(set) var judge: SideJudge
    public private(set) var verdict: Verdict?
    public private(set) var selfies: SelfieSummary?
    public var sessionCount: Int { sessions.count }
    private var front = [FrontSample]()
    private var sessions = [Session]()

    public init(params: CoachParams, frontCount: Int = 8, sideCount: Int = 24) {
        self.params = params; self.frontCount = frontCount; self.sideCount = sideCount
        judge = SideJudge(minFrames: max(sideCount / 2, 6))
    }

    public mutating func reset(keepSessions: Bool = false) {
        if !keepSessions { sessions = [] }
        phase = .front; front = []; verdict = nil
        judge = SideJudge(minFrames: max(sideCount / 2, 6))
    }

    public var progress: Double {
        switch phase {
        case .front: Double(front.count) / Double(frontCount)
        case .left: min(Double(judge.counts.left) / Double(sideCount), 1)
        case .right: min(Double(judge.counts.right) / Double(sideCount), 1)
        case .done: 1
        }
    }

    /// 지금 단계에서 이 자세의 프레임을 쓸 수 있는가
    public func wants(_ p: HeadPose) -> Bool {
        switch phase {
        case .front: abs(p.yaw) <= 6 && abs(p.pitch) <= 15
        case .left: SideJudge.accepts(yaw: p.yaw, pitch: p.pitch) && p.yaw > 0
        case .right: SideJudge.accepts(yaw: p.yaw, pitch: p.pitch) && p.yaw < 0
        case .done: false
        }
    }

    public mutating func add(front sample: FrontSample) {
        guard phase == .front else { return }
        front.append(sample)
        if front.count >= frontCount { phase = .left }
    }

    public mutating func add(turn pose: HeadPose, score: Double) {
        guard phase == .left || phase == .right, wants(pose) else { return }
        judge.add(yaw: pose.yaw, pitch: pose.pitch, score: score)
        // 추천 각도를 고르려면 각도 구간이 둘 이상 필요
        if phase == .left, judge.counts.left >= sideCount, judge.left.count >= 2 {
            phase = .right
        } else if phase == .right, judge.counts.right >= sideCount, judge.right.count >= 2 {
            finishSession()
        }
    }

    /// 시험용: 모인 값으로 이번 측정을 끝냄
    mutating func finishSession() {
        phase = .done
        sessions.append(sessionEvidence())
        verdict = conclude()
    }

    mutating func load(front f: [FrontSample], turn: [(HeadPose, Double)]) {
        front = f
        for (p, s) in turn { judge.add(yaw: p.yaw, pitch: p.pitch, score: s) }
    }

    public mutating func set(selfies s: SelfieSummary?) {
        selfies = s
        if phase == .done { verdict = conclude() }
    }

    private func sessionEvidence() -> Session {
        let light = mean(front.map(\.light))
        var ev = [Evidence]()
        if !front.isEmpty {
            let g = params.g
            let adj = front.map { $0.D - (g.yaw * $0.pose.yaw + g.pitch * $0.pose.pitch + g.roll * $0.pose.roll) }
            let v = mean(adj) - Self.lightGammaFront * light
            let seF = adj.count > 1 ? sampleSD(adj) / max(Double(adj.count) / 3, 1).squareRoot() : 0.05
            ev.append(Evidence(kind: .front, value: v, se: hypot(seF, Self.tauFront), sessions: 1))
        }
        if let r = judge.result() {
            ev.append(Evidence(kind: .turn, value: r.diff - params.lightGamma * light, se: hypot(r.se, Self.tauTurn), sessions: 1))
        }
        return Session(evidence: ev, light: light, reasons: reasons())
    }

    private func conclude() -> Verdict {
        var ev = [Evidence]()
        for k in [Evidence.Kind.front, .turn] {
            let e = sessions.flatMap(\.evidence).filter { $0.kind == k }
            guard !e.isEmpty else { continue }
            let w = e.map { 1 / ($0.se * $0.se) }, sum = w.reduce(0, +)
            ev.append(Evidence(kind: k, value: zip(w, e).reduce(0) { $0 + $1.0 * $1.1.value } / sum,
                               se: 1 / sum.squareRoot(), sessions: e.count))
        }
        if let s = selfies, let d = s.diff, let se = s.se {
            ev.append(Evidence(kind: .selfie, value: d, se: se, sessions: 1))
        }
        let num = ev.reduce(0) { $0 + Self.weights[$1.kind]! * max(min($1.z, 6), -6) }
        let den = ev.reduce(0) { $0 + pow(Self.weights[$1.kind]!, 2) }.squareRoot()
        let z = den > 0 ? num / den : 0
        let index = 50 * (1 + erf(z / 2.0.squareRoot()))
        let light = mean(sessions.map(\.light))
        var v = Verdict(index: index, z: z, label: Verdict.label(for: index), evidence: ev, light: light,
                        reasons: sessions.last?.reasons ?? [], target: target(index))
        if let s = selfies, s.left + s.right > 0 {
            v.habit = s.left > s.right ? "왼얼" : s.right > s.left ? "오얼" : "반반"
            v.habitAgrees = (v.habit == "왼얼" && index > 50) || (v.habit == "오얼" && index < 50)
        }
        if abs(light) > 0.05 {
            v.warning = "빛이 본인 \(light > 0 ? "왼쪽" : "오른쪽")에서 더 들어와서 결과가 달라질 수 있어요. 빛을 정면에서 받고 한 번 더 재 보세요."
        }
        return v
    }

    private func target(_ index: Double) -> AngleTarget? {
        let side: Double = index >= 50 ? 1 : -1
        guard let best = judge.curve.filter({ $0.yaw * side > 0 }).max(by: { $0.score < $1.score }) else { return nil }
        let lo = max(abs(best.yaw) - 2.5, 7), hi = abs(best.yaw) + 2.5
        return AngleTarget(yaw: side > 0 ? lo...hi : -hi ... -lo, score: best.score)
    }

    private func reasons() -> [String] {
        guard !front.isEmpty else { return [] }
        var items = [(Double, String)]()
        for f in params.features where f.p < 0.05 {
            let v = mean(front.map { $0.features[f.key] ?? .nan })
            guard v.isFinite else { continue }
            let z = min(max((v - f.mean) / f.sd, -4), 4)
            items.append((f.coef * z, "\(f.ko): \(v > 0 ? "왼쪽" : "오른쪽")이 더 큼/높음"))
        }
        for c in params.concepts where abs(c.rho) >= 0.08 {
            let s = mean(front.map { f in zip(c.text, f.dE).reduce(0) { $0 + $1.0 * $1.1 } })
            let z = min(max((s - c.mean) / c.sd, -4), 4)
            items.append((z * c.rho * 0.1, "'\(c.ko)' 느낌: \(z > 0 ? "왼쪽" : "오른쪽") 반쪽이 더 강함"))
        }
        return items.sorted { abs($0.0) > abs($1.0) }.prefix(4).map { "\($0.0 > 0 ? "왼쪽" : "오른쪽") 유리 · \($0.1)" }
    }
}

/// 본인이 잘 나왔다고 고른 셀카들의 왼얼/오얼 비교.
public struct SelfieSummary: Codable, Sendable {
    public var count: Int, left: Int, right: Int
    public var diff: Double?, se: Double?

    /// photos: (yaw, 점수)
    public init(photos: [(yaw: Double, score: Double)]) {
        let L = photos.filter { $0.yaw >= 7 }, R = photos.filter { $0.yaw <= -7 }
        count = photos.count; left = L.count; right = R.count
        guard L.count >= 2, R.count >= 2 else { return }
        // 점수 ~ 왼얼 여부 + |yaw| : 집단 평균을 뺀 뒤 |yaw| 기울기를 구하는 것과 같다
        func center(_ v: [Double]) -> [Double] { let m = mean(v); return v.map { $0 - m } }
        let xL = L.map { abs($0.yaw) }, xR = R.map { abs($0.yaw) }
        let x = center(xL) + center(xR), y = center(L.map(\.score)) + center(R.map(\.score))
        let sxx = x.reduce(0) { $0 + $1 * $1 }
        let slope = sxx > 1e-9 ? zip(x, y).reduce(0) { $0 + $1.0 * $1.1 } / sxx : 0
        let dx = mean(xL) - mean(xR)
        diff = mean(L.map(\.score)) - mean(R.map(\.score)) - slope * dx
        let rss = zip(x, y).reduce(0) { $0 + pow($1.1 - slope * $1.0, 2) }
        let s2 = rss / Double(max(L.count + R.count - 3, 1))
        let varD = s2 * (1 / Double(L.count) + 1 / Double(R.count) + (sxx > 1e-9 ? dx * dx / sxx : 0))
        se = max(varD.squareRoot(), 0.1)
    }
}
