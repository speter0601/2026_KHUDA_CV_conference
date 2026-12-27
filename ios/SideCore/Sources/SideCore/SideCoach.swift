import Foundation

/// 연구에서 만든 값 (scripts/export_ios.py 가 만드는 coach_params.json).
public struct CoachParams: Decodable, Sendable {
    public struct Feature: Decodable, Sendable { let key, ko: String; let coef, p, mean, sd: Double }
    public struct Concept: Decodable, Sendable { let ko: String; let mean, sd, rho: Double; let text: [Double] }
    let coef: [Double]
    let intercept: Double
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

/// 정면 프레임 한 장에서 잰 값. 판정에는 쓰지 않고 측정 기록의 이유와 빛 경고에만 쓴다.
public struct FrontSample: Sendable {
    public var light: Double
    public var dE: [Double]  // 왼쪽 반쪽 임베딩 − 오른쪽 반쪽 임베딩
    public var features: [String: Double]

    public init(light: Double, dE: [Double], features: [String: Double]) {
        self.light = light; self.dE = dE; self.features = features
    }

    /// embeddings: HalfFace.frontComposites 순서(왼쪽 합성, 오른쪽 합성)
    public init(embeddings e: [[Float]], light: Double, features: [String: Double]) {
        self.init(light: light, dE: zip(e[0], e[1]).map { Double($0) - Double($1) }, features: features)
    }
}

public struct Evidence: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable, CaseIterable { case turn, selfie }
    public var kind: Kind
    public var value: Double, se: Double
    public var z: Double  // 증거의 세기 (돌린 비교는 개인차로 줄인 값, 셀카는 ±2 까지)
    public var sessions: Int

    public var name: String {
        switch kind {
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
    public var z: Double  // 근거를 합친 왼얼 쪽 증거의 세기
    public var score: Double  // −100 오얼 ~ 0 ~ +100 왼얼
    public var label: String
    public var evidence: [Evidence]
    public var light: Double
    public var reasons: [String]  // 판정과 같은 쪽만. 판정과 잘 안 맞아서 화면에는 쓰지 않고 기록에만 남긴다
    public var target: AngleTarget?
    public var habit: String?
    public var habitAgrees: Bool?
    public var warning: String?

    /// 약한 판정 이상인가 (조금 기움은 판정이 아님)
    public var isDecided: Bool { abs(z) >= 1 }
    /// 차이 거의 없음
    public var isEven: Bool { abs(z) < 0.5 }

    public static func score(z: Double) -> Double { 100 * erf(z / 2.0.squareRoot()) }

    /// 점수로는 90, 68, 38 이 경계 (docs/scoring_function.md)
    public static func label(z: Double) -> String {
        let s = z > 0 ? "왼얼" : "오얼"
        return switch abs(z) {
        case 1.6449...: "\(s)사"
        case 1...: "약한 \(s)사"
        case 0.5...: "\(s) 쪽으로 조금 기움"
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

    /// pairs: 같은 각도 구간에서 짝지은 장수
    func result() -> (diff: Double, se: Double, pairs: Double)? {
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
        // 흔들림이나 차이가 정확히 0 이면 파이썬과 같이 0.03
        return (num / den, v > 0 && num != 0 ? v.squareRoot() / den : 0.03, den)
    }
}

/// 새 사람 판정: 정면 스캔 → 왼뺨 → 오른뺨 → 결론.
/// 파이썬 coach.py 와 같은 계산. 식과 근거는 docs/scoring_function.md, 바꾸면 웹(web/coach.js)까지 함께 바꾼다.
public struct SideCoach: Sendable {
    public enum Phase: String, Sendable { case front, left, right, done }
    struct Session: Sendable { var turn: (value: Double, se: Double)?; var light: Double; var reasons: [String] }

    /// 왼얼 − 오얼 차이가 다시 잴 때 흔들리는 폭과 사람마다 다른 폭 (London 102명)
    static let tauTurn = 0.114, sdTurn = 0.164
    static let weights: [Evidence.Kind: Double] = [.turn: 2, .selfie: 0.5]
    static let sideLight = 0.15, minPairs = 6.0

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

    /// 오른쪽을 다 찍었는데 왼쪽과 같은 각도의 사진이 모자랄 때, 더 찍어야 할 고개 각도(부호 없음)
    public var missingAngle: ClosedRange<Double>? {
        guard phase == .right, judge.counts.right >= sideCount else { return nil }
        let lack = { (b: Int) in judge.left[b]!.count - (judge.right[b]?.count ?? 0) }
        guard let b = judge.left.keys.max(by: { (lack($0), $1) < (lack($1), $0) }) else { return nil }
        let lo = Double(b) * SideJudge.binWidth, r = SideJudge.yawRange
        return max(lo, r.lowerBound)...min(lo + SideJudge.binWidth, r.upperBound)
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
        } else if phase == .right, judge.counts.right >= sideCount, judge.right.count >= 2, turnEvidence() != nil {
            finishSession()  // 왼쪽과 같은 각도의 사진이 모일 때까지 계속 모은다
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

    /// 한두 장으로 판정이 정해지지 않게, 짝이 모자라면 nil
    private func turnEvidence() -> (value: Double, se: Double)? {
        guard let r = judge.result(), r.pairs >= Self.minPairs else { return nil }
        return (r.diff, hypot(r.se, Self.tauTurn))
    }

    private func sessionEvidence() -> Session {
        Session(turn: turnEvidence(), light: front.isEmpty ? 0 : mean(front.map(\.light)), reasons: reasons())
    }

    /// 돌린 비교가 없으면 nil. 셀카만으로는 판정하지 않는다.
    private func conclude() -> Verdict? {
        let turns = sessions.compactMap(\.turn)
        guard !turns.isEmpty else { return nil }
        let w = turns.map { 1 / ($0.se * $0.se) }, sum = w.reduce(0, +)
        let value = zip(w, turns).reduce(0) { $0 + $1.0 * $1.1.value } / sum, se = 1 / sum.squareRoot()
        // 개인차 분포를 함께 써서, Φ(z) 가 "진짜 차이가 왼얼 쪽일 확률"이 되게 한다
        var ev = [Evidence(kind: .turn, value: value, se: se, z: value / se * Self.sdTurn / hypot(Self.sdTurn, se),
                           sessions: turns.count)]
        if let s = selfies, let d = s.diff, let se = s.se {
            // ±2 로 제한하면 셀카가 아무리 크게 차이 나도 판정이 한 단계까지만 바뀐다
            ev.append(Evidence(kind: .selfie, value: d, se: se, z: max(min(d / se, 2), -2), sessions: 1))
        }
        let num = ev.reduce(0) { $0 + Self.weights[$1.kind]! * $1.z }
        let den = ev.reduce(0) { $0 + pow(Self.weights[$1.kind]!, 2) }.squareRoot()
        let z = num / den
        let light = mean(sessions.map(\.light))
        var v = Verdict(z: z, score: Verdict.score(z: z), label: Verdict.label(z: z), evidence: ev, light: light,
                        reasons: sessions.last?.reasons ?? [], target: target(left: z >= 0))
        if !v.isEven { v.reasons = v.reasons.filter { $0.hasPrefix(z > 0 ? "왼쪽" : "오른쪽") } }
        if let s = selfies, s.left + s.right > 0 {
            v.habit = s.left > s.right ? "왼얼" : s.right > s.left ? "오얼" : "반반"
            v.habitAgrees = (v.habit == "왼얼" && z > 0) || (v.habit == "오얼" && z < 0)
        }
        if abs(light) > Self.sideLight {
            v.warning = "빛이 본인 \(light > 0 ? "왼쪽" : "오른쪽")에서 더 들어와서 결과가 달라질 수 있어요. 빛을 정면에서 받고 한 번 더 재 보세요."
        }
        return v
    }

    private func target(left: Bool) -> AngleTarget? {
        let side: Double = left ? 1 : -1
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
