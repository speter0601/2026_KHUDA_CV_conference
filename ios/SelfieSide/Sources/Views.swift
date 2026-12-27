import ARKit
import Charts
import PhotosUI
import SceneKit
import SideCore
import SwiftUI

extension Color {
    static let leftSide = Color(red: 0.96, green: 0.55, blue: 0.25)
    static let rightSide = Color(red: 0.36, green: 0.62, blue: 0.95)
}

struct RootView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var app = app
        Group {
            switch app.screen {
            case .home: HomeView()
            case .measure: MeasureView()
            case .result: ResultView()
            case .shoot: ShootView()
            case .photo: PhotoView()
            }
        }
        .task { await app.load() }
        .alert("알림", isPresented: Binding(get: { app.error != nil }, set: { if !$0 { app.error = nil } })) {
            Button("확인") {}
        } message: { Text(app.error ?? "") }
    }
}

struct HomeView: View {
    @Environment(AppModel.self) private var app
    @State private var picks = [PhotosPickerItem]()

    var body: some View {
        @Bindable var app = app
        VStack(alignment: .leading, spacing: 20) {
            Spacer()
            Text("나는 왼얼사일까,\n오얼사일까?").font(.largeTitle.bold())
            Text("왼얼사는 왼쪽 얼굴 사수, 오얼사는 오른쪽 얼굴 사수예요. 정면을 본 뒤 고개를 양쪽으로 돌리면 어느 쪽이 더 잘 나오는지 알려 드려요.")
                .foregroundStyle(.secondary)
            Spacer()
            VStack(alignment: .leading, spacing: 10) {
                PhotosPicker(selection: $picks, maxSelectionCount: 20, matching: .images) {
                    Label("잘 나온 셀카도 함께 분석하기 (선택)", systemImage: "photo.on.rectangle")
                }
                Toggle("거울 모드로 저장된 셀카예요", isOn: $app.mirroredSelfies).font(.subheadline)
                if let n = app.selfieNote { Text(n).font(.footnote).foregroundStyle(.secondary) }
            }
            .padding().background(.quaternary, in: .rect(cornerRadius: 16))
            .disabled(app.isLoading)
            if app.verdict != nil {
                Button("지난 결과 보기") { app.screen = .result }.frame(maxWidth: .infinity)
            }
            Button { app.startMeasuring() } label: {
                Text(app.isLoading ? "모델을 불러오는 중" : "측정 시작").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).controlSize(.large).disabled(app.isLoading)
            Text("사진과 얼굴 정보는 이 아이폰 안에서만 처리해요.").font(.footnote).foregroundStyle(.secondary)
        }
        .padding(24)
        .onChange(of: picks) { _, items in
            Task {
                var data = [Data]()
                for i in items { if let d = try? await i.loadTransferable(type: Data.self) { data.append(d) } }
                if !data.isEmpty { await app.analyze(selfies: data) }
            }
        }
    }
}

/// 거울처럼 보이는 앞면 카메라 화면
struct CameraPreview: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let v = ARSCNView()
        v.session = session
        v.automaticallyUpdatesLighting = false
        v.rendersContinuously = true
        return v
    }

    func updateUIView(_ v: ARSCNView, context: Context) {}
}

struct MeasureView: View {
    @Environment(AppModel.self) private var app

    /// 왼쪽과 같은 각도의 사진이 모자랄 때
    private var matchHint: String? {
        guard let r = app.coach?.missingAngle, let p = app.reading.pose else { return nil }
        let head = "왼쪽에서 찍은 각도와 맞추면 끝나요. "
        return head + (-p.yaw < r.lowerBound ? "본인 왼쪽으로 조금 더 돌려 주세요."
            : -p.yaw > r.upperBound ? "조금 덜 돌려 주세요." : "좋아요, 그대로 있어 주세요.")
    }

    private var guide: (step: String, title: String, detail: String) {
        switch app.coach?.phase ?? .front {
        case .front: ("1 / 3", "정면을 보세요", "카메라를 똑바로 보고 무표정으로 잠시 멈춰 주세요.")
        case .left: ("2 / 3", "왼뺨이 보이게 돌리세요", "고개를 본인 오른쪽으로, 조금씩 여러 각도로 천천히 돌려 주세요.")
        case .right: ("3 / 3", "오른뺨이 보이게 돌리세요", matchHint ?? "고개를 본인 왼쪽으로, 아까와 비슷한 각도까지 돌려 주세요.")
        case .done: ("", "끝났어요", "")
        }
    }

    var body: some View {
        ZStack {
            CameraPreview(session: app.camera.session).ignoresSafeArea()
            VStack {
                HStack {
                    Button("그만하기") { app.goHome() }.buttonStyle(.bordered)
                    Spacer()
                    Text(guide.step).monospacedDigit().padding(8).background(.ultraThinMaterial, in: .capsule)
                }
                Spacer()
                VStack(alignment: .leading, spacing: 10) {
                    Text(guide.title).font(.title2.bold())
                    Text(app.reading.pose == nil ? "얼굴이 화면에 다 보이게 해 주세요." : guide.detail).foregroundStyle(.secondary)
                    ProgressView(value: app.coach?.progress ?? 0).tint(app.reading.used ? .green : .gray)
                    LightRow(light: app.reading.light)
                }
                .padding().frame(maxWidth: .infinity, alignment: .leading)
                .background(.ultraThinMaterial, in: .rect(cornerRadius: 20))
            }
            .padding()
        }
    }
}

/// 빛 방향 안내. 밝은 쪽으로 몸을 돌리면 빛이 정면에서 온다.
/// 어느 쪽 빛이 유리한지는 아직 모르므로(한 사람 예비 결과뿐, docs/lighting.md) 늘 고른 빛을 권한다.
struct LightRow: View {
    let light: Double?

    var body: some View {
        if let l = light {
            let even = abs(l) <= LightReport.sideOK
            Label(even ? "빛이 양쪽에 고르게 들어와요" : "빛이 옆에서 와요. 몸을 본인 \(l > 0 ? "왼쪽" : "오른쪽")으로 조금 돌려 정면에서 받으세요.",
                  systemImage: even ? "sun.max.fill" : "sun.min")
                .font(.footnote).foregroundStyle(even ? .green : .yellow)
        }
    }
}

struct ResultView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        if let v = app.verdict {
            let color: Color = v.isEven ? .secondary : v.z > 0 ? .leftSide : .rightSide
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("측정 \(app.coach?.sessionCount ?? 1)회 결과").foregroundStyle(.secondary)
                        Text(v.label).font(.system(size: 44, weight: .bold)).minimumScaleFactor(0.6).foregroundStyle(v.isEven ? .primary : color)
                        Text(v.isEven ? "가운데에 가까워요" : "\(v.z > 0 ? "왼얼" : "오얼") 쪽 \(Int(abs(v.score).rounded()))점").monospacedDigit()
                        ScoreBar(score: v.score, color: color)
                        Text("가운데가 0점, 양쪽 끝이 100점이에요. 90점부터 왼얼사·오얼사, 68점부터 약한 판정이고, 그보다 낮으면 판정하지 않아요.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    if let t = v.target {
                        block("추천 각도") { Text(t.text) }
                    }
                    if let c = app.coach?.judge.curve, !c.isEmpty {
                        block("각도별 점수") { CurveChart(curve: c) }
                    }
                    block("근거") {
                        ForEach(v.evidence, id: \.kind) { e in
                            HStack {
                                Text(e.name)
                                Spacer()
                                Text(String(format: "%+.3f점", e.value)).monospacedDigit().foregroundStyle(e.value > 0 ? Color.leftSide : .rightSide)
                            }
                        }
                        Text("+ 는 왼얼, − 는 오얼이 더 높다는 뜻이에요.").font(.footnote).foregroundStyle(.secondary)
                    }
                    if let d = app.depth {
                        block("3D로 잰 좌우 차이 (참고)") {
                            Text("거울상과의 평균 차이 \(String(format: "%.1f", d.meanMM))mm")
                            Text("광대는 \(side(d.cheekMM)), 턱선은 \(side(d.jawMM)) 더 나와 있어요.")
                            Text("판정에는 쓰지 않아요. 1mm보다 작은 차이는 측정 오차일 수 있어요.").font(.footnote).foregroundStyle(.secondary)
                        }
                    }
                    if let h = v.habit {
                        block("평소 습관") { 
                            Text(h == "반반" ? "고른 셀카는 왼얼과 오얼이 반반이에요." : "고른 셀카는 \(h)이 더 많아요."
                                + (v.isDecided ? " 이번 결과와 \(v.habitAgrees == true ? "같은" : "다른") 쪽이에요." : ""))
                        }
                    }
                    if let w = v.warning { Label(w, systemImage: "exclamationmark.triangle").foregroundStyle(.yellow).font(.subheadline) }
                    VStack(spacing: 12) {
                        if v.target != nil {
                            Button { app.startShooting() } label: { Text("이 각도로 셀카 찍기").frame(maxWidth: .infinity) }
                                .buttonStyle(.borderedProminent)
                        }
                        Button { app.startMeasuring(again: true) } label: { Text("조명을 바꿔 한 번 더 재기").frame(maxWidth: .infinity) }
                            .buttonStyle(.bordered)
                        HStack {
                            Button("처음으로") { app.goHome() }
                            Spacer()
                            ShareLink("측정 기록 보내기", item: app.report)
                        }
                    }
                    .controlSize(.large)
                    Text("한 번 측정은 그때 조명에 흔들려요. 조명을 바꿔 3번 이상 재면 더 정확해요.").font(.footnote).foregroundStyle(.secondary)
                }
                .padding(24)
            }
        }
    }

    private func side(_ mm: Double) -> String { "\(mm > 0 ? "왼쪽" : "오른쪽")이 \(String(format: "%.1f", abs(mm)))mm" }

    private func block(_ title: String, @ViewBuilder _ content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline)
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// 가운데 0, 왼쪽 끝 오얼 100, 오른쪽 끝 왼얼 100
struct ScoreBar: View {
    let score: Double, color: Color

    var body: some View {
        VStack(spacing: 4) {
            GeometryReader { g in
                let x = g.size.width * (score + 100) / 200, mid = g.size.width / 2
                ZStack(alignment: .leading) {
                    Capsule().fill(.quaternary)
                    Rectangle().fill(color).frame(width: abs(x - mid)).offset(x: min(x, mid))
                    Circle().fill(.white).frame(width: 18).offset(x: min(max(x - 9, 0), g.size.width - 18))
                }
            }
            .frame(height: 18)
            HStack { Text("오얼사"); Spacer(); Text("왼얼사") }.font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct CurveChart: View {
    let curve: [(yaw: Double, score: Double)]

    var body: some View {
        Chart(curve, id: \.yaw) { p in
            LineMark(x: .value("각도", p.yaw), y: .value("점수", p.score), series: .value("쪽", p.yaw > 0 ? "왼얼" : "오얼"))
                .foregroundStyle(p.yaw > 0 ? Color.leftSide : .rightSide)
            PointMark(x: .value("각도", p.yaw), y: .value("점수", p.score))
                .foregroundStyle(p.yaw > 0 ? Color.leftSide : .rightSide)
        }
        .chartXScale(domain: -36...36)
        .chartYScale(domain: .automatic(includesZero: false))
        .chartXAxisLabel("← 오른뺨이 보임 (도) 왼뺨이 보임 →", alignment: .center)
        .frame(height: 160)
    }
}

struct ShootView: View {
    @Environment(AppModel.self) private var app

    /// 화면이 거울이라 본인 왼쪽이 화면 왼쪽. 말로는 본인 기준으로 안내
    private var guide: String {
        guard let t = app.target else { return "" }
        guard let p = app.reading.pose else { return "얼굴이 화면에 다 보이게 해 주세요" }
        if p.yaw < t.yaw.lowerBound { return "고개를 본인 오른쪽으로 \(Int((t.yaw.lowerBound - p.yaw).rounded(.up)))도 더" }
        if p.yaw > t.yaw.upperBound { return "고개를 본인 왼쪽으로 \(Int((p.yaw - t.yaw.upperBound).rounded(.up)))도 더" }
        if abs(p.pitch) > 12 { return "카메라를 눈높이에 맞춰 주세요" }
        return "좋아요, 그대로 멈추세요"
    }

    var body: some View {
        ZStack {
            CameraPreview(session: app.camera.session).ignoresSafeArea()
            VStack {
                HStack {
                    Button("결과로") { app.camera.stop(); app.screen = .result }.buttonStyle(.bordered)
                    Spacer()
                }
                Spacer()
                VStack(spacing: 14) {
                    Text(guide).font(.title3.bold()).multilineTextAlignment(.center)
                    if let t = app.target { AngleGauge(yaw: app.reading.pose?.yaw, target: t.yaw) }
                    LightRow(light: app.reading.light)
                    Button { app.shoot() } label: {
                        ZStack {
                            Circle().stroke(.white.opacity(0.4), lineWidth: 5)
                            Circle().trim(from: 0, to: app.hold).stroke(.green, style: .init(lineWidth: 5, lineCap: .round)).rotationEffect(.degrees(-90))
                            Circle().fill(.white).padding(8)
                        }
                        .frame(width: 76, height: 76)
                    }
                    .accessibilityLabel("지금 찍기")
                }
                .padding().frame(maxWidth: .infinity)
                .background(.ultraThinMaterial, in: .rect(cornerRadius: 20))
            }
            .padding()
        }
    }
}

/// 지금 각도와 목표 범위. 고개를 돌리는 방향과 바늘 방향이 같게(본인 오른쪽 = 화면 오른쪽)
struct AngleGauge: View {
    let yaw: Double?, target: ClosedRange<Double>

    var body: some View {
        GeometryReader { g in
            let w = g.size.width
            let pos = { (y: Double) in w * (min(max(y, -45), 45) + 45) / 90 }
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                Capsule().fill(.green.opacity(0.7)).frame(width: pos(target.upperBound) - pos(target.lowerBound)).offset(x: pos(target.lowerBound))
                Rectangle().fill(.secondary).frame(width: 1).offset(x: w / 2)
                if let yaw { Circle().fill(.white).frame(width: 16).offset(x: pos(yaw) - 8) }
            }
        }
        .frame(height: 16)
    }
}

struct PhotoView: View {
    @Environment(AppModel.self) private var app
    @State private var showsOriginal = false

    /// 문제가 있으면 무엇이 문제인지, 다시 찍는 게 나으면 어떻게 찍을지
    private func note(_ r: LightReport) -> String {
        let side = r.excessEV > 0 ? "왼쪽" : "오른쪽"
        if r.shouldReshoot {
            return r.isUneven
                ? "옆빛이 너무 세서 보정으로 되살리기 어려워요. 몸을 본인 \(side)으로 돌려 빛을 정면에서 받고 다시 찍어 보세요."
                : "얼굴에 하얗게 날아간 부분이 많아요. 빛이 약한 곳에서 다시 찍어 보세요."
        }
        if r.isUneven { return "본인 \(side)에서 온 빛 때문에 생긴 반대쪽 그늘을 밝혔어요." }
        if r.isBacklit { return "뒤쪽이 얼굴보다 많이 밝아요. 빛을 마주 보고 찍으면 더 좋아요." }
        if r.exposure > 0 { return "어두운 얼굴을 밝혔어요." }
        if r.exposure < 0 { return "너무 밝은 얼굴을 조금 어둡게 했어요." }
        return "빛이 고르게 들어와서 보정하지 않아도 돼요."
    }

    var body: some View {
        @Bindable var app = app
        VStack(spacing: 14) {
            if let shown = showsOriginal ? app.photo?.previewImage(strength: 0) : app.photoPreview {
                Image(uiImage: shown).resizable().scaledToFit().clipShape(.rect(cornerRadius: 16))
                    .onLongPressGesture(minimumDuration: 60, perform: {}, onPressingChanged: { showsOriginal = $0 })
            }
            if let r = app.photo?.report {
                Text(note(r)).font(.subheadline).frame(maxWidth: .infinity, alignment: .leading)
                if r.needsCorrection {
                    HStack {
                        Text("조명 보정")
                        Slider(value: $app.strength, in: 0...1, step: 0.1)
                        Text("\(Int((app.strength * 100).rounded()))%").monospacedDigit().frame(width: 52, alignment: .trailing)
                    }
                    Text("사진을 누르고 있으면 원본이 보여요.").font(.footnote).foregroundStyle(.secondary)
                }
            }
            Button { Task { await app.savePhoto() } } label: {
                Text(app.saved ? "저장했어요" : app.isSaving ? "저장하는 중" : "사진에 저장").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).disabled(app.saved || app.isSaving)
            HStack {
                Button("다시 찍기") { app.startShooting() }
                Spacer()
                if app.photo?.report?.needsCorrection == true { lightroom; Spacer() }
                Button("결과로") { app.screen = .result }
            }
        }
        .controlSize(.large).padding(24)
        .onChange(of: app.strength) {
            app.saved = false
            app.lightroomFiles = nil
            Task { await app.renderPhoto() }
        }
        .onAppear { app.lightroomFiles = nil }
    }

    /// 앱 안의 보정으로 충분하면 쓰지 않아도 되는 선택 기능
    @ViewBuilder private var lightroom: some View {
        if let files = app.lightroomFiles {
            ShareLink("파일 보내기", items: files)
        } else {
            Menu("라이트룸") {
                Section("사진과 프리셋 파일을 만들어요. 한쪽만 밝히는 마스크는 모바일 라이트룸에서 유료예요.") {
                    Button("파일 만들기", systemImage: "square.and.arrow.up") { Task { await app.prepareLightroom() } }
                }
            }
        }
    }
}
