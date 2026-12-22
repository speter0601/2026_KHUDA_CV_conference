exec(''.join(open('/tmp/figs/make_figs.py').readlines()[:20]))
import statsmodels.formula.api as smf
sys.path.insert(0, '/tmp/repo')
from khuda_cv.halfface import FEATURES, FEATURE_KO
from khuda_cv.face import CANONICAL, MIRROR
R = json.load(open('/tmp/data/side_function.json'))
scut = pd.read_csv('/tmp/data/halfface_scut.csv'); scut = scut[scut.yaw.abs() <= 5]
k = pd.read_csv('/tmp/data/side_function.kface.csv')

# ---------- 16 반쪽 합성 방법 (얼굴 사진 없이 캐노니컬 메쉬로) ----------
C = CANONICAL[:, :2].copy()
fig, axs = plt.subplots(1, 3, figsize=(12, 4.6))
left = C[:, 0] > 0.3  # 캐노니컬 +x = 본인 왼쪽
right = C[:, 0] < -0.3
mirror = lambda P: P * np.array([-1, 1])
panels = [('원본 정면 사진', [(C, TXT2)]),
          ('왼쪽 반쪽 합성 (LL)', [(C[left], LEFT), (mirror(C[left]), '#f9b48f')]),
          ('오른쪽 반쪽 합성 (RR)', [(C[right], RIGHT), (mirror(C[right]), '#8fbcf0')])]
for ax, (t, pts) in zip(axs, panels):
    for P, col in pts:
        ax.scatter(P[:, 0], P[:, 1], s=5, color=col)
    ax.axvline(0, color=GRAY, ls='--', lw=1)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(t, fontsize=12)
axs[0].text(5, -10.8, '본인 왼쪽', color=LEFT, ha='center', fontsize=10)
axs[0].text(-5, -10.8, '본인 오른쪽', color=RIGHT, ha='center', fontsize=10)
fig.suptitle('반쪽 얼굴 합성: 정면 한 장 → 대칭 얼굴 2장  ·  D_half = 점수(LL) - 점수(RR)', x=0.02, ha='left', fontweight='bold', fontsize=13)
save(fig, '16_halfface_method.png', '얼굴 중심선(이마-코-턱 28점)에 직선을 맞춰 자르고 한쪽을 거울상으로 붙임. 같은 사람·조명·표정·사진 안의 비교라 각도·인물 차이가 없음. 정면 사진 1장에서 2장 → 데이터 증강.')

# ---------- 17 해석 가능한 함수: 표준화 계수 ----------
co = R['model']['coef']
order = sorted(FEATURES, key=lambda f: co[f][0])
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axs[0]
for i, f in enumerate(order):
    b, se, p = co[f]
    col = LEFT if (p < 0.05 and b > 0) else RIGHT if (p < 0.05 and b < 0) else GRAY
    ax.plot([b - 1.96 * se, b + 1.96 * se], [i, i], color=col, lw=2.2)
    ax.plot(b, i, 'o', color=col, ms=8, mec='white', mew=1.5)
    ax.text(0.062, i, f'p = {p:.0e}' if p < 0.001 else f'p = {p:.3f}', va='center', fontsize=9, color=TXT2)
ax.axvline(0, color=TXT2, lw=1)
ax.set_yticks(range(len(order)), [FEATURE_KO[f] for f in order])
ax.set_xlim(-0.05, 0.075); ax.grid(axis='y', visible=False)
ax.set_xlabel('왼쪽이 1 SD 더 클 때 D_half 변화 (점, 95% CI)')
cv = R['cv']
ax.set_title(f'모든 사람 공통 함수  (n = {R["n"]:,}, 교차검증 R² = {cv["r2_full"]:.3f})', loc='left', fontsize=12)
ax = axs[1]
het = R['heterogeneity']['eth']['per_group']
y = np.arange(len(order))
for off, (g, col, name) in zip((0.17, -0.17), [('asian', ORANGE, '동양인'), ('caucasian', BLUE, '서양인')]):
    b = np.array([het[g][f][0] for f in order]); se = np.array([het[g][f][1] for f in order])
    ax.errorbar(b, y + off, xerr=1.96 * se, fmt='o', color=col, ms=6, capsize=0, lw=1.6, label=f'{name} (n = {het[g]["n"]:,})')
ax.axvline(0, color=TXT2, lw=1); ax.set_yticks(y, ['' for _ in order]); ax.grid(axis='y', visible=False)
ax.set_xlabel('표준화 계수 (95% CI)')
pe = R['heterogeneity']['eth']['p']; ps = R['heterogeneity']['sex']['p']
ax.set_title(f'동양인 vs 서양인  (계수 차이 F 검정 p = {pe:.3f})', loc='left', fontsize=12)
ax.legend(frameon=False, fontsize=9.5, loc='lower right')
fig.suptitle('왜 한쪽이 더 잘 나오나: 좌우 차이 특징 → 반쪽 점수 차', x=0.01, ha='left', fontweight='bold', fontsize=14)
fig.tight_layout()
save(fig, '17_side_function.png', f'SCUT |yaw| ≤ 5° 정면 사진. 주황 = 왼쪽이 크면 왼쪽이 유리(유의), 파랑 = 반대. 통제: yaw·pitch·roll. 성별 간 계수 차이 p = {ps:.4f}. 모양·밝기 특징 11개로 설명되는 비율은 약 4%: 나머지는 랜드마크로 못 잡는 피부·머리카락 등 (그래프 18).')

json.dump({}, open('/tmp/figs/.ok', 'w'))

# ---------- 18 부위별 기여 ----------
rg = pd.read_csv('/tmp/data/halfface_regions.csv')
REG = ['eyes_brows', 'nose', 'mouth', 'skin_contour', 'hair_background']
RKO = {'eyes_brows': '눈·눈썹', 'nose': '코', 'mouth': '입', 'skin_contour': '얼굴 피부·윤곽', 'hair_background': '머리카락·배경'}
varD = rg.D_half.var()
share = {r: rg[f'c_{r}'].cov(rg.D_half) / varD for r in REG}
mabs = {r: rg[f'c_{r}'].abs().mean() for r in REG}
rel = float(np.corrcoef(rg.D_shift_m2, rg.D_shift_p2)[0, 1])
sumr = float(np.corrcoef(rg[[f'c_{r}' for r in REG]].sum(1), rg.D_half)[0, 1])
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
o = sorted(REG, key=lambda r: share[r])
ax = axs[0]
ax.barh(range(5), [share[r] * 100 for r in o], color=[GRAY if r == 'hair_background' else AQUA for r in o], height=0.6)
for i, r in enumerate(o):
    ax.text(share[r] * 100 + 0.8, i, f'{share[r]*100:.0f}%', va='center', fontsize=10, color=TXT)
ax.set_yticks(range(5), [RKO[r] for r in o]); ax.grid(axis='y', visible=False)
ax.set_xlabel('D_half 분산 중 이 부위가 설명하는 몫 (%)')
ax.set_title('반쪽 점수 차는 어디서 오나', loc='left', fontsize=12)
ax = axs[1]
ax.barh(range(5), [mabs[r] for r in o], color=[GRAY if r == 'hair_background' else AQUA for r in o], height=0.6)
ax.set_yticks(range(5), [RKO[r] for r in o]); ax.grid(axis='y', visible=False)
ax.set_xlabel('부위 하나를 바꿨을 때 평균 점수 변화 |Δ| (점)')
ax.set_title(f'부위 기여 크기  (신뢰도: 중심선 ±2px 흔들어도 r = {rel:.2f})', loc='left', fontsize=12)
fig.tight_layout()
save(fig, '18_region_attribution.png', f'SCUT 정면 {len(rg)}명 무작위. RR 합성에서 한 부위만 LL로 바꾼 점수 변화와 그 반대의 평균(간이 Shapley). 부위 기여 합과 D_half 상관 r = {sumr:.2f}. 회색 = 얼굴이 아닌 부분(통제 대상).')
json.dump({'share': share, 'mean_abs': mabs, 'reliability_r': rel, 'sum_r': sumr, 'n': len(rg)}, open('/tmp/data/regions_summary.json', 'w'), ensure_ascii=False, indent=1)

# ---------- 19 K-Face 검증 ----------
kv = R['kface']
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
ax = axs[0]
pal = ['#257de0', '#f47230', '#00b894', '#8e5bd6', '#d1a10f', '#666666']
for (p, g), col in zip(k.groupby('person'), pal):
    ax.scatter(g.D_half, g.D_turn, s=14, color=col, alpha=0.55, edgecolors='none')
    b = np.polyfit(g.D_half, g.D_turn, 1); xs = np.linspace(g.D_half.quantile(.05), g.D_half.quantile(.95), 10)
    ax.plot(xs, np.polyval(b, xs), color=col, lw=2, label=f'{p}  r = {kv["within_person_r"][p]:.2f}')
ax.axhline(0, color=GRAY, lw=1); ax.axvline(0, color=GRAY, lw=1)
ax.set_xlabel('정면 사진 반쪽 합성 차 D_half'); ax.set_ylabel('실제로 돌려 찍은 차 D_turn (±12°, ±26° 평균)')
ax.set_title('정면 한 장으로 "돌렸을 때 어느 쪽이 나은지" 예측', loc='left', fontsize=12)
ax.legend(frameon=False, fontsize=8.5, loc='upper left', title='사람별 (조명·표정 바뀔 때)', title_fontsize=8.5)
ax = axs[1]
items = [('D_half\n(정면 반쪽 합성)', kv['D_turn_on_D_half_ctrl_light_person']),
         ('모양 함수 f_geo\n(SCUT에서 학습, 밝기 제외)', kv['D_turn_on_f_geo_ctrl_light_person'])]
txt = []
for i, (n, (b, p)) in enumerate(items):
    txt.append(f'{n.split(chr(10))[0]}: 계수 {b:+.2f}, p = {p:.1e}')
ax.axis('off')
lines = ['조명 좌우 지수 + 사람을 통제한 뒤에도 남는 예측력 (회귀 D_turn ~ x + 조명 + 사람)', '',
         *txt, '',
         f'조명만의 상관: r = {kv["r_light_LR_D_turn"][0]:.2f} (조명은 여전히 가장 큰 변인)',
         f'정면 합성 D_half와 조명 상관: r = {kv["r_light_LR_D_half"][0]:.2f}',
         '',
         f'비대칭 × 각도 상호작용 (혼합효과, 사람 무선효과):',
         f'  f_geo × |yaw| 계수 {kv["mixed_f_geo"]["f_geo:yaw_s"][0]:+.2f}, p = {kv["mixed_f_geo"]["f_geo:yaw_s"][1]:.2f}  → 방향은 맞지만 6명으로는 미확정',
         '',
         '사람 간 비교(6명 평균)는 표본이 너무 작아 결론 불가.']
ax.text(0, 0.95, '\n'.join(lines), va='top', fontsize=10.5, color=TXT, linespacing=1.6)
fig.suptitle('검증: SCUT에서 배운 "왜"가 한국인 실제 각도 사진에서도 맞나 (K-Face 6명, 337 조건)', x=0.01, ha='left', fontweight='bold', fontsize=13)
fig.tight_layout()
save(fig, '19_kface_validation.png', '같은 사람 안에서 조명·표정이 바뀌면 D_half와 D_turn이 함께 움직임(6명 모두 양의 상관). 어두운 조명(얼굴 밝기 < 40) 제외.')
