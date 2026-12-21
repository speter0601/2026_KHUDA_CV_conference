exec(''.join(open('/tmp/figs/make_figs.py').readlines()[:20]))
import statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
R=json.load(open('/tmp/data/two_stage.json')); L=pd.read_csv('/tmp/data/two_stage.kface_long.csv')
h=R['stage1']['heldout']; s2=R['stage2']
fig,axs=plt.subplots(1,3,figsize=(17,5.4),gridspec_kw={'width_ratios':[1,1.15,1]})
ax=axs[0]
labs=['각도 g만','얼굴 고유 f\n(각도 뺀 차이와)','g + f']
vals=[h['spearman_g_only'],h['spearman_f_vs_D_minus_g'],h['spearman_full']]
ax.bar(range(3),vals,color=[GRAY,AQUA,BLUE],width=0.6)
for i,v in enumerate(vals): ax.text(i,v+0.01,f'{v:.2f}',ha='center',fontsize=10.5)
ax.set_xticks(range(3),labs); ax.set_ylim(0,0.45); ax.set_ylabel('새 인물 Spearman 순위상관')
e=h['spearman_f_by_eth']
ax.set_title(f'1단계 SCUT 정면 반쪽 합성 (n = {R["stage1"]["n"]:,})',loc='left',fontsize=12)
ax.text(1,vals[1]+0.06,f'동양 {e["asian"]:.2f} · 서양 {e["caucasian"]:.2f}',ha='center',fontsize=9,color=TXT2)
ax=axs[1]
loo=s2['leave_one_person_out']; names=list(loo)
x=np.arange(len(names)); w=0.36
pv=[loo[n]['spearman_pooled'] for n in names]; wv=[loo[n]['spearman_within_mean'] for n in names]
ax.bar(x-w/2,pv,w,color=GRAY,label='전체 합침'); ax.bar(x+w/2,wv,w,color=AQUA,label='사람 안 평균')
for i in range(len(names)):
    ax.text(x[i]-w/2,pv[i]+0.01,f'{pv[i]:.2f}',ha='center',fontsize=9.5); ax.text(x[i]+w/2,wv[i]+0.01,f'{wv[i]:.2f}',ha='center',fontsize=9.5)
ax.set_xticks(x,[n.replace(' (전체)','') for n in names]); ax.set_ylim(0,0.5); ax.legend(frameon=False,fontsize=9.5,loc='upper left')
mp=s2['mixed']['f + 조명']['params']['fz']
ax.set_title(f'2단계 K-Face 실제 각도, 사람 하나씩 빼고 예측',loc='left',fontsize=12)
ax.set_ylabel('새 인물 Spearman 순위상관')
ax.text(0.98,0.97,f'f 계수 +{mp[0]:.3f}/SD, p = {mp[1]:.1e}\n(조명·각도·사람 통제 후)',transform=ax.transAxes,ha='right',va='top',fontsize=9.5,color=TXT)
ax=axs[2]
m=smf.mixedlm('D ~ fz + theta + light_LR',L,groups=L.person,re_formula='~theta').fit(reml=False)
re=m.random_effects; th=m.fe_params['theta']
pp=sorted(re); sl=[th+re[p]['theta'] for p in pp]; ic=[m.fe_params['Intercept']+re[p]['Group'] for p in pp]
for p,a,b in zip(pp,ic,sl):
    xs=np.array([12,26]); ax.plot(xs,a+b*xs/26,'-o',lw=2,ms=6,label=p)
ax.axhline(0,color=GRAY,lw=1); ax.set_xticks([12,26],['12°','26°']); ax.set_xlabel('|yaw|')
ax.set_ylabel('예측 D (f = 0, 조명 0일 때)'); ax.legend(frameon=False,fontsize=8.5,ncol=2)
lr=s2['lrt_random_slope']
ax.set_title(f'사람마다 각도 반응이 다름 (LRT p = {lr["p"]:.3f})',loc='left',fontsize=12)
fig.suptitle('2단계 얼사 채점 함수:  D = g(각도) + f(얼굴 좌우 차이) + 조명 + 사람별 각도 반응',x=0.01,ha='left',fontweight='bold',fontsize=14)
fig.tight_layout()
fi=s2['mixed']['f×각도 + 조명 (전체)']['params']['fz:theta']
save(fig,'21_two_stage_function.png',f'1단계: SCUT 10겹 교차검증(겹 = 다른 인물). g = yaw 1°당 {R["stage1"]["g"]["yaw"][0]:+.3f}점. 2단계: K-Face 6명 × 조명 × 표정 × 12°/26°, 혼합효과(사람별 절편·각도 기울기). f×각도 상호작용 {fi[0]:+.3f}, p = {fi[1]:.2f} → 6명으로는 미확인. 사람 평균끼리 순위(6명)는 맞지 않음: 사람 간 비교는 표본 부족.')
