exec(''.join(open('/tmp/figs/make_figs.py').readlines()[:20]))
R=json.load(open('/tmp/data/halfonly_summary.json')); S,K,T=R['scut'],R['kface'],R['tests']
C={'chimera':BLUE,'raw':GRAY,'aligned':AQUA}
LAB={'chimera':'반쪽 합성\n(지금 방식)','raw':'반쪽만\n(그대로)','aligned':'반쪽만\n(같은 방향 정렬)'}
fig,axs=plt.subplots(1,3,figsize=(18,6))
# (1) 입력별 점수 수준과 사람 평점 상관
ax=axs[0]; dist=S['distribution']; keys=['full_face','chimera','half_only']
lab=['온전한 얼굴\n(학습 때 입력)','반쪽 합성','반쪽만']; col=[TXT2,BLUE,GRAY]
for i,k in enumerate(keys):
    ax.bar(i,dist[k]['mean'],color=col[i],width=0.55); ax.errorbar(i,dist[k]['mean'],yerr=dist[k]['sd'],color=TXT,capsize=4,lw=1)
    ax.text(i,dist[k]['mean']+dist[k]['sd']+0.06,f"평균 {dist[k]['mean']:.2f}\n사람 평점 r {dist[k]['r_human']:.2f}",ha='center',fontsize=9.5)
ax.set_xticks(range(3),lab); ax.set_ylim(0,4.8); ax.set_ylabel('점수 모델 점수 (1~5, 막대 = 평균, 선 = SD)')
ax.set_title('① 입력이 학습 때와 얼마나 다른가 (SCUT 800명)',loc='left',fontsize=12)
t=T['r_human_half_minus_chimera']
ax.text(0.02,0.97,f"사람 평점 상관: 반쪽만이 합성보다 {t['diff']:+.2f}\n(95% CI {t['ci95'][0]:+.2f} ~ {t['ci95'][1]:+.2f}, p<0.001)",transform=ax.transAxes,va='top',fontsize=9,color=TXT2)
# (2) 신뢰도
ax=axs[1]; ms=['chimera','raw','aligned']
rel=[S['chimera']['reliability'],S['raw']['reliability'],S['aligned']['reliability']]
ax.bar(range(3),rel,color=[C[m] for m in ms],width=0.55)
for i,v in enumerate(rel): ax.text(i,v+0.015,f'{v:.2f}',ha='center',fontsize=11)
ax.set_xticks(range(3),[LAB[m] for m in ms]); ax.set_ylim(0,1); ax.set_ylabel('중심선 ±2px 흔들어도 왼·오 차이가 유지되는 정도 (r)')
ax.set_title('② 신뢰도: 같은 사진을 조금 다르게 잘라도 같은 답?',loc='left',fontsize=12)
a,b=T['reliability_raw_minus_chimera'],T['reliability_aligned_minus_chimera']
ax.text(0.02,0.97,f"합성 대비  그대로 {a['diff']:+.2f}, 정렬 {b['diff']:+.2f}  (둘 다 p<0.001)",transform=ax.transAxes,va='top',fontsize=9,color=TXT2)
# (3) K-Face 타당도
ax=axs[2]; x=np.arange(3); w=0.36
raw=[K[m]['within_person_r_mean'] for m in ms]; par=[K[m]['partial_r_ctrl'] for m in ms]
ax.bar(x-w/2,raw,w,color=[C[m] for m in ms],alpha=0.35,label='조명 통제 안 함 (사람 안 상관 평균)')
ax.bar(x+w/2,par,w,color=[C[m] for m in ms],label='조명·사람 통제 후 (부분 상관)')
for i in range(3):
    ax.text(x[i]-w/2,raw[i]+(0.01 if raw[i]>=0 else -0.01),f'{raw[i]:+.2f}',ha='center',va='bottom' if raw[i]>=0 else 'top',fontsize=9,color=TXT2)
    ax.text(x[i]+w/2,par[i]+(0.01 if par[i]>=0 else -0.01),f'{par[i]:+.2f}',ha='center',va='bottom' if par[i]>=0 else 'top',fontsize=10)
ax.axhline(0,color=TXT2,lw=1); ax.set_xticks(x,[LAB[m] for m in ms]); ax.set_ylim(-0.2,0.25)
ax.set_ylabel('정면 1장으로 만든 차이 ↔ 실제로 돌려 찍은 차이 (r)'); ax.legend(loc='lower left',fontsize=9,frameon=False)
p1,p2=T['kface_partial_r_raw_minus_chimera'],T['kface_partial_r_aligned_minus_chimera']
ax.set_title(f"③ 타당도: 실제 돌려 찍은 결과를 맞히나 (K-Face {K['n']}조건)",loc='left',fontsize=12)
ax.text(0.02,0.97,f"조명 통제 후 합성 대비  그대로 {p1['diff']:+.2f} (p={p1['p_two_sided']:.3f}), 정렬 {p2['diff']:+.2f} (p={p2['p_two_sided']:.3f})\n반쪽만은 조명과 같이 움직임 (조명 r +{K['aligned']['r_light']:.2f})",transform=ax.transAxes,va='top',fontsize=9,color=TXT2)
fig.suptitle('데이터 증강: 반쪽만 넣기 vs 반쪽 합성, 점수 관점 비교',x=0.01,ha='left',fontweight='bold',fontsize=14)
fig.tight_layout()
save(fig,'23_halfonly_vs_chimera.png','반쪽만 = 중심선 반대쪽과 얼굴 밖을 회색으로 덮은 입력. 정렬 = 오른쪽 반쪽을 좌우반전해 화면의 같은 자리에 둠(점수 모델의 화면 위치 편향 제거). 신뢰도·사람 평점 차는 부트스트랩, K-Face는 사람 안에서 조건을 다시 뽑는 부트스트랩. 점수 모델은 온전한 얼굴로 학습됨.')
