exec(''.join(open('/tmp/figs/make_figs.py').readlines()[:20]))
O=json.load(open('/tmp/data/halfonly_summary.json')); N=json.load(open('/tmp/data/half_heads_summary.json'))
C_H,C_C=AQUA,BLUE
fig,axs=plt.subplots(1,3,figsize=(18,6))
def pair(ax,before,after,ylab,title,ylim,note):
    x=np.arange(2); w=0.36
    ax.bar(x-w/2,[before[0],after[0]],w,color=C_H,label='반쪽만')
    ax.bar(x+w/2,[before[1],after[1]],w,color=C_C,label='반쪽 합성')
    for i,(h,c) in enumerate([(before[0],before[1]),(after[0],after[1])]):
        ax.text(i-w/2,h+0.01,f'{h:.2f}',ha='center',fontsize=10.5); ax.text(i+w/2,c+0.01,f'{c:.2f}',ha='center',fontsize=10.5)
        ax.text(i,max(h,c)+0.07,f'차 {h-c:+.2f}',ha='center',fontsize=10,color=TXT2)
    ax.set_xticks(x,['지난번\n(온전한 얼굴로 학습한 모델)','이번\n(입력 종류별로 다시 학습)'])
    ax.set_ylim(*ylim); ax.set_ylabel(ylab); ax.set_title(title,loc='left',fontsize=12); ax.legend(loc='upper right',frameon=False,fontsize=9.5,ncol=2,bbox_to_anchor=(1,0.9))
    ax.text(0.02,0.97,note,transform=ax.transAxes,va='top',fontsize=9,color=TXT2)
t=N['test_r_human_half_minus_chimera']
pair(axs[0],(O['scut']['distribution']['half_only']['r_human'],O['scut']['distribution']['chimera']['r_human']),
     (N['test_r_human']['half'],N['test_r_human']['chimera']),'사람 평점과의 상관 (r)','① 점수가 사람 평점을 따라가나',(0,1.22),
     f"이번 차 95% CI {t['ci95'][0]:+.3f} ~ {t['ci95'][1]:+.3f} (유의하지만 작음)\n지난번 SCUT 800명, 이번 시험 인물 {N['n_test']:,}명")
t=N['reliability_half_minus_chimera']
pair(axs[1],(O['scut']['aligned']['reliability'],O['scut']['chimera']['reliability']),
     (N['reliability']['half'],N['reliability']['chimera']),'중심선 ±2px 흔들어도 왼·오 차이 유지 (r)','② 신뢰도',(0,1.22),
     f"이번 차 95% CI {t['ci95'][0]:+.2f} ~ {t['ci95'][1]:+.2f}, p = {t['p_two_sided']:.2f} (유의하지 않음)\n3번 흔들어 평균하면 반쪽만 {N['reliability_avg3']['half']:.2f} · 합성 {N['reliability_avg3']['chimera']:.2f}")
ax=axs[2]; K=N['kface']
lab=['온전한 얼굴 모델\n(지난번 방식)','입력별 재학습\n(이번)']
h=[K['D_half_fullhead']['partial_r'],K['D_half']['partial_r']]; c=[K['D_chimera_fullhead']['partial_r'],K['D_chimera']['partial_r']]
x=np.arange(2); w=0.36
ax.bar(x-w/2,h,w,color=C_H,label='반쪽만'); ax.bar(x+w/2,c,w,color=C_C,label='반쪽 합성')
for i in range(2):
    for xx,v in [(i-w/2,h[i]),(i+w/2,c[i])]: ax.text(xx,v+(0.008 if v>=0 else -0.008),f'{v:+.2f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=10.5)
ax.axhline(0,color=TXT2,lw=1); ax.set_xticks(x,lab); ax.set_ylim(-0.2,0.25); ax.legend(loc='upper left',frameon=False,fontsize=9.5,bbox_to_anchor=(0,0.86))
ax.set_ylabel('정면 1장 차이 ↔ 실제로 돌려 찍은 차이 (부분 r)')
p=N['kface_partial_r_half_minus_chimera']
ax.set_title(f"③ 실제 돌려 찍은 결과 (K-Face 1명 × 착용 6조건, {N['kface_n']}조건)",loc='left',fontsize=12)
ax.text(0.02,0.97,f"조명·착용 통제 후. 재학습 기준 차 {p['diff']:+.2f} (p = {p['p_two_sided']:.3f})\n사람이 1명뿐이라 약한 근거 → K-Face 전체로 다시 확인",transform=ax.transAxes,va='top',fontsize=9,color=TXT2)
fig.suptitle('공정 비교: 입력 종류마다 점수 모델을 다시 학습하면 반쪽만 vs 반쪽 합성',x=0.01,ha='left',fontweight='bold',fontsize=14)
fig.tight_layout()
save(fig,'24_halfonly_retrained.png','같은 CLIP 특징 위에 입력 종류별 Ridge 헤드를 SCUT 공식 60/40 분할로 학습(머리카락·배경은 모두 회색). 반쪽만 = 왼쪽 반쪽과 좌우반전한 오른쪽 반쪽을 각각 같은 평점으로 학습. 부트스트랩 검정. ①② 지난번 값은 그래프 23(SCUT+MEBeauty 모델, 800명).')
