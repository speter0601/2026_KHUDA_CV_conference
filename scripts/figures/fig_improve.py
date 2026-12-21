exec(''.join(open('/tmp/figs/make_figs.py').readlines()[:20]))
R=json.load(open('/tmp/data/improve_explain.json')); lad=R['ladder']['y0']
fig,axs=plt.subplots(1,2,figsize=(16,6),gridspec_kw={'width_ratios':[1.2,1]})
ax=axs[0]
names=list(lad); lab=['자세만','+ 모양·외형 20개\n(지난번 14.9~15%)','+ 비선형 각도\n·화면상 반쪽 크기','+ 부위별 외형 24개','개념 30개만','전체\n(부위 외형 + 개념)']
r2=[lad[n]['r2']*100 for n in names]; rho=[lad[n]['spearman'] for n in names]
cols=[GRAY,GRAY,GRAY,AQUA,BLUE,BLUE]
ax.bar(range(6),r2,color=cols,width=0.62)
for i,(a,b) in enumerate(zip(r2,rho)): ax.text(i,a+0.8,f'{a:.1f}%\nρ {b:.2f}',ha='center',fontsize=9.5)
ax.set_xticks(range(6),lab,fontsize=9); ax.set_ylim(0,85); ax.set_ylabel('새 인물 교차검증 R² (%)')
ax.axhline(R['reliability']['single']*100,color=TXT2,ls=':',lw=1); ax.text(5.4,R['reliability']['single']*100+1,f'측정 신뢰도 상한 약 {R["reliability"]["single"]*100:.0f}%',ha='right',fontsize=8.5,color=TXT2)
ax.set_title('설명력 사다리 2차 (SCUT 얼굴만 반쪽 합성, 4,338명)',loc='left',fontsize=12)
ax.text(-0.3,70,'회색·초록 = 사진에서 직접 잰 특징\n파랑 = 점수 모델이 본 차이를 사람 말(개념)로 번역',fontsize=9,color=TXT2,va='top')
ax=axs[1]
cs=sorted(R['concept_spearman'].items(),key=lambda kv:-abs(kv[1]))[:12][::-1]
ax.barh(range(len(cs)),[v for _,v in cs],color=[LEFT if v>0 else RIGHT for _,v in cs],height=0.6)
for i,(k,v) in enumerate(cs): ax.text(v+(0.005 if v>0 else -0.005),i,f'{v:+.2f}',va='center',ha='left' if v>0 else 'right',fontsize=9)
ax.set_yticks(range(len(cs)),[k for k,_ in cs]); ax.axvline(0,color=TXT2,lw=1); ax.grid(axis='y',visible=False)
ax.set_xlim(-0.38,0.22); ax.set_xlabel('그 개념이 더 강한 반쪽일수록 점수 차 (Spearman)')
ax.set_title('어떤 반쪽이 불리한가: 개념별 단독 순위상관',loc='left',fontsize=12)
fig.suptitle('설명력 더 올리기: 부위별 외형 + 개념 특징',x=0.01,ha='left',fontweight='bold',fontsize=14)
fig.tight_layout()
save(fig,'22_explain_ladder2.png','10겹 교차검증(겹 = 다른 인물), RidgeCV. 개념 특징 = CLIP 문장("a photo of a round chubby face" 등) 방향에 반쪽 합성 임베딩 차를 투영한 값. 파랑 막대는 점수 모델 자체의 해석이라, 사람이 잰 특징(초록)과 구분해 보고.')
