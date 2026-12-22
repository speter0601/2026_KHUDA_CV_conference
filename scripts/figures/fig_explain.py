exec(''.join(open('/tmp/figs/make_figs.py').readlines()[:20]))
import statsmodels.api as sm
from sklearn.linear_model import Ridge, RidgeCV
E=json.load(open('/tmp/data/explain_compare.json'))
df=pd.read_csv('/tmp/data/halfface_scut.csv').merge(pd.read_csv('/tmp/data/halfface_appearance.csv'),on='name'); df=df[df.yaw.abs()<=5].reset_index(drop=True)
RF=np.load('/tmp/data/rich_feats.npz',allow_pickle=True); assert (RF['names']==df.name.values).all()
X=RF['X']; G=RF['G']
rich={'D_half':{'468점 좌우 차이 (Ridge)':0.052,'픽셀 좌우 차이 지도 (Ridge)':0.061,'468점 + 픽셀':0.081},'D_face':{'468점 좌우 차이 (Ridge)':0.141,'픽셀 좌우 차이 지도 (Ridge)':0.180,'468점 + 픽셀':0.194}}
# yaw 효과
m=sm.OLS(df.D_face,sm.add_constant(df[['yaw','pitch','roll']])).fit(); yb=m.params['yaw']; yp=m.pvalues['yaw']
m2=sm.OLS(df.D_half,sm.add_constant(df[['yaw','pitch','roll']])).fit()
fig,axs=plt.subplots(1,2,figsize=(16,5.6),gridspec_kw={'width_ratios':[1.5,1]})
ax=axs[0]
labels=['자세(yaw·pitch·roll)만','모양 11개 (기존 함수)','모양 + 외형 10개','468점 좌우 차이','픽셀 좌우 차이 지도','468점 + 픽셀']
vals={'D_half':[E['cv_r2']['D_half']['자세 통제만'],E['cv_r2']['D_half']['모양 + 밝기 (기존)'],E['cv_r2']['D_half']['모양 + 외형 (선형)'],*rich['D_half'].values()],
      'D_face':[E['cv_r2']['D_face']['자세 통제만'],E['cv_r2']['D_face']['모양 + 밝기 (기존)'],E['cv_r2']['D_face']['모양 + 외형 (선형)'],*rich['D_face'].values()]}
y=np.arange(len(labels))[::-1]
ax.barh(y+0.2,np.array(vals['D_half'])*100,height=0.38,color=GRAY,label='머리카락·배경 포함 (D_half)')
ax.barh(y-0.2,np.array(vals['D_face'])*100,height=0.38,color=AQUA,label='얼굴만 (D_face, 윤곽 밖 가림)')
for yy,a,b in zip(y,vals['D_half'],vals['D_face']):
    ax.text(a*100+0.3,yy+0.2,f'{a*100:.1f}%',va='center',fontsize=9,color=TXT2); ax.text(b*100+0.3,yy-0.2,f'{b*100:.1f}%',va='center',fontsize=9.5,color=TXT,fontweight='bold')
ax.set_yticks(y,labels); ax.grid(axis='y',visible=False); ax.set_xlim(0,24)
ax.set_xlabel('교차검증 R² (%)  · 측정 신뢰도 상한 약 76~89%')
ax.legend(frameon=False,loc='upper right',fontsize=9.5)
ax.set_title('설명력 사다리: 무엇을 넣을수록 얼마나 오르나',loc='left',fontsize=12)
# 픽셀 계수 지도 (L 채널)
ax=axs[1]
Xs=(X-X.mean(0))/(X.std(0)+1e-9); C=df[['yaw','pitch','roll']].values; Cs=(C-C.mean(0))/C.std(0)
alpha=RidgeCV(alphas=np.logspace(-1,5,13)).fit(np.c_[Xs,Cs],df.D_face).alpha_
w=Ridge(alpha=alpha).fit(np.c_[Xs,Cs],df.D_face).coef_[:X.shape[1]].reshape(16,16,3)
Lmap=w[:,:,0]
Lmap[:, :8]=np.nan  # 합성 차이는 좌우 대칭이라 본인 왼쪽(화면 오른쪽) 절반만 표시
v=np.nanmax(np.abs(Lmap))
im=ax.imshow(Lmap,cmap='RdBu_r',vmin=-v,vmax=v)
ax.set_xticks([]); ax.set_yticks([]); ax.set_title('어디가 밝으면 유리한가 (밝기 계수 지도)',loc='left',fontsize=12)
ax.text(3.5,7.5,'(대칭이라\n한쪽만 표시)',ha='center',va='center',fontsize=9,color=TXT2)
cb=fig.colorbar(im,ax=ax,fraction=0.04); cb.set_label('빨강 = 그쪽 반쪽이 밝을수록 유리')
fig.suptitle('왜 한쪽이 더 잘 나오나: 설명력 올리기 (SCUT 정면 4,338명)',x=0.01,ha='left',fontweight='bold',fontsize=14)
fig.tight_layout()
save(fig,'20_explain_ladder.png',f'머리카락·배경을 가리면 설명 가능한 몫이 크게 오름(D_half와 D_face 상관 r = {E["r_D_half_D_face"]:.2f}). 얼굴만일 때 5° 이내 작은 yaw만으로 12%: yaw 1°당 {yb:+.3f}점(p = {yp:.0e}), 카메라 쪽으로 돌아 넓게 찍힌 반쪽이 불리(좁아 보이는 쪽 유리). 픽셀 지도는 224px 정렬 크롭을 16×16으로 줄인 Lab 좌우 차이.')
json.dump({'yaw_coef_D_face':[float(yb),float(yp)],'yaw_coef_D_half':[float(m2.params['yaw']),float(m2.pvalues['yaw'])],'rich_cv_r2':rich,'pixel_alpha':float(alpha)},open('/tmp/data/explain_extra.json','w'),ensure_ascii=False,indent=1)
print(yb,yp,m2.params['yaw'],m2.pvalues['yaw'])
