import json, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import pearsonr, mannwhitneyu, kruskal, gaussian_kde
sys.path.insert(0,'/tmp/repo')
for f in ['/usr/share/fonts/truetype/nanum/NanumGothic.ttf','/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf']: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
  'axes.edgecolor':'#bbbbbb','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666','axes.grid':True,'grid.color':'#eeeeee','grid.linewidth':0.8,
  'axes.axisbelow':True,'figure.dpi':100,'savefig.dpi':200,'savefig.bbox':'tight','axes.titleweight':'bold','axes.titlesize':13})
BLUE,ORANGE,AQUA,GRAY,TXT,TXT2='#257de0','#f47230','#00b894','#9c9c9c','#191919','#666666'
LEFT,RIGHT=ORANGE,BLUE   # 왼얼=주황, 오얼=파랑 (데모와 동일)
OUT='/mnt/project-files/figures/'
import os; os.makedirs(OUT,exist_ok=True)
def save(fig,name,note=None):
    if note: fig.text(0.01,-0.02,note,fontsize=8.5,color=TXT2,ha='left',va='top',wrap=True)
    fig.savefig(OUT+name,facecolor='white'); plt.close(fig); print('saved',name)
G=np.load('/tmp/data/groups.npz')
stats={}

# ---------- 01 파이프라인 ----------
fig,ax=plt.subplots(figsize=(15,3.6)); ax.axis('off'); ax.set_xlim(0,13); ax.set_ylim(0,3.6)
steps=[('① 데이터','SCUT 5,500\nMEBeauty 2,458\nBIWI 24시퀀스 · K-Face 6명'),
       ('② 특징','MediaPipe 478점 3D\nyaw·pitch·roll\n비대칭 지수'),
       ('③ 점수 모델','정렬 크롭 → CLIP B/16\n→ Ridge\n원본·반전 평균'),
       ('④ 판정','같은 |yaw| 구간끼리\nD = 왼얼 평균\n  - 오얼 평균'),
       ('⑤ 검증','V1 각도 · V3 점수\nV5 조명\nRQ1·RQ2 예비'),
       ('⑥ 데모','웹캠 실시간\n"판정: 왼얼사 (+0.21)"')]
for i,(t,s) in enumerate(steps):
    x=0.15+i*2.15
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x,0.9),1.85,2.1,boxstyle='round,pad=0.02,rounding_size=0.12',fc='#f4f8fe' if i!=3 else '#fff3ec',ec=BLUE if i!=3 else ORANGE,lw=1.5))
    ax.text(x+0.925,2.6,t,ha='center',va='center',fontsize=13,fontweight='bold',color=TXT)
    ax.text(x+0.925,1.65,s,ha='center',va='center',fontsize=8.6,color=TXT2,linespacing=1.6)
    if i<5: ax.annotate('',xy=(x+2.15,1.95),xytext=(x+1.87,1.95),arrowprops=dict(arrowstyle='-|>',color=GRAY,lw=1.5))
ax.text(0.15,0.45,'모든 분할은 사람 단위(시험 인물은 학습에 없음) · 데이터 원본은 비공개(재배포 금지)',fontsize=9,color=TXT2)
ax.set_title('전체 파이프라인',loc='left')
save(fig,'01_pipeline.png')

# ---------- 02 데이터셋 구성 ----------
fig,axes=plt.subplots(1,2,figsize=(13,4.2),gridspec_kw={'width_ratios':[1.4,1]})
ds=['SCUT-FBP5500','MEBeauty','BIWI','K-Face 샘플']
em=G['eth_m']
eastasia=[4000,int((em=='asian').sum()),0,6*1800]; white=[1500,int((em=='caucasian').sum()),0,0]
other=[0,int(np.isin(em,['black','hispanic','indian','mideastern']).sum()),0,0]; unk=[0,0,15678,0]
ax=axes[0]; y=np.arange(4)[::-1]
cum=np.zeros(4)
for vals,lab,c in [(eastasia,'동아시아',BLUE),(white,'백인',ORANGE),(other,'흑인·히스패닉·인도·중동',AQUA),(unk,'표기 없음 (BIWI)','#d9d9d9')]:
    v=np.array(vals,float); ax.barh(y,v,left=cum,color=c,edgecolor='white',linewidth=2,height=0.6,label=lab); cum+=v
for yi,t in zip(y,cum): ax.text(t*1.01+80,yi,f'{int(t):,}장',va='center',fontsize=9.5,color=TXT)
ax.set_yticks(y,ds); ax.set_xlabel('이미지 수'); ax.set_title('데이터셋별 인종 구성',loc='left',pad=28); ax.legend(frameon=False,fontsize=9,loc='lower left',bbox_to_anchor=(0,1.0),ncol=4); ax.set_xlim(0,18500); ax.grid(axis='y',visible=False)
ax=axes[1]
roles=[('SCUT-FBP5500','점수 학습·검증','정면 · 평점 1~5 · 60명 평가'),('MEBeauty','점수 학습·교차검증','일상 사진 · 평점 1~10 · 다인종'),('BIWI','각도 검증(V1)·RQ 예비','같은 사람 연속 회전 · 자세 정답'),('K-Face 샘플','RQ1·조명 검증(V5)','한국인 · 카메라 20 × 조명 30')]
ax.axis('off'); ax.set_title('데이터셋별 역할',loc='left')
for i,(a,b,c) in enumerate(roles):
    yy=0.85-i*0.24; ax.text(0,yy,a,fontsize=11,fontweight='bold',color=TXT,transform=ax.transAxes); ax.text(0.42,yy,b,fontsize=10,color=BLUE,transform=ax.transAxes); ax.text(0.42,yy-0.08,c,fontsize=9,color=TXT2,transform=ax.transAxes)
save(fig,'02_datasets_composition.png','SCUT: 아시아 여 2,000 · 남 2,000, 백인 여 750 · 남 750. MEBeauty: 여 1,302 · 남 1,156. K-Face 샘플은 전체 K-Face(400명)의 미리보기 6명(사진 173×115).')

# ---------- 03 각도 분포 ----------
biwi=pd.read_csv('/tmp/biwi/eval_biwi.csv'); kf=pd.read_csv('/tmp/kf/kface_sides.csv')
fig,ax=plt.subplots(figsize=(9,4.4))
series=[('SCUT',np.abs(G['yaw_s']),BLUE),('MEBeauty',np.abs(G['yaw_m']),ORANGE),('BIWI (정답)',np.abs(biwi.gt_yaw.values),AQUA)]
for nm,v,c in series:
    v=np.sort(v); ax.plot(v,np.arange(1,len(v)+1)/len(v),color=c,lw=2)
    lx,ly={'SCUT':(1.5,0.93),'MEBeauty':(17,0.72),'BIWI (정답)':(42,0.62)}[nm]; ax.text(lx,ly,nm,color=TXT,fontsize=10.5,fontweight='bold')
ax.axvspan(7,35,color='#fff3ec',zorder=0); ax.text(21,0.05,'판정에 쓰는 구간 7–35°',ha='center',color=ORANGE,fontsize=9)
for cam,deg in [('K-Face C6/C8',12),('C5/C9',26)]: ax.axvline(deg,color=GRAY,lw=1,ls='--'); ax.text(deg+0.5,0.2,cam,fontsize=8.5,color=TXT2,rotation=90)
ax.set_xlim(0,70); ax.set_xlabel('|yaw| (도)'); ax.set_ylabel('누적 비율'); ax.set_title('데이터셋별 얼굴 각도 분포 (누적)',loc='left')
stats['yaw_frac_over15']={'SCUT':float((np.abs(G['yaw_s'])>15).mean()),'MEB':float((np.abs(G['yaw_m'])>15).mean())}
save(fig,'03_yaw_coverage.png',f"SCUT는 |yaw|>15°가 {stats['yaw_frac_over15']['SCUT']:.1%}, MEBeauty는 {stats['yaw_frac_over15']['MEB']:.0%} → 돌린 얼굴 점수는 MEBeauty 없이는 외삽. K-Face는 카메라가 고정 각도.")

# ---------- 04 그룹별 점수 분포 ----------
fig,axes=plt.subplots(1,2,figsize=(13,4.4),gridspec_kw={'width_ratios':[1,1.6]})
ys=G['ys']; es=G['eth_s']; ss=G['sex_s']
ax=axes[0]; groups=[('아시아\n여',(es=='asian')&(ss=='female')),('아시아\n남',(es=='asian')&(ss=='male')),('백인\n여',(es=='caucasian')&(ss=='female')),('백인\n남',(es=='caucasian')&(ss=='male'))]
bp=ax.boxplot([ys[m] for _,m in groups],widths=0.5,patch_artist=True,showfliers=False,medianprops=dict(color=TXT))
for p,c in zip(bp['boxes'],[BLUE,BLUE,ORANGE,ORANGE]): p.set_facecolor(c); p.set_alpha(0.35); p.set_edgecolor(c)
ax.set_xticks(range(1,5),[g for g,_ in groups]); ax.set_ylabel('평점 (1~5)')
p_e=mannwhitneyu(ys[es=='asian'],ys[es=='caucasian']).pvalue; p_s=mannwhitneyu(ys[ss=='female'],ys[ss=='male']).pvalue
ax.set_title('SCUT 평점: 인종·성별',loc='left'); ax.set_ylim(0.8,5.6); ax.text(0.02,0.97,f'아시아 {ys[es=="asian"].mean():.2f} vs 백인 {ys[es=="caucasian"].mean():.2f} (p={p_e:.1g})\n여 {ys[ss=="female"].mean():.2f} vs 남 {ys[ss=="male"].mean():.2f} (p={p_s:.1g})',transform=ax.transAxes,va='top',fontsize=9,color=TXT2)
ax=axes[1]; ym=G['ym']; em=G['eth_m']; order=['caucasian','asian','hispanic','mideastern','indian','black']; kor={'caucasian':'백인','asian':'아시아','hispanic':'히스패닉','mideastern':'중동','indian':'인도','black':'흑인'}
bp=ax.boxplot([ym[em==e] for e in order],widths=0.5,patch_artist=True,showfliers=False,medianprops=dict(color=TXT))
for p,e in zip(bp['boxes'],order): c={'asian':BLUE,'caucasian':ORANGE}.get(e,AQUA); p.set_facecolor(c); p.set_alpha(0.35); p.set_edgecolor(c)
ax.set_xticks(range(1,7),[f'{kor[e]}\n(n={int((em==e).sum())})' for e in order]); ax.set_ylabel('평점 (1~10)')
pk=kruskal(*[ym[em==e] for e in order]).pvalue
ax.set_title('MEBeauty 평점: 인종별',loc='left'); ax.set_ylim(2.3,9.9); ax.text(0.02,0.97,f'Kruskal-Wallis p = {pk:.1g}',transform=ax.transAxes,va='top',fontsize=9,color=TXT2)
stats['group_scores']={'scut_asian':float(ys[es=='asian'].mean()),'scut_cauc':float(ys[es=='caucasian'].mean()),'p_eth':float(p_e),'p_sex':float(p_s),'meb_kruskal_p':float(pk),**{f'meb_{e}':float(ym[em==e].mean()) for e in order}}
save(fig,'04_group_scores.png','평점 차이는 "얼굴의 차이"가 아니라 평가자 집단의 취향·문화가 섞인 값. 그래서 RQ는 같은 사람 안의 왼얼-오얼 차이(D)로만 묻고, 그룹 간 절대 점수 비교는 결론에 쓰지 않음.')

# ---------- 05 그룹별 모델 성능 ----------
def fisher_ci(r,n):
    z=np.arctanh(r); se=1/np.sqrt(n-3); return np.tanh(z-1.96*se),np.tanh(z+1.96*se)
rows=[]
ts=G['ts']; ps=G['ps']; tm=G['tm']; pm=G['pm']
for lab,m in [('SCUT 아시아',es=='asian'),('SCUT 백인',es=='caucasian'),('SCUT 여',ss=='female'),('SCUT 남',ss=='male')]:
    t=ts&m; r=pearsonr(ps[t],ys[t])[0]; rows.append((lab,r,*fisher_ci(r,t.sum()),t.sum(),'SCUT'))
sm=G['sex_m']
for e in order:
    t=tm&(em==e); r=pearsonr(pm[t],ym[t])[0]; rows.append((f'MEB {kor[e]}',r,*fisher_ci(r,t.sum()),t.sum(),'MEB'))
for lab,m in [('MEB 여',sm=='female'),('MEB 남',sm=='male')]:
    t=tm&m; r=pearsonr(pm[t],ym[t])[0]; rows.append((lab,r,*fisher_ci(r,t.sum()),t.sum(),'MEB'))
fig,ax=plt.subplots(figsize=(9,5.6)); yy=np.arange(len(rows))[::-1]
for y_,(lab,r,lo,hi,n,src) in zip(yy,rows):
    c=BLUE if src=='SCUT' else ORANGE; ax.plot([lo,hi],[y_,y_],color=c,lw=2,alpha=0.6); ax.plot(r,y_,'o',color=c,ms=8,mec='white',mew=2)
    ax.text(1.0,y_,f'{r:.2f}  (n={n})',va='center',fontsize=9,color=TXT)
ax.set_yticks(yy,[r[0] for r in rows]); ax.set_xlim(0.2,1.12); ax.set_xlabel('사람 평점과의 Pearson r (시험 인물, 95% CI)')
ax.set_title('그룹별 점수 모델 성능 (공정성 점검)',loc='left'); ax.grid(axis='y',visible=False)
stats['group_perf']={r[0]:[round(float(r[1]),3),int(r[4])] for r in rows}
save(fig,'05_group_model_perf.png','MEBeauty 흑인 얼굴에서 r이 가장 낮음(시험 29장이라 CI가 넓음). 학습 데이터에서 흑인 비율 12%. → 한계로 명시하고, 우리 연구 대상(한국인 셀카)은 SCUT 아시아·K-Face로 확인.')

# ---------- 06 V1 각도 ----------
b=biwi.dropna(subset=['yaw'])
fig,axes=plt.subplots(1,2,figsize=(12,4.6))
ax=axes[0]; ax.scatter(b.gt_yaw,b.yaw,s=8,color=BLUE,alpha=0.35,edgecolors='none'); ax.plot([-80,80],[-80,80],color=GRAY,lw=1,ls='--')
ax.set_xlabel('BIWI 정답 yaw (도)'); ax.set_ylabel('우리 측정 yaw (도)'); ax.set_title('V1: 각도 측정 vs 정답',loc='left')
mae=np.abs(b.yaw-b.gt_yaw).mean(); acc=((b.yaw>0)==(b.gt_yaw>0))[b.gt_yaw.abs()>=7].mean()
ax.text(0.03,0.97,f'yaw MAE {mae:.1f}° · 왼/오 방향 {acc:.1%}\n{len(b):,}장 (24 시퀀스)',transform=ax.transAxes,va='top',fontsize=10,color=TXT)
ax=axes[1]; bins=[0,15,30,45,90]; lab=['0–15°','15–30°','30–45°','45°+']; maes=[];det=[]
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(biwi.gt_yaw.abs()>=lo)&(biwi.gt_yaw.abs()<hi); s=biwi[m].dropna(subset=['yaw']); maes.append(np.abs(s.yaw-s.gt_yaw).mean()); det.append(biwi[m].yaw.notna().mean())
x=np.arange(4); ax.bar(x,maes,color=[BLUE,BLUE,BLUE,GRAY],width=0.6)
for xi,mv,dv in zip(x,maes,det): ax.text(xi,mv+0.1,f'{mv:.1f}°\n검출 {dv:.0%}',ha='center',fontsize=9,color=TXT)
ax.set_xticks(x,lab); ax.set_ylabel('yaw 평균 절대 오차 (도)'); ax.set_title('정답 각도 구간별 오차',loc='left'); ax.grid(axis='x',visible=False); ax.set_ylim(0,max(maes)*1.4)
save(fig,'06_v1_angle.png','45° 이상은 오차·미검출 증가 → 판정 구간을 7–35°로 제한한 근거.')

# ---------- 07 V3 점수 모델 비교 ----------
models=['B/32 · SCUT만\n(1차)','B/32 · SCUT+MEB','B/16 · SCUT+MEB\n(2차, 현재)','DINOv2-S · SCUT만']
vals={'SCUT 시험':[0.909,0.895,0.902,0.875],'MEBeauty 시험':[0.618,0.788,0.790,np.nan],'돌린 얼굴 (|yaw|>15°)':[0.606,0.736,0.774,np.nan]}
fig,ax=plt.subplots(figsize=(11,4.6)); x=np.arange(len(models)); w=0.26
for k,(nm,c) in enumerate(zip(vals,[BLUE,ORANGE,AQUA])):
    v=np.array(vals[nm]); ax.bar(x+(k-1)*w,np.nan_to_num(v),width=w-0.03,color=c,label=nm)
    for xi,vi in zip(x,v):
        if not np.isnan(vi): ax.text(xi+(k-1)*w,vi+0.01,f'{vi:.2f}',ha='center',fontsize=8.5,color=TXT)
ax.set_xticks(x,models); ax.set_ylim(0.5,1); ax.set_ylabel('사람 평점과의 Pearson r'); ax.legend(frameon=False,ncol=3,loc='upper right',fontsize=9)
ax.set_title('V3: 점수 모델 비교 (시험 인물은 학습에 없음)',loc='left'); ax.grid(axis='x',visible=False)
save(fig,'07_v3_models.png','DINOv2는 SCUT만으로 비교(백본 비교 실험, 11주차 DINO). 빈 칸은 해당 조합을 측정하지 않음.')

# ---------- 08 모양만으로 ----------
fig,ax=plt.subplots(figsize=(9,3.8))
labs=['기하 특징 7개\n+ Ridge','PointNet\n(점구름, 10주차)','정렬 좌표 1,404차원\n+ Ridge','사진 전체\nCLIP B/32']; v=[0.541,0.754,0.805,0.909]
ax.barh(np.arange(4)[::-1],v,color=[GRAY,AQUA,BLUE,ORANGE],height=0.55)
for yi,vi in zip(np.arange(4)[::-1],v): ax.text(vi+0.01,yi,f'{vi:.3f}',va='center',fontsize=10,color=TXT)
ax.set_yticks(np.arange(4)[::-1],labs); ax.set_xlim(0,1.05); ax.set_xlabel('SCUT 시험 Pearson r'); ax.grid(axis='y',visible=False)
ax.set_title('얼굴 "모양"만으로 점수를 얼마나 설명하나',loc='left')
save(fig,'08_shape_only.png','PointNet은 점 순서를 무시(순열 불변)해서, 번호마다 의미가 있는 얼굴 랜드마크에서는 좌표를 그대로 쓴 회귀보다 낮음.')

# ---------- 09 3D 비대칭 지도 ----------
from khuda_cv.face import CANONICAL, MIRROR
L=np.load('/tmp/data/scut_landmarks.npz'); P=L['P']; P=P[np.abs(P).sum((1,2))>0]
iod=np.linalg.norm(P[:,33]-P[:,263],axis=1)[:,None]
refl=P[:,MIRROR]*np.array([-1,1,1]); asym=(np.linalg.norm(P-refl,axis=2)/iod).mean(0)
fig=plt.figure(figsize=(12,5.2))
for k,(elev,azim,tt) in enumerate([(5,-90,'정면'),(5,-35,'비스듬히')]):
    ax=fig.add_subplot(1,2,k+1,projection="3d"); CN=CANONICAL
    sc=ax.scatter(CN[:,0],CN[:,2],CN[:,1],c=asym,cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b',['#cce3fd','#257de0','#0e3d7e']),s=14,depthshade=False)
    ax.view_init(elev=elev,azim=azim); ax.set_box_aspect((1,0.8,1.1)); ax.set_axis_off(); ax.set_title(tt,fontsize=11)
cb=fig.colorbar(sc,ax=fig.axes,shrink=0.6,pad=0.02); cb.set_label('좌우 짝 점 거리 / 양 눈 거리 (SCUT 5,500명 평균)')
fig.suptitle('3D 비대칭 지도: 얼굴 어디가 좌우로 다른가',x=0.02,ha='left',fontweight='bold',fontsize=13)
top=np.argsort(asym)[::-1][:20]; stats['asym_top_landmarks']=top.tolist()
save(fig,'09_3d_asymmetry_map.png','MediaPipe 캐노니컬 얼굴(468점) 위에 표시. 자세·크기는 Procrustes 정렬로 제거. 진할수록 좌우 차이가 큼.')

# ---------- 10 3D 각도–점수 곡면 (BIWI) ----------
fr=pd.concat([pd.read_csv('/tmp/biwi/sides_frames.csv'),pd.read_csv('/tmp/biwi2/sides_frames.csv')])
fr=fr[(fr.yaw.abs()<=45)&(fr.pitch.abs()<=30)].copy(); fr['sc']=fr.score-fr.groupby('person').score.transform('mean')
X=np.c_[np.ones(len(fr)),fr.yaw,fr.pitch,fr.yaw**2,fr.pitch**2,fr.yaw*fr.pitch]; beta=np.linalg.lstsq(X,fr.sc,rcond=None)[0]
gy,gp=np.meshgrid(np.linspace(-45,45,40),np.linspace(-30,30,30)); Z=beta[0]+beta[1]*gy+beta[2]*gp+beta[3]*gy**2+beta[4]*gp**2+beta[5]*gy*gp
fig=plt.figure(figsize=(11,6)); ax=fig.add_subplot(111,projection='3d')
ax.plot_surface(gy,gp,Z,cmap=matplotlib.colors.LinearSegmentedColormap.from_list('d',['#257de0','#efefef','#ec4647']),alpha=0.75,linewidth=0)
ax.scatter(fr.yaw,fr.pitch,fr.sc,s=4,color=TXT2,alpha=0.25,depthshade=False)
ax.set_xlabel('yaw (+ 왼얼)'); ax.set_ylabel('pitch (+ 위)'); ax.set_zlabel('점수 (사람 평균 대비)'); ax.view_init(elev=22,azim=-60)
ax.set_title('각도–점수 곡면 (BIWI 24 시퀀스, 2차 다항 적합)',loc='left')
stats['surface_beta']=beta.tolist()
save(fig,'10_3d_angle_score_surface.png','점 = 프레임, 면 = score ~ yaw + pitch + yaw² + pitch² + yaw·pitch 적합. 사람마다 평균을 빼서 "같은 사람 안에서 각도가 바꾸는 점수"만 봄. 조명이 고정된 한 방에서 찍은 데이터라 조명 효과가 섞일 수 있음.')

# ---------- 11 RQ1 사람별 D ----------
import statsmodels.formula.api as smf
k=kf.dropna(subset=['score_C5','score_C6','score_C8','score_C9','brightness','light_LR']); k=k[k.brightness>=40].copy()
k['D']=k[['score_C5','score_C6']].mean(1)-k[['score_C8','score_C9']].mean(1)
ols=smf.ols('D ~ light_LR + C(person) - 1',k).fit(); ci=ols.conf_int()
rows=[]
for p,g in k.groupby('person'):
    se=g.D.std(ddof=1)/np.sqrt(len(g)); rows.append((f'K-Face {p}',g.D.mean(),g.D.mean()-1.96*se,g.D.mean()+1.96*se,'raw'))
    kk=f'C(person)[{p}]'; rows.append((f'K-Face {p}',ols.params[kk],*ci.loc[kk],'adj'))
# BIWI
from khuda_cv.judge import SideJudge
for p,g in fr.assign(yaw=fr.yaw).groupby('person'):
    j=SideJudge(min_frames=10,autocorr=2)
    for _,r in g.iterrows(): j.add(r.yaw,r.pitch,r.score)
    R=j.result()
    if R['ready']:
        se=abs(R['diff']/R['z']) if R['z'] else 0; rows.append((f'BIWI {int(p):02d}',R['diff'],R['diff']-1.96*se,R['diff']+1.96*se,'biwi'))
fig,ax=plt.subplots(figsize=(10,8.5)); labs=[]; yv=0; yt=[]
for lab,d,lo,hi,kind in rows[::-1]:
    if kind=='raw': continue
    c=GRAY
    if lo>0 and d>=0.05: c=LEFT
    if hi<0 and d<=-0.05: c=RIGHT
    ax.plot([lo,hi],[yv,yv],color=c,lw=2); ax.plot(d,yv,'o',color=c,ms=7,mec='white',mew=1.5)
    yt.append((yv,lab+(' (조명 보정)' if kind=='adj' else ''))); yv+=1
ax.axvline(0,color=TXT2,lw=1); ax.axvspan(-0.05,0.05,color='#f2f2f2',zorder=0)
ax.set_yticks([a for a,_ in yt],[b for _,b in yt],fontsize=9); ax.set_xlabel('D = 왼얼 점수 - 오얼 점수 (95% CI)'); ax.grid(axis='y',visible=False)
from matplotlib.lines import Line2D
ax.legend([Line2D([],[],marker='o',color=c,lw=2,ms=7) for c in (LEFT,RIGHT,GRAY)],['왼얼사','오얼사','차이 거의 없음 (|D|<0.05 또는 CI가 0 포함)'],frameon=False,loc='lower left',bbox_to_anchor=(0,1.0),ncol=3,fontsize=9.5)
ax.axhline(sum(r[4]=='biwi' for r in rows)-0.5,color='#bbbbbb',lw=1)
ax.set_title('RQ1: 사람마다 왼얼/오얼 차이가 있나',loc='left',pad=30)
save(fig,'11_rq1_person_D.png','K-Face: 같은 사람·조명·표정에서 ±12°, ±26° 카메라 쌍 비교, 조명 좌우 지수로 보정. BIWI: 같은 |yaw| 구간끼리 비교(조명 보정 불가). 회색 띠 = 판정 최소 차이 0.05점.')

# ---------- 12 V5 조명 ----------
fig,axes=plt.subplots(2,3,figsize=(12,6.6),sharex=True,sharey=True)
for ax,(p,g) in zip(axes.ravel(),k.groupby('person')):
    ax.scatter(g.light_LR,g.D,s=18,color=BLUE,alpha=0.6,edgecolors='none')
    xx=np.linspace(k.light_LR.min(),k.light_LR.max(),10); ax.plot(xx,ols.params[f'C(person)[{p}]']+ols.params['light_LR']*xx,color=ORANGE,lw=2)
    ax.axhline(0,color=GRAY,lw=1); ax.axvline(0,color=GRAY,lw=1,ls=':')
    ax.set_title(f'{p}  (조명 0일 때 D {ols.params[f"C(person)[{p}]"]:+.2f})',fontsize=10,loc='left')
for ax in axes[1]: ax.set_xlabel('조명 좌우 지수 (+ = 본인 왼쪽이 밝음)')
for ax in axes[:,0]: ax.set_ylabel('D (왼얼 - 오얼)')
r_l,p_l=pearsonr(k.light_LR,k.D)
fig.suptitle(f'V5: 조명 방향이 판정을 바꾸나  —  전체 r = {r_l:.2f}, 조명 계수 {ols.params["light_LR"]:+.3f}',x=0.02,ha='left',fontweight='bold',fontsize=13)
stats['v5']={'r':float(r_l),'p':float(p_l),'coef':float(ols.params['light_LR']),'n':int(len(k)),'light_range':[float(k.light_LR.min()),float(k.light_LR.max())]}
save(fig,'12_v5_lighting.png','점 = 한 조명×표정 조건(K-Face 30 조명 중 너무 어두운 조명 제외). 주황 선 = D ~ 조명지수 + 사람 적합. 보이는 쪽 뺨이 밝으면 그쪽 점수가 오름 → 조명 통제 없이는 "얼사"를 말할 수 없음.')

exec(open('/tmp/figs/extra.py').read())
json.dump(stats,open(OUT+'stats.json','w'),ensure_ascii=False,indent=1); print(json.dumps(stats,ensure_ascii=False)[:1500])
