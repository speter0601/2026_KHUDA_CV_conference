exec(''.join(open('/tmp/figs/make_figs.py').readlines()[:20]))
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
src=open('/tmp/figs/extra.py').read(); exec(src.split('# ---------- 14')[0])
d=pd.DataFrame(dict(a=G['asym_s']*100,e=G['eth_s'],s=G['sex_s'],y=G['ys'],yaw=np.abs(G['yaw_s'])))
m=smf.ols('a~yaw+I(yaw**2)',d).fit(); d['r']=m.resid
ECOL={'asian':ORANGE,'caucasian':BLUE}; ENAME={'asian':'동양인','caucasian':'서양인'}
fig,axs=plt.subplots(1,3,figsize=(16,4.8),gridspec_kw={'width_ratios':[1.2,1,1.1]})
ax=axs[0]
for g in ['caucasian','asian']:
    k=d.e==g; ax.scatter(d.yaw[k],d.a[k],s=6,alpha=0.35,color=ECOL[g],label=f'{ENAME[g]} (|yaw| 중앙값 {d.yaw[k].median():.1f}°)',edgecolors='none')
xs=np.linspace(0,d.yaw.quantile(.995),50); ax.plot(xs,m.params['Intercept']+m.params['yaw']*xs+m.params['I(yaw ** 2)']*xs**2,color=TXT,lw=2)
rho=spearmanr(d.a,d.yaw)[0]
ax.set_xlim(0,d.yaw.quantile(.995)); ax.set_ylim(0,d.a.quantile(.995))
ax.set_xlabel('|yaw| (°)'); ax.set_ylabel('비대칭 지수 (×100)'); ax.set_title(f'① 비대칭 지수는 각도에 오염됨 (ρ = {rho:.2f})',loc='left',fontsize=12)
ax.legend(frameon=False,fontsize=9,loc='upper left',markerscale=3)
ax=axs[1]
pos=0; ticks=[]
for lab,col in [('보정 전','a'),('|yaw| 보정 후','r')]:
    for g in ['asian','caucasian']:
        v=d[col][d.e==g]; b=ax.boxplot(v,positions=[pos],widths=0.6,showfliers=False,patch_artist=True)
        for p in b['boxes']: p.set(facecolor=ECOL[g],alpha=0.8,edgecolor='white')
        for p in b['medians']: p.set(color='white',lw=2)
        pos+=1
    ticks.append(pos-1.5); pos+=0.7
from scipy.stats import mannwhitneyu as MW
p1=MW(d.a[d.e=='asian'],d.a[d.e=='caucasian']).pvalue; p2=MW(d.r[d.e=='asian'],d.r[d.e=='caucasian']).pvalue
ax.set_xticks(ticks); ax.set_xticklabels([f'보정 전\np = {p1:.0e}',f'|yaw| 보정 후\np = {p2:.0e}'])
ax.set_ylabel('비대칭 지수 (×100)'); ax.set_title('② 서양인 사진이 더 비대칭?',loc='left',fontsize=12)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE,label='동양인'),Patch(color=BLUE,label='서양인')],frameon=False,fontsize=9)
ax=axs[2]
f_raw=smf.ols('y~C(e)',d).fit(); f_adj=smf.ols('y~C(e)+C(s)+yaw+r',d).fit()
a_raw=smf.ols('y~a',d).fit(); a_adj=smf.ols('y~r+yaw+C(e)+C(s)',d).fit()
sdy=d.y.std(); sda=d.a.std(); sdr=d.r.std()
rows=[('서양인-동양인 점수 차',f_raw.params['C(e)[T.caucasian]'],f_raw.bse['C(e)[T.caucasian]'],f_adj.params['C(e)[T.caucasian]'],f_adj.bse['C(e)[T.caucasian]']),
      ('비대칭 1SD당 점수',a_raw.params['a']*sda,a_raw.bse['a']*sda,a_adj.params['r']*sdr,a_adj.bse['r']*sdr)]
for i,(n,b0,s0,b1,s1) in enumerate(rows):
    ax.errorbar(b0,i+0.15,xerr=1.96*s0,fmt='o',color=GRAY,ms=8,capsize=3,label='보정 전' if i==0 else None)
    ax.errorbar(b1,i-0.15,xerr=1.96*s1,fmt='o',color=TXT,ms=8,capsize=3,label='각도·성별·인종 보정 후' if i==0 else None)
ax.axvline(0,color=TXT2,lw=1); ax.set_yticks([0,1]); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-0.6,1.6)
ax.set_xlabel('SCUT 점수 차 (1~5 척도, 95% CI)'); ax.set_title('③ 보정하면 결론이 바뀜',loc='left',fontsize=12); ax.legend(frameon=False,fontsize=9,loc='lower right')
fig.tight_layout()
stats_extra={'asym_yaw_rho':float(rho),'asym_eth_p_raw':float(p1),'asym_eth_p_adj':float(p2),
 'eth_gap_raw':[float(rows[0][1]),float(f_raw.pvalues['C(e)[T.caucasian]'])],'eth_gap_adj':[float(rows[0][3]),float(f_adj.pvalues['C(e)[T.caucasian]'])],
 'asym_score_raw':[float(rows[1][1]),float(a_raw.pvalues['a'])],'asym_score_adj':[float(rows[1][3]),float(a_adj.pvalues['r'])],
 'yaw_coef_score':[float(f_adj.params['yaw']),float(f_adj.pvalues['yaw'])]}
print(stats_extra)
save(fig,'15_asym_ethnicity_confound.png','SCUT-FBP5500 5,500장. 비대칭 지수 = Procrustes 정렬 후 좌우 대응점 거리 평균 / 눈 바깥 거리. 보정 = |yaw|, |yaw|² 회귀 잔차. 보정 후에도 남는 인종 차이는 사진 출처·해상도 차이일 수 있어 생물학적 차이로 해석하지 않음.')
S=json.load(open(OUT+'stats.json')); S['confound_scut']=stats_extra; json.dump(S,open(OUT+'stats.json','w'),ensure_ascii=False,indent=1)
