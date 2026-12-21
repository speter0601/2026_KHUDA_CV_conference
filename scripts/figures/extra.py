# ---------- 13 K-Face 카메라 배치 3D ----------
cams={3:(64,10),4:(47,4),5:(28,1),6:(14,0),7:(0,-1),8:(-14,0),9:(-27,2),10:(-43,3),11:(-64,5),12:(-78,8),14:(41,29),15:(12,18),16:(1,17),17:(-11,18),18:(-42,34),19:(24,-19),20:(-27,-21)}
fig=plt.figure(figsize=(10,6.5)); ax=fig.add_subplot(111,projection='3d')
u,v=np.mgrid[-np.pi/2:np.pi/2:30j,-np.pi/4:np.pi/4:15j]
ax.plot_wireframe(np.sin(u)*np.cos(v),np.cos(u)*np.cos(v),np.sin(v),color='#e5e5e5',lw=0.5)
for c,(yw,pt) in cams.items():
    a,b=np.radians(yw),np.radians(-pt)  # 카메라가 위에 있으면 얼굴은 아래를 봄 → pitch 부호 반대
    x,y,z=np.sin(a)*np.cos(b),np.cos(a)*np.cos(b),np.sin(b)
    col=LEFT if c in (5,6) else RIGHT if c in (8,9) else GRAY
    ax.scatter(x,y,z,s=110 if col!=GRAY else 50,color=col,depthshade=False,edgecolors='white')
    ax.text(x*1.12,y*1.12,z*1.12+0.03,f'C{c}',fontsize=8,color=TXT)
ax.scatter(0,0,0,s=300,color=TXT,marker='o'); ax.text(0,0,-0.15,'얼굴',ha='center',fontsize=10)
ax.set_box_aspect((1.6,1,0.8),zoom=1.45); ax.set_axis_off(); ax.view_init(elev=18,azim=-75)
ax.set_title('K-Face 카메라 배치 (측정 yaw·pitch로 복원)\n주황 = 왼얼 쌍, 파랑 = 오얼 쌍',loc='left',fontsize=12)
save(fig,'13_3d_kface_camera_rig.png','C1·C2·C13은 옆모습이라 랜드마크 미검출. 판정에는 같은 높이에서 좌우 대칭인 C6/C8(±12°)과 C5/C9(±26°)만 사용 → 각도·조명·표정을 똑같이 맞춘 쌍 비교.')

# ---------- 14 RQ·검증 상태판 ----------
rows=[('RQ1','얼사가 존재하나?','K-Face 6명 중 3명 왼얼사(조명 보정 후), 3명 차이 없음.\nBIWI 16명 중 6명 오얼사(조명 보정 불가).','부분적으로 있음 (작은 표본)',ORANGE),
('RQ2','모두 같은 쪽인가, 사람마다인가?','데이터셋마다 방향이 반대(K-Face 왼쪽, BIWI 오른쪽)\n→ 촬영 환경 효과가 큼. 사람별 차이 분산은 유의.','개인차 있음, 공통 방향은 결론 불가',ORANGE),
('RQ3','왜 한쪽이 더 잘 나오나?','반쪽 합성 4,338명: 입꼬리 높은 쪽·눈 긴 쪽·밝은 쪽 유리, 눈썹 높은 쪽 불리.\n부위로는 피부·윤곽 40%, 눈·눈썹 15%. K-Face 실제 각도에서도 예측 유지.','부분 답 (모양은 일부만 설명)',ORANGE),
('RQ4','내가 믿는 얼사가 맞나?','촬영 전 본인 응답 수집 → 측정 D와 비교.','예정 (프로토콜 준비)',GRAY),
('V1','각도 측정이 정확한가?','BIWI 1,423장: yaw 오차 3.1°, 왼/오 방향 99.3%','통과 (기준 5° 이하)',BLUE),
('V3','점수 모델이 사람과 맞나?','시험 인물 r: SCUT 0.90 · MEBeauty 0.79 · 돌린 얼굴 0.77.\n그룹별: 흑인 0.54로 낮음.','통과 (설문 V3(c) 남음)',BLUE),
('V5','조명 때문 아닌가?','K-Face: 조명 좌우 지수와 D 상관 r=0.55.\n조명 방향만 바꿔도 6명 중 4명 판정 뒤집힘.','조명 효과 큼 → 보정 필수',ORANGE)]
fig,ax=plt.subplots(figsize=(14,7.4)); ax.axis('off'); ax.set_xlim(0,14); ax.set_ylim(0,len(rows)+0.8)
for j,h in enumerate(['','질문','근거 (지금까지)','현재 답']): ax.text([0.1,0.9,4.6,10.4][j],len(rows)+0.35,h,fontsize=10,color=TXT2,fontweight='bold')
for i,(k_,q,ev,ans,c) in enumerate(rows):
    y=len(rows)-1-i+0.1
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((0.05,y),13.9,0.85,boxstyle='round,pad=0,rounding_size=0.08',fc='#fafafa',ec='#e5e5e5'))
    ax.text(0.15,y+0.42,k_,fontsize=13,fontweight='bold',color=c,va='center')
    ax.text(0.9,y+0.42,q,fontsize=10.5,color=TXT,va='center')
    ax.text(4.6,y+0.42,ev,fontsize=9.3,color=TXT2,va='center',linespacing=1.5)
    ax.text(10.4,y+0.42,ans,fontsize=10.5,color=TXT,va='center',fontweight='bold')
ax.set_title('연구 질문·검증 상태판 (2026-12-21 오후)',loc='left')
save(fig,'14_rq_status_board.png','색: 주황 = 결과가 나왔지만 조건부, 파랑 = 통과, 회색 = 아직 데이터 없음.')
