"""설명력 상한 점검: 468점 전체 좌우 차이 + 픽셀 단위 좌우 차이 지도(16x16 Lab) → Ridge 교차검증 R².

경로는 로컬 기준 (/tmp/data). 결과: docs/research_qa.md 8절, 그래프 20.
"""
import sys,numpy as np,pandas as pd,cv2; sys.path.insert(0,'/tmp/repo')
from khuda_cv.face import MIRROR, CANONICAL, FaceAnalyzer
from khuda_cv.halfface import composites, mask_outside_face
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
df=pd.read_csv('/tmp/data/halfface_scut.csv').merge(pd.read_csv('/tmp/data/halfface_appearance.csv'),on='name')
df=df[df.yaw.abs()<=5].reset_index(drop=True)
L=np.load('/tmp/data/scut_landmarks.npz'); idx={n:i for i,n in enumerate(L['names'])}
P=L['P'][[idx[n] for n in df.name]]
left=np.where(CANONICAL[:,0]>0.3)[0]; j=MIRROR[left]
G=np.concatenate([np.abs(P[:,left,0])-np.abs(P[:,j,0]), P[:,left,1]-P[:,j,1], P[:,left,2]-P[:,j,2]],1)
d=np.load('/tmp/data/scut_crops.npz'); CR=d['crops']; cidx={str(n):i for i,n in enumerate(d['names'])}
X=[]
with FaceAnalyzer() as fa:
    for n in df.name:
        img=CR[cidx[n]]; r=fa.analyze(img)
        ll,rr=composites(img,r.landmarks_px); ll,rr=mask_outside_face(ll,r.landmarks_px),mask_outside_face(rr,r.landmarks_px)
        a=cv2.cvtColor(ll,cv2.COLOR_RGB2LAB).astype(np.float32); b=cv2.cvtColor(rr,cv2.COLOR_RGB2LAB).astype(np.float32)
        X.append(cv2.resize(a-b,(16,16),interpolation=cv2.INTER_AREA)[:, :, :].reshape(-1))
X=np.array(X); np.savez('/tmp/data/rich_feats.npz',G=G,X=X,names=df.name.values)
kf=KFold(10,shuffle=True,random_state=0); C=df[['yaw','pitch','roll']].values
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
for t in ['D_half','D_face']:
    y=df[t].values
    for nm,F in [('ctrl',C),('geo468',np.c_[G,C]),('pix',np.c_[X,C]),('geo+pix',np.c_[G,X,C])]:
        F=(F-F.mean(0))/(F.std(0)+1e-9)
        p=cross_val_predict(RidgeCV(alphas=np.logspace(-1,5,13)),F,y,cv=kf); print(t,nm,round(r2(y,p),3),flush=True)
