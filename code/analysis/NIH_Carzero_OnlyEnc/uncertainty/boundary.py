from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
ROOT=Path(__file__).resolve().parents[4];OUT=Path(__file__).parent;CACHE=ROOT/"cache/carzero/nih/uncertainty"
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
threadpool_limits(8);torch.set_num_threads(8);torch.manual_seed(20261129)
h=np.load(CACHE/"heads.npz");e=np.load(CACHE/"evaluation.npz");a=np.load(ROOT/"cache/carzero/nih/all_image.npz");lookup=dict(zip(a["ids"],range(len(a["ids"]))));x=a["unit"][[lookup[i] for i in e["ids"]]].astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
X=torch.tensor(x,device="cuda");sd=torch.tensor(h["sd"],device="cuda");mu=torch.tensor(h["mu"],device="cuda");z=(X-mu)/sd;W=torch.tensor(h["W"],device="cuda");bias=torch.tensor(h["bias"],device="cuda")
NAMES=["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule","Pneumonia","Pneumothorax","Consolidation","Edema","Emphysema","Fibrosis","Pleural_Thickening","Hernia","No Finding"]
rows=[];cached={"ids":e["ids"],"A":e["A"],"E":e["E"]};summaries=[]
with torch.inference_mode():
 for method in ["ensemble","mc_dropout"]:
  if method=="ensemble":
   logits=torch.einsum("nd,mdk->mnk",z,W[:5])+bias[:5,None];norm=(W[:5]/sd[None,:,None]).norm(dim=1);dist=logits/norm[:,None]
  else:
   logits=[];dist=[]
   for _ in range(50):
    mask=(torch.rand_like(z)>=.2).float()/.8;l=(z*mask)@W[5]+bias[5];norm=(mask.square()@(W[5]/sd[:,None]).square()).sqrt();logits.append(l);dist.append(l/norm)
   logits=torch.stack(logits);dist=torch.stack(dist)
  M=len(logits);vote=(logits>=0).float().mean(0);pair=2*vote*(1-vote)*M/(M-1);minor=torch.minimum(vote,1-vote);prob=logits.sigmoid().mean(0);pred=prob>=.5;yy=torch.tensor(e["labels"],device="cuda").bool();err=pred!=yy
  values={"distance_mean":dist.mean(0),"distance_std":dist.std(0,unbiased=False),"pair_disagreement":pair,"minority_fraction":minor,"prob":prob,"error":err,"unanimous":(vote==0)|(vote==1)}
  values={k:v.cpu().numpy() for k,v in values.items()}
  for k,v in values.items():cached[method+"_"+k]=v
  for j,name in enumerate(NAMES):
   error=values["error"][:,j];unanimous=values["unanimous"][:,j];row=dict(method=method,label=name,N=len(x),error_rate=error.mean(),unanimous_rate=unanimous.mean(),wrong_among_unanimous=error[unanimous].mean(),errors_unanimous_fraction=unanimous[error].mean())
   for metric in ["distance_std","pair_disagreement","minority_fraction"]:
    v=values[metric][:,j];row[metric+"_mean"]=v.mean();row[metric+"_A_corr"]=spearmanr(v,e["A"]).statistic;row[metric+"_E_corr"]=spearmanr(v,e["E"]).statistic;row[metric+"_error_AUROC"]=roc_auc_score(error,v)
   row["distance_std_absdistance_corr"]=spearmanr(values["distance_std"][:,j],abs(values["distance_mean"][:,j])).statistic
   rows.append(row)
  summaries.append(dict(method=method,M=M,unanimous_count=int(values["unanimous"].sum()),unanimous_wrong=int((values["unanimous"]&values["error"]).sum()),total_errors=int(values["error"].sum())))
f=pd.DataFrame(rows);f.to_csv(OUT/"boundary_metrics.csv",index=False,float_format="%.4f");np.savez_compressed(CACHE/"boundary.npz",**cached)
s=f.groupby("method").mean(numeric_only=True);print(s.to_string(float_format=lambda x:f"{x:.4f}"));print(summaries)
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False});fig,axes=plt.subplots(2,2,figsize=(12,9))
for row,method in enumerate(["ensemble","mc_dropout"]):
 for col,(key,label) in enumerate([("A","노이즈 쪽 평면 좌표 1-h"),("E","학습 잔차 방향 kNN 거리")]):
  xx=cached[key];vv=cached[method+"_distance_std"].mean(1);ax=axes[row,col];ax.hexbin(xx,vv,gridsize=50,mincnt=1,bins="log",cmap="Blues");ax.set(xlabel=label,ylabel="결정경계까지 부호 있는 거리의 표준편차",title=f"{method} · Spearman {spearmanr(xx,vv).statistic:.4f}");ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"));ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
fig.suptitle("고정 임베딩에서 직접 측정한 결정경계 변동");fig.tight_layout();fig.savefig(OUT/"boundary.png",dpi=180);plt.close(fig)
def table(df):
 def fmt(v):return f"{v:.4f}" if isinstance(v,float) else str(v)
 return "\n".join(["| "+" | ".join(map(str,df.columns))+" |","|"+"---|"*len(df.columns)]+["| "+" | ".join(fmt(v) for v in row)+" |" for row in df.itertuples(index=False,name=None)])
report="""# 고정 임베딩: 결정경계 변동 직접 재집계

저장된 CARZero 기본 이미지 임베딩, 환자 bootstrap 선형 head 5개, feature dropout head 1개를 사용했다. 추가 학습 없이 official test 25,596장 × 15항목을 다시 계산했다. MC dropout은 확률 0.2000, 50회, seed 20261129다. 이번 표는 MI·엔트로피 대신 결정경계 변동을 직접 보고한다.

## 정의

표준화 입력 z=(x−μ)/σ와 logit zᵀw+b에 대해 원래 단위 임베딩 좌표계의 경계 법선은 w/σ다. 부호 있는 거리 d=(zᵀw+b)/||w/σ||로 계산했다. 이는 임베딩 공간의 유클리드 초평면 거리다. 구면 위 호 길이와 구분한다.

MC dropout은 표본별 mask k를 적용하여 d=((z⊙k)ᵀw+b)/||(k⊙w)/σ||를 계산했다. 표본마다 mask가 다르므로 각 표본에서 발생한 유효 결정경계의 분포다.

- 거리 표준편차: 각 영상·항목의 d가 head/mask에 따라 변하는 정도.
- 판단 불일치율: 서로 다른 두 head/mask를 뽑았을 때 판단이 다른 비율 2 n+ n−/[M(M−1)].
- 소수 판단 비율: min(n+,n−)/M.
- 실제 오류: 평균 sigmoid 확률의 0.5000 판단과 실제 라벨을 비교.
- A=1−h와 E=학습 단위 잔차 방향 20-NN 코사인 거리는 이전 계산을 유지했다. No Finding의 양성은 무소견이다.

표의 상관은 항목별 Spearman을 15항목 평균했다. 그림은 영상별로 항목의 거리 표준편차를 먼저 평균했다.

## 결과

"""+table(s[["distance_std_mean","distance_std_A_corr","distance_std_E_corr","distance_std_error_AUROC","pair_disagreement_mean","pair_disagreement_A_corr","pair_disagreement_E_corr","pair_disagreement_error_AUROC"]].reset_index())+"\n\n## 일치한 판단의 오류\n\n"+table(pd.DataFrame(summaries))+"""

모든 head/mask가 같은 판단을 한 경우에도 실제 오류가 남았다. 경계의 일치는 모델들이 공유하는 표현의 정확성을 보증하는 근거와 구분해야 한다. 반대로 경계 변동과 오류가 연결되면 선택한 head 분포에서 오류 위험의 지표로 활용할 수 있다. 관측의 aleatoric 및 학습 근거 부족이라는 원인은 이 실험의 직접 측정량과 구분한다.

![경계 변동](boundary.png)

항목별 결과는 boundary_metrics.csv, 표본별 결과는 cache/carzero/nih/uncertainty/boundary.npz에 저장했다. 학습 조건은 9개 가중치 학습 절에 기록했다.
"""
ar.write(OUT, 'boundary_report', report)
