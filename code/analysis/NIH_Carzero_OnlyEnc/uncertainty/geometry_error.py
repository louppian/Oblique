from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
ROOT=Path(__file__).resolve().parents[4];OUT=Path(__file__).parent;CACHE=ROOT/"cache/carzero/nih/uncertainty"
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
torch.set_num_threads(8)
e=np.load(CACHE/"evaluation.npz");h=np.load(CACHE/"heads.npz");a=np.load(ROOT/"cache/carzero/nih/all_image.npz");lookup=dict(zip(a["ids"],range(len(a["ids"]))));x=a["unit"][[lookup[i] for i in e["ids"]]].astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
head=int(e["best_val_bce"][:5].argmin())
with torch.inference_mode():
 z=torch.tensor((x-h["mu"])/h["sd"],device="cuda");logits=z@torch.tensor(h["W"][head],device="cuda")+torch.tensor(h["bias"][head],device="cuda");pred=(logits>=0).cpu().numpy()
y=e["labels"].astype(bool);error=pred!=y;rate=error.mean(1)*100
rows=[];plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False});fig,axes=plt.subplots(1,2,figsize=(14,5.8),sharey=True)
summary=[]
for ax,key,title in zip(axes,["A","E"],["노이즈 쪽 평면 위치 A = 1-h","잔차 방향 희귀도 E = 20-NN 거리"]):
 u=e[key];rho=spearmanr(u,rate).statistic;points=[]
 for k,idx in enumerate(np.array_split(np.argsort(u,kind="stable"),20)):
  yy=y[idx];pp=pred[idx];fp=int((pp&~yy).sum());fn=int((~pp&yy).sum());neg=int((~yy).sum());pos=int(yy.sum());r=dict(metric=key,bin=k+1,images=len(idx),x_min=u[idx].min(),x_mean=u[idx].mean(),x_max=u[idx].max(),error_pct=error[idx].mean()*100,FP=fp,FN=fn,FPR_pct=fp/neg*100,FNR_pct=fn/pos*100,positive_pct=yy.mean()*100);rows.append(r);points.append(r)
 ax.scatter(u,rate,s=3,alpha=.035,color="#4f79ad",rasterized=True);ax.plot([r["x_mean"] for r in points],[r["error_pct"] for r in points],"o-",color="#d64b32",ms=5,lw=2,label="20분위별 실제 오류율")
 ax.set(xlabel=title,ylabel="영상당 15항목 오류율 (%)",title=f"개별 영상 Spearman = {rho:.4f}");ax.grid(alpha=.15);ax.legend();ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"));ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
 summary.append(dict(metric=key,Spearman=rho,lowest_error_pct=points[0]["error_pct"],highest_error_pct=points[-1]["error_pct"],lowest_FPR_pct=points[0]["FPR_pct"],highest_FPR_pct=points[-1]["FPR_pct"],lowest_FNR_pct=points[0]["FNR_pct"],highest_FNR_pct=points[-1]["FNR_pct"]))
fig.suptitle("고정 임베딩 기하와 실제 오류율 · NIH 테스트 25,596장",fontsize=16);fig.text(.5,.005,"파랑: 영상별 오류율 · 빨강: 같은 수의 영상으로 나눈 구간 평균 · 단일 고정 head, 임계값 0.5000",ha="center");fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(OUT/"geometry_error.png",dpi=180);plt.close(fig)
pd.DataFrame(rows).to_csv(OUT/"geometry_error.csv",index=False,float_format="%.4f")
def table(df):
 def fmt(v):return f"{v:.4f}" if isinstance(v,float) else str(v)
 return "\n".join(["| "+" | ".join(map(str,df.columns))+" |","|"+"---|"*len(df.columns)]+["| "+" | ".join(fmt(v) for v in r)+" |" for r in df.itertuples(index=False,name=None)])
s=pd.DataFrame(summary);print("head",head,"val BCE",e["best_val_bce"][head],"overall error",error.mean()*100);print(s.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
report=f"""# 임베딩 기하와 실제 오류율

CARZero 기본 인코더 출력과 기존 A=1-h, E=학습 잔차 방향 20-NN 평균 코사인 거리를 사용했다. 환자 분리된 NIH 공식 테스트 25,596장, 14질환+No Finding의 383,940판단이다.

오류의 기준은 이미 학습한 선형 head 5개 중 validation BCE가 가장 낮은 단일 head {head} (0부터 번호, validation BCE {e['best_val_bce'][head]:.4f})로 고정했다. 원본 CARZero 텍스트 내적 점수와 구분하여 이 평가 규칙을 명시한다. dropout 없이 한 번 추론하고 sigmoid 0.5000을 기준으로 라벨과 비교했다. Ensemble 평균·MI를 오류 기준으로 사용한 이전 표와 구분한다.

영상당 오류율은 실제 라벨과 다른 항목 수/15다. 전체 오류율은 {error.mean()*100:.4f}%다. No Finding의 양성은 무소견이다. FP·FN은 각 항목의 존재 라벨에 대해 집계한다.

각 지표를 20개의 동일 표본 수 구간으로 나누고, 각 구간의 지표 평균과 실제 오류율을 표시했다. Spearman은 구간 평균이 아닌 개별 영상 25,596개에서 계산했다. 분류 임계값과 항목 빈도를 고정한 연관 분석이다. CSV에 구간별 FP·FN, FPR·FNR, 실제 양성 비율을 함께 기록했다.

"""+table(s)+"\n\n![기하와 오류율](geometry_error.png)\n"
ar.write(OUT, 'geometry_error', report)
