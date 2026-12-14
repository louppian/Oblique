from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
ROOT=Path(__file__).resolve().parents[4]
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
OUT=Path(__file__).parent
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11})
conditions=[("CIFAR10_VIT-L_14","CIFAR-10\nCLIP L/14"),("COCO_VIT-L_14_224","COCO\nCLIP L/14"),("NIH_VIT-L_14_224","NIH\nCLIP L/14"),("COCO_SigLIP_VIT-B_16","COCO\nSigLIP B/16"),("AOKVQA_VIT-B_16","A-OKVQA\nCLIP B/16"),("AOKVQA_SigLIP_VIT-B_16","A-OKVQA\nSigLIP B/16"),("CIFAR100_VIT-B_16","CIFAR-100\nCLIP B/16")]
metrics=["데이터 집중도","평균–노이즈 방향 각도 (°)","개별 잔차크기의 평균"]
values=[]
for folder,label in conditions:
    rows={parts[0]:[float(parts[-2]),float(parts[-1])] for line in ar.read(ROOT/"code/analysis"/folder,"decomposition").splitlines() if line.startswith("| ") and len(parts:=[s.strip() for s in line.strip("|").split("|")])>=4 and parts[0] in metrics}
    values.append([rows[key] for key in metrics])
v=np.array(values)
fig,axes=plt.subplots(2,3,figsize=(19,10))
colors=["#3879be","#3879be","#d74646","#e99b30","#3879be","#e99b30","#3879be"]
for row in range(2):
    for col in range(3):
        ax=axes[row,col];y=v[:,col,row]
        for indices,color,style in [([0,1,2],"#3879be","-"),([1,3],"#656565","--"),([4,5],"#656565","--")]:
            ax.plot(indices,y[indices],color=color,ls=style,lw=1.6,zorder=1)
        ax.scatter(range(7),y,c=colors,s=65,zorder=3)
        for i,value in enumerate(y):ax.annotate(f"{value:.4f}",(i,value),xytext=(0,10),textcoords="offset points",ha="center",fontsize=10)
        ax.set_xticks(range(7),[label for _,label in conditions],rotation=35,ha="right",fontsize=9)
        ax.set_title(("이미지" if row==0 else "텍스트")+" · "+metrics[col],pad=15)
        ax.set_xlim(-.5,6.5);ax.set_ylim((0,100) if col==1 else (0,1.08));ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"));ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
fig.suptitle("데이터셋과 모델을 함께 바꾸면 평균·노이즈·잔차의 분포도 달라진다",fontsize=21,y=.99)
fig.text(.5,.94,"실선: 같은 CLIP L/14의 데이터셋 비교     점선: 같은 데이터셋의 모델 비교     빨강: NIH",ha="center",fontsize=13)
fig.text(.5,.015,"각 조건의 평균·노이즈 평면 기준 집계 · 기존 보고서 값 사용 · 모델 간 비교에는 구조와 학습 조건 차이가 함께 포함됨",ha="center",fontsize=12)
fig.tight_layout(rect=[0,.05,1,.92]);fig.savefig(OUT/"model_data.png",dpi=180);plt.close(fig)
print(v.tolist())
