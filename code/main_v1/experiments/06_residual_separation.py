from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from importlib import import_module
EmbeddingCache=import_module('utils.4_embedding_cache').EmbeddingCache
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
from dataloader import nih
threadpool_limits(8)
OUT = Path(__file__).resolve().parents[1] / 'outputs' / Path(__file__).stem
TABLES = OUT / 'tables'
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES = OUT / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
def save(frame,name):frame.to_csv(TABLES/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))
Y=nih.labels(nih.ids());cosine_rows=[];angle_rows=[];details=[];directions=[]
conditions=[('original','원본 이미지–원본 텍스트 차벡터','theta(u_I,w_d)','원본 기준'),('image_residual','이미지 잔차–원본 텍스트 차벡터','theta(v_I,w_d)','텍스트 기준을 유지하고 이미지 평면 성분 제거 후 단위화'),('both_residual','이미지 잔차–텍스트 잔차 차벡터','theta(v_I,Delta_v_T_d)','같은 이미지 잔차에서 텍스트 평면 성분도 제거 후 단위화')]
save(pd.DataFrame(conditions,columns=['comparison','condition','angle','change']),'6_table1_conditions.csv')
for model in ['chexzero','biovil']:
    cache=EmbeddingCache(model)
    a=cache.load('nih_test',expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});u_I=unit(a['images'].astype(float));u_T=unit(a['texts'].astype(float))
    r_I=unit(u_I.mean(0));r_T=unit(u_T.mean(0));b_I=unit(unit(cache.image_only_noise('uniform').astype(float)).mean(0));b_T=unit(unit(a['text_noise'].astype(float)).mean(0))
    Q_I=np.stack([r_I,unit(b_I-(b_I@r_I)*r_I)],1);Q_T=np.stack([r_T,unit(b_T-(b_T@r_T)*r_T)],1)
    v_I=u_I-(u_I@Q_I)@Q_I.T;v_T=u_T-(u_T@Q_T)@Q_T.T
    w=(u_T[:150]-u_T[150:]).reshape(15,10,-1).mean(1);dv=(v_T[:150]-v_T[150:]).reshape(15,10,-1).mean(1)
    for comparison,x,z in [('original',u_I,w),('image_residual',v_I,w),('both_residual',v_I,dv)]:
        cosine=unit(x)@unit(z).T;degrees=angle(cosine)
        cp=np.array([cosine[Y[:,d],d].mean() for d in range(15)]);cn=np.array([cosine[~Y[:,d],d].mean() for d in range(15)])
        ap=np.array([degrees[Y[:,d],d].mean() for d in range(15)]);an=np.array([degrees[~Y[:,d],d].mean() for d in range(15)])
        cosine_rows.append(dict(model=model,comparison=comparison,positive_cosine=cp.mean(),negative_cosine=cn.mean(),cosine_gap=(cp-cn).mean()))
        angle_rows.append(dict(model=model,comparison=comparison,positive_angle=ap.mean(),negative_angle=an.mean(),angle_gap=(an-ap).mean()))
        for d,name in enumerate(nih.NIH_CLASSES+['No Finding']):details.append(dict(model=model,disease=name,comparison=comparison,cosine_gap=cp[d]-cn[d],angle_gap=an[d]-ap[d]))
        if comparison=='image_residual':directions.append((model,ap.mean(),an.mean(),(an-ap).mean()))
save(pd.DataFrame(cosine_rows),'6_table2_cosine.csv');save(pd.DataFrame(angle_rows),'6_table3_angles.csv')
for model,number in [('chexzero',4),('biovil',5)]:
    frame=pd.DataFrame(details).query('model==@model').pivot(index='disease',columns='comparison',values=['cosine_gap','angle_gap'])
    frame=frame.reindex(index=nih.NIH_CLASSES+['No Finding'],columns=pd.MultiIndex.from_product([['cosine_gap','angle_gap'],[c[0] for c in conditions]]))
    frame.columns=['_'.join(c) for c in frame.columns];save(frame.reset_index(),f'6_table{number}_{model}_items.csv')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(12,7))
for ax,(model,positive,negative,difference) in zip(axes,directions):
    ax.annotate('',(1.05,0),(0,0),arrowprops=dict(arrowstyle='->',color='#334155',lw=2))
    ax.text(.55,-.1,'각 항목의 단위 차벡터 기준',ha='center',fontsize=13)
    ax.fill([0,np.cos(np.radians(negative)),1],[0,np.sin(np.radians(negative)),0],color='#e5e7eb',alpha=.6)
    for value,color,label,radius in [(negative,'#E56B2F','라벨 음성 평균 각도',.48),(positive,'#1768AC','라벨 양성 평균 각도',.32)]:
        x,y=np.cos(np.radians(value)),np.sin(np.radians(value))
        ax.annotate('',(x,y),(0,0),arrowprops=dict(arrowstyle='->',color=color,lw=2));ax.plot([x,1],[y,0],'--',color=color,alpha=.7)
        ax.add_patch(Arc((0,0),radius*2,radius*2,theta1=0,theta2=value,color=color))
        ax.text(radius*.7,radius*.75,f'{value:.4f}°',color=color,fontsize=11)
        ax.annotate(label,(x,y),xytext=(-.42 if color=='#E56B2F' else .35,1.16),color=color,arrowprops=dict(arrowstyle='-',color=color),fontsize=12)
    ax.text(-.06,-.05,'O');ax.set_title(f'{"CheXzero" if model=="chexzero" else "BioViL"}\n평균 각도 차이 {difference:.4f}°',fontsize=14)
    ax.set(xlim=(-.45,1.2),ylim=(-.2,1.3),aspect='equal');ax.axis('off')
fig.suptitle('그림 6-1. 이미지 잔차–원본 텍스트 차벡터의 집단 평균 각도',fontsize=17)
fig.text(.5,.08,r'$q_I=v_I/\|v_I\|$: 세 방향 벡터의 길이는 모두 1',ha='center',fontsize=12)
fig.text(.5,.025,'항목별 집단 평균 각도를 15개 항목에 동일 가중 평균한 개념도. No Finding의 양성은 이상 소견 없음.',ha='center',fontsize=11)
fig.savefig(FIGURES/'6_figure1_residual_directions.png',dpi=180,bbox_inches='tight');plt.close(fig)
