"""Frozen attention; per-disease nine weights; independently supervised POS/NEG logits."""
import json
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from train import ROOT,OUT,CACHE,NAMES,TERMS
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
from threadpoolctl import threadpool_limits

def run():
 torch.set_num_threads(8)
 p=np.load(CACHE/'pairs.npz');ids=p['ids'];choices=p['choices'].reshape(-1,15,2)
 text=np.load(ROOT/'cache/carzero/nih/text.npz')
 assert np.all(text['disease'][choices]==np.arange(15)[None,:,None])
 assert np.all(text['polarity'][choices[:,:,0]]=='pos') and np.all(text['polarity'][choices[:,:,1]]=='neg')
 meta=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index').loc[ids]
 labels=[set(s.split('|')) for s in meta['Finding Labels']]
 y=np.array([[n.replace(' ','_') in s if n!='No Finding' else n in s for n in NAMES] for s in labels],dtype=float)
 split=np.load(ROOT/'cache/carzero/nih/alignment_split.npz');lookup=dict(zip(split['ids'],split['split']));groups=np.array([lookup[v] for v in ids]);masks={s:groups==s for s in ['train','validation','test']}
 patient=[set(meta['Patient ID'].to_numpy()[m]) for m in masks.values()]
 assert all(not patient[i]&patient[j] for i in range(3) for j in range(i))
 assert set(ids[masks['test']])==set((ROOT/'data/NIH/test_list.txt').read_text().splitlines())
 view=meta['View Position'].to_numpy();assert set(view)=={'AP','PA'}
 saved=np.load(OUT/'model.npz');device='cuda' if torch.cuda.is_available() else 'cpu'
 basis=torch.tensor(np.stack((saved['mean'],saved['noise']),axis=1),device=device,dtype=torch.float64)
 arrays=[np.load(CACHE/(n+'.npy'),mmap_mode='r') for n in ['T2I','I2T']]
 features=np.empty((len(ids)*30,9),dtype=np.float64);error=0.
 for start in range(0,len(features),8192):
  parts=[];units=[]
  for i,a in enumerate(arrays):
   u=F.normalize(torch.tensor(np.array(a[start:start+8192]),device=device,dtype=torch.float64),dim=1);units.append(u)
   coeff=u@basis[i].T@torch.linalg.inv(basis[i]@basis[i].T)
   mean=coeff[:,0,None]*basis[i,0];noise=coeff[:,1,None]*basis[i,1];parts.append(torch.stack((mean,noise,u-mean-noise),1))
  block=torch.einsum('nid,njd->nij',*parts).reshape(-1,9)
  if start==0:
   error=float((block.sum(1)-(units[0]*units[1]).sum(1)).abs().max());assert error<1e-10
  features[start:start+len(block)]=block.cpu().numpy()
 features=features.reshape(-1,15,2,9);assert np.isfinite(features).all()
 print('Features ready',features.shape,'reconstruction',error,flush=True)
 weights=[];history=[]
 def balance(target,views):
  w=np.zeros(len(target));cells=[]
  for value in [0,1]:
   for v in ['AP','PA']:
    mask=(target==value)&(views==v);cells.append(int(mask.sum()))
    if mask.any():w[mask]=1/mask.sum()
  assert all(cells),cells
  return np.repeat(w/w.sum()/2,2),cells
 for d,name in enumerate(NAMES):
  x=features[masks['train'],d].reshape(-1,9);v=features[masks['validation'],d].reshape(-1,9)
  target=np.column_stack((y[masks['train'],d],1-y[masks['train'],d])).ravel();vt=np.column_stack((y[masks['validation'],d],1-y[masks['validation'],d])).ravel()
  sample,cells=balance(y[masks['train'],d],view[masks['train']]);vs,vcells=balance(y[masks['validation'],d],view[masks['validation']])
  best=[np.inf,np.ones(9),0];records=[]
  def objective(w):
   score=x@w;return np.dot(sample,np.logaddexp(0,score)-target*score),x.T@(sample*(expit(score)-target))
  def callback(w):
   score=v@w;loss=float(np.dot(vs,np.logaddexp(0,score)-vt*score));records.append([objective(w)[0],loss])
   if loss<best[0]:best[:]=[loss,w.copy(),len(records)-1]
  callback(np.ones(9));fit=minimize(objective,np.ones(9),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=500,ftol=1e-12,gtol=1e-9))
  weights.append(best[1]);history.append(dict(disease=name,selected_iteration=best[2],train_cells=cells,validation_cells=vcells,losses=records,optimizer=str(fit.message)))
  print(name,'iter',best[2],'validation BCE',f'{best[0]:.4f}',flush=True)
 weights=np.stack(weights)
 methods={'existing_shared_pair_loss':np.broadcast_to(saved['weights'],(15,9)),'disease9_BCE_APPA':weights}
 result=dict(protocol=dict(parameters='15 x 9 weights, no bias; initialized to ones; same weight vector for POS/NEG within each disease',loss='0.5*(BCEWithLogits(S+,y)+BCEWithLogits(S-,1-y)); equal weight to four (y,AP/PA) cells within each disease',reference='existing full-data model train-only mean and fixed synthetic noise',selection='minimum validation balanced BCE per disease; initial weights eligible; max 500 L-BFGS iterations',split={k:int(v.sum()) for k,v in masks.items()},test='official NIH test; patient disjoint',reconstruction_error=error),history=history,weights=weights.tolist(),summary=[],disease=[])
 yt=y[masks['test']];xt=features[masks['test']]
 for method,w in methods.items():
  score=np.einsum('ndpk,dk->ndp',xt,w);delta=(score[:,:,0]-score[:,:,1])/2;pred=delta>0;rows=[]
  for d,name in enumerate(NAMES):
   target=yt[:,d];yes=target==1;no=~yes;s=score[:,d]
   row=dict(method=method,disease=name,POS=roc_auc_score(target,s[:,0]),NEG=roc_auc_score(1-target,s[:,1]),PNC=roc_auc_score(target,delta[:,d]),FP=int(np.sum(pred[no,d])),FN=int(np.sum(~pred[yes,d])),FPR=float(pred[no,d].mean()),FNR=float((~pred[yes,d]).mean()),present_Spos=float(s[yes,0].mean()),present_Sneg=float(s[yes,1].mean()),absent_Spos=float(s[no,0].mean()),absent_Sneg=float(s[no,1].mean()))
   assert abs(roc_auc_score(target,s[:,1])+row['NEG']-1)<1e-12
   rows.append(row)
  result['disease']+=rows
  summary=dict(method=method,**{k:float(np.mean([r[k] for r in rows[:14]])) for k in ['POS','NEG','PNC','FPR','FNR']},FP=sum(r['FP'] for r in rows[:14]),FN=sum(r['FN'] for r in rows[:14]),no_finding_disease_FP=int(np.sum(~pred[yt[:,14]==1,14])),no_finding_disease_FN=int(np.sum(pred[yt[:,14]==0,14])))
  result['summary'].append(summary)
  for sub in ['AP','PA']:
   ix=view[masks['test']]==sub
   summary[sub+'_PNC']=float(np.mean([roc_auc_score(yt[ix,d],delta[ix,d]) for d in range(14)]))
  print(summary,flush=True)
 # Contribution = weight times positive-minus-negative term; sign interpreted against presence label.
 contributions=[]
 for d,name in enumerate(NAMES):
  delta_terms=(xt[:,d,0]-xt[:,d,1])*weights[d]
  contributions.append(dict(disease=name,present=delta_terms[yt[:,d]==1].mean(0).tolist(),absent=delta_terms[yt[:,d]==0].mean(0).tolist()))
 result['term_contributions']=contributions
 np.savez_compressed(OUT/'bce_model.npz',weights=weights,mean=saved['mean'],noise=saved['noise'])
 (OUT/'bce_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 lines=['# Cross-attention 질환별 9개 가중치 BCE 학습','', '인코더와 cross-attention을 고정하고, 질환별 9개 가중치(15 × 9)를 학습했다. 각 질환의 긍정·부정에는 같은 가중치를 사용했다. bias 없이 1로 초기화했다.','',f"분할: {result['protocol']['split']}. 기존 환자 분리와 공식 test를 유지했다. 영상당 15항목 × 긍정·부정 2문장이다.",'','Loss: BCE(S+, y) + BCE(S-, 1-y)의 평균. 질환별 있음/없음 × AP/PA 4개 그룹에 같은 비중을 주었다. validation BCE가 가장 낮은 가중치를 질환별 선택했다. 기존 학습의 train 평균·노이즈 기준 방향을 유지했다.','', 'POS=AUC(y,S+), NEG=AUC(1-y,S-), PNC=AUC(y,(S+-S-)/2). FP/FN은 S+ > S-를 질환 있음으로 판정했다. 전체 AUROC와 비율은 14개 질환 macro, FP/FN 건수는 합계다. No Finding은 별도 기록했다.','', '## 공식 test 비교','','| 학습 | POS | NEG | PNC | FP | FN | FPR (%) | FNR (%) |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in result['summary']:lines.append(f"| {r['method']} | {r['POS']:.4f} | {r['NEG']:.4f} | {r['PNC']:.4f} | {r['FP']:,} | {r['FN']:,} | {r['FPR']*100:.4f} | {r['FNR']*100:.4f} |")
 lines+=['','기존 비교 모델은 전체 15항목 있음·없음으로 학습한 공유 9가중치 pair loss 모델이다. 이번 변경에는 질환별 가중치, 개별 점수 BCE, AP/PA 균형이 함께 포함된다.','', '## 질환별 test','','| 질환 | 기존 PNC | BCE POS | BCE NEG | BCE PNC | FP 변화 | FN 변화 |','|---|---:|---:|---:|---:|---:|---:|']
 for a,b in zip(result['disease'][:15],result['disease'][15:]):lines.append(f"| {b['disease']} | {a['PNC']:.4f} | {b['POS']:.4f} | {b['NEG']:.4f} | {b['PNC']:.4f} | {b['FN' if b['disease']=='No Finding' else 'FP']-a['FN' if b['disease']=='No Finding' else 'FP']:+,} | {b['FP' if b['disease']=='No Finding' else 'FN']-a['FP' if b['disease']=='No Finding' else 'FN']:+,} |")
 lines+=['','No Finding 행의 FP/FN도 질환 있음 기준이다. 소견 없음 영상에서 질환 있음 선택은 FP, 질환 영상에서 소견 없음 선택은 FN이다.']
 for r in result['summary']:lines.append(f"- {r['method']}: No Finding 영상에서 질환 있음 FP {r['no_finding_disease_FP']:,}; 질환 영상에서 No Finding 선택 FN {r['no_finding_disease_FN']:,}. AP PNC {r['AP_PNC']:.4f}, PA PNC {r['PA_PNC']:.4f}.")
 lines+=['','## 학습 후 각 점수 평균','','| 질환 | 있음 S+ | 있음 S- | 없음 S+ | 없음 S- |','|---|---:|---:|---:|---:|']
 for r in result['disease'][15:]:lines.append('| '+r['disease']+' | '+' | '.join(f'{r[k]:.4f}' for k in ['present_Spos','present_Sneg','absent_Spos','absent_Sneg'])+' |')
 lines+=['','## 항별 긍정−부정 점수 기여','','각 표의 값은 w × (긍정 항 − 부정 항)의 test 평균이다. 질환 있음에서는 양수, 없음에서는 음수가 정답 방향이다. No Finding의 있음은 소견 없음이다.']
 for d,name in enumerate(NAMES):
  lines+=['','### '+name,'','| 항 | 가중치 | 있음 기여 | 없음 기여 |','|---|---:|---:|---:|']
  for k,term in enumerate(TERMS):lines.append(f"| {term} | {weights[d,k]:.4f} | {contributions[d]['present'][k]:.4f} | {contributions[d]['absent'][k]:.4f} |")
 ar.write(OUT, 'bce_report', '\n'.join(lines))

if __name__=='__main__':
 with threadpool_limits(4):run()


def explain_terms():
 torch.set_num_threads(8)
 p=np.load(CACHE/'pairs.npz');official=set((ROOT/'data/NIH/test_list.txt').read_text().splitlines());selected=np.flatnonzero(np.isin(p['ids'],list(official)))
 meta=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index').loc[p['ids'][selected]]
 y=np.array([[n.replace(' ','_') in s.split('|') if n!='No Finding' else n in s.split('|') for n in NAMES] for s in meta['Finding Labels']])
 old=np.load(OUT/'model.npz');new=np.load(OUT/'bce_model.npz');np.testing.assert_array_equal(old['mean'],new['mean']);np.testing.assert_array_equal(old['noise'],new['noise'])
 device='cuda' if torch.cuda.is_available() else 'cpu';basis=torch.tensor(np.stack((old['mean'],old['noise']),axis=1),device=device,dtype=torch.float64)
 arrays=[np.load(CACHE/(n+'.npy'),mmap_mode='r') for n in ['T2I','I2T']];sums=np.zeros((15,2,2,9));counts=np.stack(((~y).sum(0),y.sum(0)),1)
 for j in range(0,len(selected),128):
  ix=(selected[j:j+128,None]*30+np.arange(30)).ravel();parts=[]
  for i,a in enumerate(arrays):
   u=F.normalize(torch.tensor(np.array(a[ix]),device=device,dtype=torch.float64),dim=1);c=u@basis[i].T@torch.linalg.inv(basis[i]@basis[i].T)
   r=c[:,0,None]*basis[i,0];b=c[:,1,None]*basis[i,1];parts.append(torch.stack((r,b,u-r-b),1))
  block=torch.einsum('nid,njd->nij',*parts).reshape(-1,15,2,9).cpu().numpy()
  for d in range(15):
   for truth in [0,1]:sums[d,truth]+=block[y[j:j+len(block),d]==truth,d].sum(0)
 means=sums/counts[:,:,None,None];before=means*old['weights'];after=means*new['weights'][:,None,None,:];change=after-before
 result=json.loads((OUT/'bce_results.json').read_text())
 for i,method in enumerate([before,after]):
  for d in range(15):
   for truth,pol,key in [(1,0,'present_Spos'),(1,1,'present_Sneg'),(0,0,'absent_Spos'),(0,1,'absent_Sneg')]:
    assert abs(method[d,truth,pol].sum()-result['disease'][i*15+d][key])<1e-8
 result['term_score_before_after']=dict(axes=['disease','label_absent_present','positive_negative','nine_terms'],before=before.tolist(),after=after.tolist(),change=change.tolist())
 (OUT/'bce_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['','## 9개 항의 긍정·부정 점수 학습 전후','', '기준: 기존 전체 15항목 공유 9가중치 → 이번 질환별 BCE. 같은 공식 test 영상·문장·분해 기준에서 계산. 항 표기 순서는 T2I × I2T. 값은 항별 가중 내적의 표본 평균. Δ는 학습 후 − 학습 전.','']
 for d,name in enumerate(NAMES):
  print(name,'TOTAL POS',f'{before[d,1,0].sum():.4f}',f'{after[d,1,0].sum():.4f}','NEG',f'{before[d,1,1].sum():.4f}',f'{after[d,1,1].sum():.4f}',flush=True)
  pos=int(change[d,1,0].argmax());neg=int(change[d,1,1].argmin());margin=change[d,1,0]-change[d,1,1];rank=np.argsort(-margin)
  print('POS UP',TERMS[pos],f'{change[d,1,0,pos]:.4f}','NEG DOWN',TERMS[neg],f'{change[d,1,1,neg]:.4f}','MARGIN',[(TERMS[k],round(float(margin[k]),4)) for k in rank[:2]],flush=True)
  for truth,label in [(1,'해당 라벨 있음'),(0,'해당 라벨 없음')]:
   report += ['### '+name+' · '+label,'','| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |','|---|---:|---:|---:|---:|---:|---:|']
   for k,term in enumerate(TERMS):report.append('| '+term+' | '+' | '.join(f'{v:.4f}' for v in [before[d,truth,0,k],after[d,truth,0,k],change[d,truth,0,k],before[d,truth,1,k],after[d,truth,1,k],change[d,truth,1,k]])+' |')
   report.append('| 합계 | '+' | '.join(f'{v:.4f}' for v in [before[d,truth,0].sum(),after[d,truth,0].sum(),change[d,truth,0].sum(),before[d,truth,1].sum(),after[d,truth,1].sum(),change[d,truth,1].sum()])+' |')
 ar.write(OUT, 'bce_report', '\n'.join(report), append=True)
 print('Verified all score means against saved evaluation.',flush=True)
