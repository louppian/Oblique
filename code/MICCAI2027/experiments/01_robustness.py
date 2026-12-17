from paper_common import *
from sklearn.metrics import roc_auc_score

def run(model):
    cache,x,t,w,means,bt=load(model)
    y=nih.labels(nih.ids()).astype(bool)
    s0=x@w.T
    clean=roc_auc_score(y,s0,average=None)
    for path in REFERENCE:
        print(model,path,flush=True)
        rows=[]
        for row,u in sweep(cache,model,path):
            s=u@w.T
            auc=roc_auc_score(y,s,average=None)
            keep=((s>0)==(s0>0)).mean(0)
            change=rms(s-s0)/norm(w)
            margin=rms(s)
            for d,item in enumerate(NAMES):
                rows.append(dict(row,item=item,auroc=auc[d],macro_auc14=auc[:14].mean(),keep=keep[d],
                    margin_rms=margin[d],normalized_change=change[d],auc_drop=clean[d]-auc[d]))
        save(1,f'{model}_{path}',rows)

if __name__=='__main__':
    for model in MODELS:run(model)
