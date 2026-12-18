"""V4.1 paper tables. Analysis CSVs retain full precision."""
from dataset import ROOT,CLASSES,DISPLAY
from geometry import METHODS
import pandas as pd
import numpy as np

def run():
    root=ROOT/'results'
    def save(name,table):
        table.to_csv(root/f'{name}.csv',float_format='%.4f')
        latex=table.copy()
        latex.columns=[str(k).replace('_',r'\_') for k in latex.columns]
        tex=latex.to_latex(escape=False,float_format='%.4f',na_rep='--')
        (root/f'{name}.tex').write_text(tex,encoding='utf8')
    outline=(ROOT.parent/'outline_v4.1.md').read_text(encoding='utf8')
    for n in (1,2,3):
        block=outline.split(f'**Table {n}.')[1].split('\n\n')[1]
        rows=[[s.strip() for s in line.strip('|').split('|')] for line in block.splitlines()]
        t=pd.DataFrame(rows[2:],columns=rows[0])
        if n==1:t.iloc[3,2]=r'$0.5+0.25[\cos(2\pi x/32+\psi_x)+\cos(2\pi y/32+\psi_y)]$'
        save(f'table{n}',t.set_index(t.columns[0]).replace('S&P',r'S\&P'))
    shared=pd.read_csv(root/'mimic_train'/'shared_reference.csv')
    save('shared_reference',shared.pivot(index='model',columns='path_a',values='endpoint_angle').rename(
        columns={'salt_and_pepper':'SP vs C+','downscaling':'Down vs C-'}))
    tables={}
    for d in CLASSES:
        def read(name):return pd.read_csv(root/d/(name+'.csv'))
        def add(key,frame):
            tables.setdefault(key,[]).append(frame.add_prefix(DISPLAY[d]+' '))
        pairs=read('cross_path')
        result=pairs.groupby('model').rho.median().to_frame('median')
        for path,title in [('salt_and_pepper','SP vs C+'),('downscaling','Down vs C-')]:
            other='contrast_increase' if path=='salt_and_pepper' else 'contrast_decrease'
            result[title]=pairs[(pairs.path_a==path)&(pairs.path_b==other)].set_index('model').rho
        add('table4',result)
        m=read('metrics')
        def summary(frame,key='method'):
            return frame.groupby(key).agg(rho=('rho','median'),top3=('overlap','mean'))*[1,100]
        z=summary(m)
        add('table5',z.loc[METHODS])
        add('table6',z.drop(METHODS))
        add('by_model',summary(m[m.method=='Local Plane'],'model'))
        add('common',summary(read('common')).loc[METHODS])
        add('shift',read('rank_shift').groupby('method').agg(rho=('rho','median'),mae=('mae','mean')))
        add('table7',read('clean_auroc').groupby('model').auroc.mean().to_frame('AUROC'))
        outcome=read('classification').pivot_table(index='method',columns='outcome',values='rho',aggfunc='median')
        add('classification',outcome.reindex(METHODS))
        add('table8',pd.DataFrame({'rho':[z.loc['Local Plane','rho']]+
            [outcome.get(k,pd.Series(dtype=float)).get(method,np.nan) for method in ('Local Plane','Observed') for k in ('flip','auc_drop')]},
            index=['S vs D','S vs F','S vs AUROC drop','D vs F','D vs AUROC drop']))
        rows=[]
        for metric in ('rho','overlap'):
            wide=m.pivot(index=['model','path'],columns='method',values=metric)
            for method in wide:
                baseline='Local Plane' if method in METHODS else 'Matched'
                if baseline==method:continue
                diff=(wide[baseline]-wide[method]).dropna().round(12)
                rows.append([baseline,method,metric,diff.median(),(diff>0).sum(),(diff==0).sum(),(diff<0).sum()])
        add('paired',pd.DataFrame(rows,columns=['base','alternative','metric','median','wins','ties','losses']).set_index(['base','alternative','metric']))
    for key,frames in tables.items():save(key,pd.concat(frames,axis=1))

if __name__=='__main__':run()
