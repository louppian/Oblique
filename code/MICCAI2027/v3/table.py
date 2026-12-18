from pathlib import Path
import pandas as pd

root=Path(__file__).parent/'results'
def read(key):return pd.read_csv(root/f'{key}.csv')
def table(i,f):
    f.to_csv(root/f'table{i}.csv')
    print(f.to_latex(escape=True))

names=['CheXzero','BioViL','BioViL-T','CXR-CLIP-R50','CXR-CLIP-SwinT']
f=read('concentration')
models=f.model.unique()
t=f.pivot(index='model',columns='reference',values='R').loc[models,f.reference.unique()[:5]]
t.columns=['Gaussian','Uniform','S&P','Grid','Gray']
t.index=pd.Index(names,name='Model')
table(1,t.map('{:.4f}'.format))
q=read('orthogonality').groupby('model')[['global_angle','local_angle','global_projection','projection']].mean().loc[models]
q.columns=['Global (deg)','Local (deg)','Global proj.','Local proj.']
q.index=t.index
table(2,q.map('{:.4f}'.format))

f=read('metrics')
def cell(g):return f'{g.rho.median():.3f} / {g.overlap.mean():.1%}'
for i,key,cols,methods in [(3,'model',names,f.method.unique()[:5]),(4,'path',['Gaussian','Uniform','S&P','Grid','Down','C+','C-','B+','B-'],f.method.unique()[5:])]:
    rows={}
    for method in methods:
        g=f[f.method==method]
        rows[method]=[cell(g[g[key]==v]) for v in f[key].unique()]
        if i==3:rows[method].append(cell(g))
    if i==3:
        cols=cols+['Overall']
        rows['Chance']=['0 / 21.43%']*len(cols)
    table(i,pd.DataFrame.from_dict(rows,orient='index',columns=cols).rename_axis('Method'))
