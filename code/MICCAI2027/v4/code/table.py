from dataset import ROOT,CLASSES,DISPLAY
import pandas as pd


def run(dataset):
    count=len(CLASSES[dataset])
    root=ROOT/'results'/dataset
    def read(key):return pd.read_csv(root/f'{key}.csv')
    def save(i,f):
        stem=f'table{i}'
        f.to_csv(root/(stem+'.csv'))
        (root/(stem+'.tex')).write_text(f.to_latex(escape=True),encoding='utf8')

    names=['CheXzero','BioViL','BioViL-T','CXR-CLIP-R50','CXR-CLIP-SwinT']
    labels=['Gaussian','Uniform','S&P','Grid','Down','C+','C−','B+','B−']
    f=read('metrics')
    models=f.model.unique()
    paths=f.path.unique()
    q=read('orthogonality').query("item!='No Finding'").groupby('model')[['global_angle','local_angle','global_projection','projection']].mean().loc[models]
    q.columns=['Global (deg)','Local (deg)','Global proj.','Local proj.']
    q.index=pd.Index(names,name='Model')
    save(1,q.map('{:.4f}'.format))
    def cell(g):return f'{g.rho.median():.4f} / {g.overlap.mean():.4%}'
    for i,key,cols,methods in [(2,'model',names,['Clean Margin','Image Component','Reference Projection','Direct Displacement','Global Plane','Local Plane']),(3,'path',labels,['Gaussian Only','Mismatched','Random','Matched'])]:
        rows={}
        for method in methods:
            g=f[f.method==method]
            rows[method]=[cell(g[g[key]==v]) for v in f[key].unique()]+[cell(g)]
        if i==2:rows['Chance']=[f'0.0000 / {3/count:.4%}']*(len(names)+1)
        t=pd.DataFrame.from_dict(rows,orient='index',columns=cols+['Overall'])
        save(i,t.rename_axis('Method') if i==2 else t.T.rename_axis('Path'))

    a=read('association').query('n==@count').set_index(['path','model','basis'])
    rows=[]
    for path,label in zip(paths,labels):
        for model,name in zip(models,names):
            row=[label,name]
            for key in ['global','local']:
                g=a.loc[(path,model,key)]
                row.extend([f'{g.rho:.4f}','<0.0001' if g.p<.0001 else f'{g.p:.4f}'])
            rows.append(row)
    save('S1',pd.DataFrame(rows,columns=['Path','Model','Global rho','Global p','Local rho','Local p']).set_index('Path'))

    c=read('concentration').query("reference not in ['white','black']").copy()
    c['model']=c.model.replace(dict(zip(models,names)))
    for key in ['R','mean_deg','p95_deg']:c[key]=c[key].map('{:.4f}'.format)
    save('S2',c.sort_values('model').set_index('model'))
    r=f.query("method=='Random'").copy()
    r['model']=r.model.replace(dict(zip(models,names)))
    r['path']=r.path.replace(dict(zip(paths,labels)))
    for key in ['rho','rho_sd','overlap','overlap_sd']:
        r[key]=r[key].map(('{:.4%}' if 'overlap' in key else '{:.4f}').format)
    save('S3',r.set_index('model')[['path','rho','rho_sd','overlap','overlap_sd']])
    q=read('association').query('n==@count + 1')
    save('S4',q.groupby('basis').agg(median_rho=('rho',lambda v:f'{v.median():.4f}'),negative=('rho',lambda v:(v<0).sum()),conditions=('rho','size')))

if __name__=='__main__':
    for dataset in CLASSES:run(dataset)
