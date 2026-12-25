"""LaTeX panels for outline v5, from full-precision analysis CSVs."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MAIN=ROOT/'outputs'


def read(key,**kwargs):
    return pd.read_csv(MAIN/(key+'.csv'),float_precision='round_trip',**kwargs)


def indexed(df,keys):
    frame=df.set_index(keys)
    if not frame.index.is_unique:raise ValueError(f'Duplicate entries for {keys}')
    return frame


def fmt(x):
    if pd.isna(x):return '---'
    if isinstance(x,str):
        if x.startswith('$') and x.endswith('$'):return x
        return x.replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
    return f'{x:.4f}' if isinstance(x,float) else str(x)


def number(x,bold=False,signed=False):
    if pd.isna(x):return '---'
    if abs(x)<=1e-12:x=0.
    value=f'{x:+.4f}' if signed and x else f'{x:.4f}'
    return r'\textbf{'+value+'}' if bold else value


def highlight(frame):
    """Bold the largest value in each column before rounding."""
    result={}
    for name,values in frame.items():
        maximum=values.max()
        result[name]=[number(x,x==maximum) for x in values]
    return pd.DataFrame(result,index=frame.index).rename_axis('Prediction (images + name)').reset_index()


def emit(name,panels):
    lines=[]
    for title,df,alignment in panels:
        lines.extend([r'\par\noindent\textbf{'+fmt(title)+r'}\par',
                      r'\begin{tabular}{'+alignment+'}',r'\hline'])
        for row in [df.columns,*df.itertuples(index=False,name=None)]:
            lines.append(' & '.join(map(fmt,row))+r' \\')
        lines.extend([r'\hline',r'\end{tabular}',r'\par'])
    (ROOT/'tables'/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')


def run():
    settings=json.loads((MAIN/'report.json').read_text(encoding='utf8'))
    if settings['outline']!='5':raise ValueError('Expected v5 outputs')
    methods=settings['methods']
    outcomes=dict(zip(settings['outcomes'],['Margin change variance','Decision flip rate','AUROC drop'],strict=True))
    display=dict(zip(methods,outcomes.values(),strict=True))
    mimic,nih=settings['mimic'],settings['nih']
    targets={mimic:'MIMIC',nih:'NIH'}
    s=read('metrics_summary')
    c=read('classification_summary')
    if not all(frame.study.eq('main').all() for frame in (s,c)):raise ValueError(MAIN)
    (ROOT/'tables').mkdir(exist_ok=True,parents=True)

    model=read('models')
    model=model.set_index(model.Model.str.lower()).loc[settings['models']]
    model.columns=['Model','Image encoder','Text encoder','Dimension','Input']
    model.loc['biovil-t','Text encoder']='CXR-BERT family'
    model['Selection rationale']=model.index.map({
        'chexzero':'Global CLIP model','biovil':'Medical text and single-image training',
        'biovil-t':'Single-image inference after temporal training',
        'cxr-clip-r50':'CNN with CXR-CLIP training','cxr-clip-swint':'Transformer with CXR-CLIP training'})
    datasets=read('datasets').set_index('target').loc[[settings['train'],mimic,nih]]
    images=datasets.images.to_dict()
    datasets.insert(0,'Dataset',['MIMIC Train','MIMIC Test','NIH Test'])
    for key in ['patients','studies','images']:
        datasets[key]=datasets[key].map(lambda n:'---' if pd.isna(n) else f'{int(n):,}')
    datasets['role']=datasets.role.replace({'Estimation':'Geometry and estimation'})
    datasets.columns=['Dataset','Patients','Studies','Images','Role']
    emit('table1_models',[('A. Model architecture and rationale for selection',model,'lllrrl'),('B. Dataset splits [7,8]',datasets,'lrrrl')])

    # The outline groups paths by corruption type, independently of cache order.
    paths={
        'gaussian':('Continuous noise',r'(1-\lambda)X+\lambda G','Gaussian noise'),
        'uniform':('Continuous noise',r'(1-\lambda)X+\lambda U','Uniform noise'),
        'salt_and_pepper':('Binary',r'(1-M_\lambda)X+M_\lambda B','Random binary image'),
        'contrast_increase':('Binary',r'C(\alpha(X-\bar X)+\bar X)','Image-dependent binary pattern'),
        'grid_pattern':('Periodic',r'(1-\lambda)X+\lambda[\frac12+\frac14(\cos(2\pi x/32+\psi_x)+\cos(2\pi y/32+\psi_y))]','Periodic grid'),
        'downscaling':('Solid',r'R_S(R_s(X))','Downsampled gray'),
        'contrast_decrease':('Solid',r'(1-\lambda)(X-\bar X)+\bar X','Image mean gray'),
        'brightness_increase':('Solid',r'C(X+\lambda)','White'),
        'brightness_decrease':('Solid',r'C(X-\lambda)','Black')}
    if set(settings['paths'])!=set(paths):raise ValueError('Unexpected corruption paths')
    def label(key):
        return {'salt_and_pepper':'Salt-and-pepper','grid_pattern':'Grid'}.get(key,key.replace('_',' ').capitalize())
    rows=[]
    for path,(group,formula,limit) in paths.items():
        ref=settings['references'][path]
        rows.append([group,label(path),'$'+formula+'$',limit,'S&P' if ref=='salt_and_pepper' else label(ref)])
    paths=pd.DataFrame(rows,columns=['Group','Corruption','Transformation','Limit','Expected reference'])
    emit('table2_corruptions',[('Corruption paths and expected convergence directions',paths,'lllll')])

    panels=[]
    full=indexed(s[s.cohort=='full'],['outcome','target','method']).sort_index()
    for value,title,unit in [('rho',r'A. Spearman $\rho$',r'$\rho$'),('overlap','B. Overlap@3 (%)','(%)')]:
        columns={}
        for outcome,short in [('variance','Var'),('normalized_change','RMS')]:
            for target,tag in targets.items():
                columns[f'{tag} {short} {unit}']=full[value].loc[(outcome,target)].loc[methods]
        frame=pd.DataFrame(columns)
        if value=='overlap':frame*=100
        panels.append((title,highlight(frame.rename(index=display)),'lrrrr'))
    emit('table3_prediction',panels)

    # Table 4A: pair 2-1 and 3-2 within each model and path before taking medians.
    index=['target','cohort']
    counts=read('rankings',usecols=[*index,'item']).groupby(index)['item'].nunique()
    pairs=indexed(read('paired_summary'),index+['outcome','reference','input'])
    rows=[]
    for target,tag in targets.items():
        for outcome,title in outcomes.items():
            image=pairs.loc[(target,'full',outcome,1,2)]
            values=[image.baseline_rho,image.rho]
            label_delta='---'
            if outcome=='auc_drop':
                label=pairs.loc[(target,'full',outcome,2,3)]
                if abs(image.rho-label.baseline_rho)>1e-12:raise ValueError('Unmatched input 2')
                values.append(label.rho)
                label_delta=number(label.median_delta,bold=True,signed=True)
            best=max(values)
            if len(values)==2:values.append(float('nan'))
            rows.append([tag if outcome=='variance' else '',title,
                         *(number(v,v==best) for v in values),number(image.median_delta,signed=True),label_delta])
    columns=['Dataset','Outcome',r'1. Name $\rho$',r'2. Add images $\rho$',r'3. Add labels $\rho$',
             r'$\Delta\rho_{2,1}$',r'$\Delta\rho_{3,2}$']
    paired=pd.DataFrame(rows,columns=columns)

    shift=read('shift_summary')
    def variance(df):
        return indexed(df[(df.method==methods[0])&(df.outcome=='variance')],index)
    scores=variance(s)
    proposed=variance(shift)
    groups=[(mimic,'full'),(nih,'full'),(mimic,'common7'),(nih,'common7'),(nih,'nih_only7')]
    tags={'full':'full','common7':'common','nih_only7':'only'}
    transfer=pd.DataFrame({r'Variance $\rho$':scores.rho,r'Shift $\rho$':proposed.shift_rho,
                           'Valid models':proposed.valid_models.astype(int).astype(str)+'/'+str(len(settings['models'])),
                           'Fixed MAE':proposed.fixed_mae,'Proposed MAE':proposed.shift_mae}).loc[groups]
    transfer.insert(0,'Evaluation set',[f'{targets[q]} {tags[h]} {counts.loc[(q,h)]}' for q,h in groups])
    # Tables 4C and 4D use only the two label-free predictions.
    def compare(row,bold=True):
        a,b=row.baseline_rho,row.rho
        return [number(a,bold and a>b),number(b,bold and b>a),number(row.median_delta,signed=True)]

    rows=[]
    for q,h in groups[2:]:
        for outcome,title in outcomes.items():
            pair=pairs.loc[(q,h,outcome,1,2)]
            rows.append([f'{targets[q]} {tags[h]} {counts.loc[(q,h)]}',title,*compare(pair),
                         f'{int(pair.improved)} / {int(pair.tied)} / {int(pair.worse)}'])
    subsets=pd.DataFrame(rows,columns=['Set','Outcome',r'Name $\rho$',r'Images + name $\rho$',
                                      r'$\Delta\rho$','Up / equal / down'])
    per_model=indexed(read('paired_by_model'),index+['outcome','reference','input','model'])
    rows=[]
    for m in settings['models']:
        row=[model.loc[m,'Model']]
        for outcome in ['variance','flip']:
            row.extend(compare(per_model.loc[(nih,'nih_only7',outcome,1,2,m)],bold=False))
        rows.append(row)
    by_model=pd.DataFrame(rows,columns=['Model',r'Var 1 $\rho$',r'Var 2 $\rho$',r'Var $\Delta\rho$',
                                       r'Flip 1 $\rho$',r'Flip 2 $\rho$',r'Flip $\Delta\rho$'])
    emit('table4_transfer',[('A. Contributions of clean images and labels to finding-level rankings',paired,'llrrrrr'),
                            ('B. Rank shifts and transfer to new findings',transfer,'lrrrrr'),
                            ('C. Common and NIH-only findings',subsets,'llrrrl'),
                            ('D. NIH-only findings by model',by_model,'lrrrrrr')])

    fields={'flip':r'Flip $\rho$','correct_to_wrong':r'Correct$\to$Wrong $\rho$',
            'auc_drop':r'$\Delta$AUROC $\rho$','relative_drop':r'Relative $\Delta$AUROC $\rho$'}
    panels=[]
    for target,title in [(mimic,'A. MIMIC Test'),(nih,'B. NIH Test')]:
        y=c[(c.target==target)&(c.cohort=='full')]
        panel=y.pivot(index='method',columns='outcome',values='rho').loc[methods,list(fields)]
        panels.append((title,highlight(panel.rename(index=display,columns=fields)),'lrrrr'))
    emit('table5_classification',panels)

    # Section 6.2 counts image/condition combinations per model before cache reuse.
    stages=len(settings['paths'])*settings['intermediate_steps']
    cost=[['Clean embeddings and labels','Used','Used'],['Clean AUROC','Measured','Measured'],
          ['Train corruption statistics','Unneeded','Required'],
          ['Generate and encode corrupted images','Each stage','Omitted'],
          ['Corrupted AUROC','Measured','Estimated from pair probabilities']]
    for q,tag in targets.items():
        cost.append([tag+' Test additional encodings',f'{stages*images[q]:,}','0'])
    cost=pd.DataFrame(cost,columns=['Item','Direct evaluation','Clean-label prediction'])
    emit('encoding_cost',[('Additional test encodings per model before cache reuse',cost,'lll')])


if __name__=='__main__':
    if not (MAIN/'report.json').is_file():raise SystemExit('Run analysis.py first.')
    run()
