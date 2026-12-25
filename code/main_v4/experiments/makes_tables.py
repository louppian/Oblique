"""LaTeX panels for outline v4.6, from full-precision analysis CSVs."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MAIN=ROOT/'outputs'


def read(key,**kwargs):
    return pd.read_csv(MAIN/(key+'.csv'),**kwargs)


def fmt(x):
    if pd.isna(x):return '---'
    if isinstance(x,str):
        if x.startswith('$') and x.endswith('$'):return x
        return x.replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
    return f'{x:.4f}' if isinstance(x,float) else str(x)


def number(x,bold=False,signed=False):
    if pd.isna(x):return '---'
    value=f'{x:+.4f}' if signed else f'{x:.4f}'
    return r'\textbf{'+value+'}' if bold else value


def highlight(frame):
    """Bold the largest value in each column before rounding."""
    result={}
    for name,values in frame.items():
        maximum=values.max()
        result[name]=[number(x,x==maximum) for x in values]
    return pd.DataFrame(result,index=frame.index).rename_axis('Method').reset_index()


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
    methods,train=settings['methods'],settings['train_methods']
    mimic,nih=settings['mimic'],settings['nih']
    targets={mimic:'MIMIC',nih:'NIH'}
    s=read('metrics_summary')
    c=read('classification_summary')
    if not all(frame.study.eq('main').all() for frame in (s,c)):raise ValueError(MAIN)
    (ROOT/'tables').mkdir(exist_ok=True,parents=True)

    model=read('models')
    model=model.set_index(model.Model.str.lower()).loc[settings['models']]
    model.columns=['Model','Image encoder','Text encoder','Dimension','Input']
    datasets=read('datasets').set_index('target').loc[[settings['train'],mimic,nih]]
    datasets.insert(0,'Dataset',['MIMIC Train','MIMIC Test','NIH Test'])
    for key in ['patients','studies','images']:
        datasets[key]=datasets[key].map(lambda n:'---' if pd.isna(n) else f'{int(n):,}')
    datasets['role']=datasets.role.replace({'Estimation':'Geometry and estimation'})
    datasets.columns=['Dataset','Patients','Studies','Images','Role']
    emit('table1_models',[('A. Model architecture',model,'lllrr'),('B. Dataset splits [7,8]',datasets,'lrrrl')])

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
    full=s[s.cohort=='full'].set_index(['outcome','target','method'],verify_integrity=True).sort_index()
    for value,title,unit in [('rho',r'A. Spearman $\rho$',r'$\rho$'),('overlap','B. Overlap@3 (%)','(%)')]:
        columns={}
        for outcome,short in [('variance','Var'),('normalized_change','RMS')]:
            for target,tag in targets.items():
                columns[f'{tag} {short} {unit}']=full[value].loc[(outcome,target)].loc[methods]
        frame=pd.DataFrame(columns)
        if value=='overlap':frame*=100
        panels.append((title,highlight(frame),'lrrrr'))
    emit('table3_prediction',panels)

    d=read('paired_summary')
    pairs=d[d.cohort=='full'].set_index(['target','outcome','baseline','method'],verify_integrity=True)
    rows=[]
    for outcome,baseline,method in zip(['variance','flip','auc_drop'],train,methods,strict=True):
        first,second=[baseline],[method]
        for target in targets:
            pair=pairs.loc[(target,outcome,baseline,method),:]
            a,b=pair.train_rho,pair.test_rho
            first.extend([number(a,a>b),'---'])
            second.extend([number(b,b>a),number(pair.median_delta,signed=True)])
        rows.extend([first,second])
    paired=pd.DataFrame(rows,columns=['Prediction',r'MIMIC $\rho$',r'MIMIC $\Delta\rho$',r'NIH $\rho$',r'NIH $\Delta\rho$'])

    index=['target','cohort']
    shift=read('shift_summary')
    def variance(df):
        return df[(df.method==methods[0])&(df.outcome=='variance')].set_index(index,verify_integrity=True)
    scores=variance(s)
    proposed=variance(shift)
    counts=read('rankings',usecols=[*index,'item']).groupby(index)['item'].nunique()
    groups=[(mimic,'full'),(nih,'full'),(mimic,'common7'),(nih,'common7'),(nih,'nih_only7')]
    tags={'full':'full','common7':'common','nih_only7':'only'}
    transfer=pd.DataFrame({r'Variance $\rho$':scores.rho,r'Shift $\rho$':proposed.shift_rho,
                           'Valid models':proposed.valid_models.astype(int).astype(str)+'/'+str(len(settings['models'])),
                           'Fixed MAE':proposed.fixed_mae,'Proposed MAE':proposed.shift_mae}).loc[groups]
    transfer.insert(0,'Evaluation set',[f'{targets[q]} {tags[h]} {counts.loc[(q,h)]}' for q,h in groups])
    emit('table4_transfer',[('A. Effect of including clean test margins',paired,'lrrrr'),
                            ('B. Rank shifts and transfer to new findings',transfer,'lrrrrr')])

    fields={'flip':r'Flip $\rho$','correct_to_wrong':r'Correct$\to$Wrong $\rho$',
            'auc_drop':r'$\Delta$AUROC $\rho$','relative_drop':r'Relative $\Delta$AUROC $\rho$'}
    panels=[]
    for target,title in [(mimic,'A. MIMIC Test'),(nih,'B. NIH Test')]:
        y=c[(c.target==target)&(c.cohort=='full')]
        panel=y.pivot(index='method',columns='outcome',values='rho').loc[methods,list(fields)]
        panels.append((title,highlight(panel.rename(columns=fields)),'lrrrr'))
    emit('table5_classification',panels)


if __name__=='__main__':
    if not (MAIN/'report.json').is_file():raise SystemExit('Run analysis.py first.')
    run()
