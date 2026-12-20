"""LaTeX panels from settings and full-precision analysis CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MAIN=ROOT/'outputs'

def run():
    settings=json.loads((MAIN/'report.json').read_text(encoding='utf8'))
    METHODS=settings['methods']
    out=ROOT/'tables'
    out.mkdir(exist_ok=True,parents=True)
    def read(key):return pd.read_csv(MAIN/(key+'.csv'))
    def emit(name,panels):
        lines=[]
        for title,df in panels:
            lines.extend([r'\par\noindent\textbf{'+title.replace('%',r'\%')+r'}\par',
                          r'\begin{tabular}{l'+'r'*(len(df.columns)-1)+'}',r'\hline'])
            for row in [df.columns,*df.itertuples(index=False,name=None)]:
                def fmt(x):
                    if isinstance(x,str):
                        if x.startswith('$') and x.endswith('$'):return x
                        return x.replace('_',r'\_').replace('%',r'\%')
                    if pd.isna(x):return '--'
                    if isinstance(x,(int,np.integer)):return str(x)
                    return f'{x:.4f}'
                lines.append(' & '.join(map(fmt,row))+r' \\')
            lines.extend([r'\hline',r'\end{tabular}',r'\par'])
        (out/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    s=read('metrics_summary')
    c=read('classification_summary')
    if not all(frame.study.eq('main').all() for frame in (s,c)):raise ValueError(MAIN)
    def panel(data,methods,fields):
        z=data.pivot(index='method',columns='outcome',values='rho').loc[methods,list(fields)]
        return z.rename(columns=fields).reset_index()
    metrics={'variance':'Var','normalized_change':'RMS'}
    cl={'flip':'Flip','correct_to_wrong':'C to W','auc_drop':'Drop','relative_drop':'Relative'}
    MIMIC,NIH=settings['mimic'],settings['nih']
    PATHS,REFERENCE=settings['paths'],settings['references']
    shift=read('shift_summary').query("outcome=='variance'")
    model=read('models')
    d=read('paired_summary')
    datasets=read('datasets')
    datasets['studies']=datasets.studies.astype('Int64')
    datasets.columns=['Dataset','Patients','Studies','Images','Role']
    emit('table1_models',[('Models',model),('Datasets',datasets)])
    formulas=[r'(1-\lambda )X+\lambda G',r'(1-\lambda )X+\lambda U',r'(1-M_\lambda )X+M_\lambda B',
        r'(1-\lambda )X+\lambda [\frac12+\frac14\sum_{j=x,y}\cos(2\pi j/32+\psi_j)]',
        r'R_S(R_{s_k}(X))',r'C(\alpha_k(X-\bar X)+\bar X)',r'(1-\lambda )(X-\bar X)+\bar X',
        r'C(X+\lambda )',r'C(X-\lambda )']
    groups=['Continuous','Continuous','Binary','Periodic','Solid','Binary','Solid','Solid','Solid']
    limits=['Gaussian noise','Uniform noise','Random binary','Periodic grid','Downsampled gray',
            'Image-dependent binary','Image mean gray','White','Black']
    paths=pd.DataFrame([[groups[i],p,'$'+formulas[i]+'$',limits[i],REFERENCE[p]] for i,p in enumerate(PATHS)],
                       columns=['Group','Path','Transformation','Limit','Reference']).iloc[[0,1,2,5,3,4,6,7,8]]
    emit('table2_corruptions',[('Corruptions',paths)])
    panels=[]
    for value,title in [('rho','A. Spearman'),('overlap','B. Top 3 (%)')]:
        fields={}
        for outcome,short in metrics.items():
            for target,tag in [(MIMIC,'MIMIC'),(NIH,'NIH')]:
                selection=s[(s.target==target)&(s.cohort=='full')&(s.outcome==outcome)]
                fields[tag+' '+short]=selection.set_index('method').loc[METHODS,value]
        frame=pd.DataFrame(fields)
        if value=='overlap':frame*=100
        panels.append((title,frame.reset_index()))
    cls=[]
    for target in (MIMIC,NIH):
        label='MIMIC Train to '+target.replace('_',' ')
        y=c[(c.target==target)&(c.cohort=='full')]
        cls.extend([(label+' predictors',panel(y,METHODS,cl)),
                    (label+' observed',panel(y,['Observed Variance','Observed RMS'],cl))])
    emit('table3_prediction',panels)
    d=d[(d.method==METHODS[-1])&(d.cohort=='full')&(d.outcome=='variance')&d.baseline.isin(METHODS[1:3])]
    z=shift[shift.method==METHODS[-1]].merge(shift[shift.method==METHODS[1]][['target','cohort','shift_mae']],
        on=['target','cohort'],suffixes=('','_fixed'))
    z=z.merge(s[(s.method==METHODS[-1])&(s.outcome=='variance')][['target','cohort','rho']],on=['target','cohort'])
    emit('table4_transfer',[('Paired differences',d[['target','baseline','median_delta','wins','ties','losses']]),
        ('Transfer',z[['target','cohort','rho','shift_rho','valid_models','shift_mae_fixed','shift_mae']].rename(
        columns={'valid_models':'N','shift_mae_fixed':'Fixed','shift_mae':'MAE','shift_rho':'Shift'}))])
    emit('table5_classification',cls)

if __name__=='__main__':
    if not (MAIN/'report.json').is_file():raise SystemExit('Run analysis.py first.')
    run()
