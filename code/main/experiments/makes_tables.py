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
    def fmt(x):
        if pd.isna(x):return '--'
        if isinstance(x,str):
            if x.startswith('$') and x.endswith('$'):return x
            return x.replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
        if isinstance(x,(int,np.integer)):return str(x)
        return f'{x:.4f}'

    def emit(name,panels):
        lines=[]
        for title,df in panels:
            lines.extend([r'\par\noindent\textbf{'+fmt(title)+r'}\par',
                          r'\begin{tabular}{l'+'r'*(len(df.columns)-1)+'}',r'\hline'])
            for row in [df.columns,*df.itertuples(index=False,name=None)]:
                lines.append(' & '.join(map(fmt,row))+r' \\')
            lines.extend([r'\hline',r'\end{tabular}',r'\par'])
        (out/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    s=read('metrics_summary')
    c=read('classification_summary')
    if not all(frame.study.eq('main').all() for frame in (s,c)):raise ValueError(MAIN)
    metrics={'variance':'Var','normalized_change':'RMS'}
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
    for value,title,unit in [('rho',r'A. Spearman $\rho$',r'$\rho$'),('overlap','B. Overlap@3 (%)','(%)')]:
        fields={}
        for outcome,short in metrics.items():
            for target,tag in [(MIMIC,'MIMIC'),(NIH,'NIH')]:
                selection=s[(s.target==target)&(s.cohort=='full')&(s.outcome==outcome)]
                fields[f'{tag} {short} {unit}']=selection.set_index('method').loc[METHODS,value]
        frame=pd.DataFrame(fields)
        if value=='overlap':frame*=100
        panels.append((title,frame.rename_axis('Method').reset_index()))
    emit('table3_prediction',panels)

    d=d[(d.method==METHODS[-1])&(d.cohort=='full')&(d.outcome=='variance')].set_index(['baseline','target'])
    rows=[]
    for baseline in METHODS[1:3]:
        pair=d.loc[baseline].loc[[MIMIC,NIH]]
        wtl=pair[['wins','ties','losses']].astype(int).astype(str).agg('/'.join,axis=1)
        rows.append(['Proposed vs '+baseline,*pair.median_delta,*wtl])
    paired=pd.DataFrame(rows,columns=['Comparison',r'MIMIC $\Delta\rho$',r'NIH $\Delta\rho$','MIMIC W/T/L','NIH W/T/L'])
    groups=[(MIMIC,'full'),(NIH,'full'),(MIMIC,'common7'),(NIH,'common7'),(NIH,'nih_only7')]
    labels=['MIMIC full 13','NIH full 14','MIMIC common 7','NIH common 7','NIH only 7']
    scores=s[(s.method==METHODS[-1])&(s.outcome=='variance')].set_index(['target','cohort'])
    proposed=shift[shift.method==METHODS[-1]].set_index(['target','cohort'])
    fixed=shift[shift.method==METHODS[1]].set_index(['target','cohort'])
    transfer=pd.DataFrame({r'Variance $\rho$':scores.rho,r'Shift $\rho$':proposed.shift_rho,
                           'Valid models':proposed.valid_models,'Fixed MAE':fixed.shift_mae,
                           'Proposed MAE':proposed.shift_mae}).loc[groups]
    transfer.insert(0,'Evaluation set',labels)
    emit('table4_transfer',[('A. Paired differences in margin variance rankings',paired),
                            ('B. Rank shifts and transfer to new findings',transfer)])

    methods=[*METHODS,'Observed Variance','Observed RMS']
    fields={'flip':r'Flip $\rho$','correct_to_wrong':r'Correct$\to$Wrong $\rho$',
            'auc_drop':r'$\Delta$AUROC $\rho$','relative_drop':r'Relative $\Delta$AUROC $\rho$'}
    cls=[]
    for target,title in [(MIMIC,'A. MIMIC Test'),(NIH,'B. NIH Test')]:
        y=c[(c.target==target)&(c.cohort=='full')]
        panel=y.pivot(index='method',columns='outcome',values='rho').loc[methods,list(fields)]
        cls.append((title,panel.rename(columns=fields).rename_axis('Method').reset_index()))
    emit('table5_classification',cls)

if __name__=='__main__':
    if not (MAIN/'report.json').is_file():raise SystemExit('Run analysis.py first.')
    run()
