"""LaTeX panels from settings and full-precision analysis CSVs."""
import numpy as np
import pandas as pd
from common import MAIN,PILOT,MODELS,METHODS,PATHS,MIMIC,NIH,REFERENCE

def run(folder=MAIN,pilot=False):
    out=folder/'tables'
    out.mkdir(exist_ok=True,parents=True)
    def read(key):return pd.read_csv(folder/(key+'.csv'))
    def emit(name,panels):
        lines=[]
        for title,df in panels:
            lines.extend([r'\par\noindent\textbf{'+title.replace('%',r'\%')+r'}\par',
                          r'\begin{tabular}{l'+'r'*(len(df.columns)-1)+'}',r'\hline'])
            for row in [df.columns,*df.itertuples(index=False,name=None)]:
                def fmt(x):
                    if isinstance(x,str):return x.replace('_',r'\_').replace('%',r'\%')
                    if pd.isna(x):return '--'
                    if isinstance(x,(int,np.integer)):return str(x)
                    return f'{x:.4f}'
                lines.append(' & '.join(map(fmt,row))+r' \\')
            lines.extend([r'\hline',r'\end{tabular}',r'\par'])
        (out/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    s=read('metrics_summary')
    c=read('classification_summary')
    shift=read('shift_summary').query("outcome=='variance'")
    results=pd.concat([s,c])
    if not results.study.eq('pilot' if pilot else 'main').all():raise ValueError(folder)
    def panel(data,methods,fields,value='rho'):
        z=data.pivot(index='method',columns='outcome',values=value).loc[methods,list(fields)]
        if value=='overlap':z*=100
        return z.rename(columns=fields).reset_index()
    metrics={'variance':'Var','normalized_change':'RMS'}
    cl={'flip':'Flip','correct_to_wrong':'C to W','auc_drop':'Drop','relative_drop':'Relative'}
    if pilot:
        title=r'Pilot study: NIH Test $\to$ MIMIC Test'
        emit('pilot_table_p1',[(title,panel(results,METHODS,{**metrics,**cl}))])
        d=read('rank_shift').query("outcome=='variance'")
        p=d.pivot(index='model',columns='method',values='mae').loc[MODELS,[METHODS[1],METHODS[-1]]]
        p.columns=['Fixed','Proposed']
        p['Shift rho']=d[d.method==METHODS[-1]].set_index('model').rho
        p.loc['Median']=p.median()
        emit('pilot_table_p2',[(title,p.reset_index())])
        return
    from models.image_encoder import SIZES,DIMS,canonical
    arch=['ViT-B/32','ResNet-50','R50+Transformer','ResNet-50','Swin-T']
    text=['CLIP','CXR-BERT','CXR-BERT','BioClinicalBERT','BioClinicalBERT']
    model=pd.DataFrame([[canonical(m),a,t,DIMS[canonical(m)],SIZES[canonical(m)]] for m,a,t in zip(MODELS,arch,text)],
                       columns=['Model','Image','Text','Dim','Input'])
    emit('table1_models',[('Models',model),('Datasets',read('datasets'))])
    formulas=[r'(1-\lambda )X+\lambda G',r'(1-\lambda )X+\lambda U',r'(1-M_\lambda )X+M_\lambda B',
        r'(1-\lambda )X+\lambda [\frac12+\frac14\sum_{j=x,y}\cos(2\pi j/32+\psi_j)]',
        r'R_S(R_{s_k}(X))',r'C(\alpha_k(X-\bar X)+\bar X)',r'(1-\lambda )(X-\bar X)+\bar X',
        r'C(X+\lambda )',r'C(X-\lambda )']
    paths=pd.DataFrame([[p,'$'+f+'$',REFERENCE[p]] for p,f in zip(PATHS,formulas)],
                       columns=['Path','Transformation','Reference'])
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
    d=read('paired_summary')
    d=d[(d.method==METHODS[-1])&(d.cohort=='full')&(d.outcome=='variance')&d.baseline.isin(METHODS[1:3])]
    z=shift[shift.method==METHODS[-1]].merge(shift[shift.method==METHODS[1]][['target','cohort','shift_mae']],
        on=['target','cohort'],suffixes=('','_fixed'))
    z=z.merge(s[(s.method==METHODS[-1])&(s.outcome=='variance')][['target','cohort','rho']],on=['target','cohort'])
    emit('table4_transfer',[('Paired differences',d[['target','baseline','median_delta','wins','ties','losses']]),
        ('Transfer',z[['target','cohort','rho','shift_rho','valid_models','shift_mae_fixed','shift_mae']].rename(
        columns={'valid_models':'N','shift_mae_fixed':'Fixed','shift_mae':'MAE','shift_rho':'Shift'}))])
    emit('table5_classification',cls)

if __name__=='__main__':run()
