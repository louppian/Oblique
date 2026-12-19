"""Reproduce the exploratory NIH -> MIMIC comparisons from committed aggregate CSVs."""
import pandas as pd
import numpy as np
from common import ROOT,PILOT,NIH,MIMIC,METHODS
import section54_rankings as ranking
import section55_generalization as generalization

def run():
    def read(name):return pd.read_csv(ROOT/'tmp'/(name+'.csv'),float_precision='round_trip')
    key=['model','path','item']
    d=read('path_covariance_scores')
    if set(d.source)!={NIH} or set(d.target)!={MIMIC}:raise ValueError('pilot source')
    r=read('results/mimic_test/rankings')
    for f in [r,read('results/mimic_test/observed')[key+['variance','normalized_change','flip','correct_to_wrong']],
              read('covariance_scores')[key+['clean_variance','noise_variance']]]:
        d=d.merge(f,on=key,validate='1:1')
    if len(d)!=585:raise ValueError('incomplete pilot')
    d=d.rename(columns={'clean_variance':METHODS[1],'displacement_var':METHODS[3],
                        'trajectory':'Trajectory','pair':'Pair'})
    d['relative_drop']*=100
    d['Endpoint Variance']=d[METHODS[1]]+d.noise_variance
    d[METHODS[2]]=d.groupby(['model','item'])[METHODS[3]].transform('mean')
    methods=METHODS+['Image Component','Reference Projection','Direct Displacement','Global Plane',
                     'Local Plane','Endpoint Variance','Trajectory','Pair']
    metrics,overall,shift=ranking.run(PILOT,d.assign(study='pilot',cohort='full'),methods,True)
    generalization.run(PILOT,metrics)
    print(overall.pivot(index='method',columns='outcome',values='rho').round(4).to_string())
    from table import run as tables
    tables(PILOT,pilot=True)
    return overall,shift

if __name__=='__main__':run()
