import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
rows=[]
for p in sorted(glob.glob('results/additional_signatures/spot_tables/*.csv')):
 d=pd.read_csv(p);patient=Path(p).stem
 cols=['tumor_fraction','n_genes_detected','total_counts','FMRP_score','FMRP_bulk_up_module_score','FMRP_bulk_down_module_score','FMRP_all_up_module_score','FMRP_all_down_module_score']
 if not set(cols)<=set(d.columns): raise ValueError(f'{p} missing columns')
 d=d[d.tumor_fraction>=0.5].dropna(subset=cols).copy()
 if len(d)<30:continue
 d['FMRP_bulk_updown_module']=d.FMRP_bulk_up_module_score-d.FMRP_bulk_down_module_score
 d['FMRP_all_updown_module']=d.FMRP_all_up_module_score-d.FMRP_all_down_module_score
 for c in ['FMRP_score','FMRP_bulk_up_module_score','FMRP_bulk_updown_module','FMRP_all_updown_module']:
  rows.append(dict(patient=patient,n=len(d),score=c,genes_rho=spearmanr(d[c],d.n_genes_detected).statistic,counts_rho=spearmanr(d[c],d.total_counts).statistic,purity_rho=spearmanr(d[c],d.tumor_fraction).statistic))
p=pd.DataFrame(rows);p.to_csv('results/depth_exploration/fmrp16_per_patient.csv',index=False)
s=p.groupby('score').agg(patients=('patient','nunique'),spots=('n','sum'),genes_mean=('genes_rho','mean'),genes_median=('genes_rho','median'),counts_mean=('counts_rho','mean'),purity_mean=('purity_rho','mean'),purity_median=('purity_rho','median'));s.to_csv('results/depth_exploration/fmrp16_summary.csv');print(s.round(3).to_string())
