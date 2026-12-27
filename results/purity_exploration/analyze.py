import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from pathlib import Path
out=Path('results/purity_exploration')
tiles=pd.concat((pd.read_csv(p,dtype={'tile_id':str}) for p in sorted(glob.glob('tile_signature_matrix/tiles_signature_matrix_*.csv')) if not p.endswith('_cohort.csv')),ignore_index=True)
assert not tiles.duplicated(['patient_id','tile_id']).any()
rows=[]
for model,path in [('ridge','results/phase1_ridge/cv_predictions.csv'),('abmil','results/phase2_abmil/cv_predictions.csv')]:
 pred=pd.read_csv(path,dtype={'tile_id':str}); assert not pred.duplicated(['patient_id','tile_id','target']).any()
 merged=pred.merge(tiles,on=['patient_id','tile_id'],validate='many_to_one',indicator=True)
 assert (merged['_merge']=='both').all()
 for target,g in merged.groupby('target'):
  assert np.allclose(g.y_true, g[target+'_signature_score'],equal_nan=True)
  for patient,d in g.groupby('patient_id'):
   d=d[['tile_purity','y_true','mu_pred']].dropna(); n=len(d)
   if n<10:continue
   x=d.tile_purity.to_numpy(); y=d.y_true.to_numpy(); p=d.mu_pred.to_numpy()
   if min(np.std(x),np.std(y),np.std(p))<1e-12:continue
   X=np.column_stack([np.ones(n),x]); yr=y-X@np.linalg.lstsq(X,y,rcond=None)[0]; pr=p-X@np.linalg.lstsq(X,p,rcond=None)[0]
   if min(np.std(yr),np.std(pr))<1e-12:continue
   rows.append(dict(model=model,target=target,patient_id=patient,n_tiles=n,purity_score_spearman=spearmanr(x,y).statistic,purity_score_pearson=pearsonr(x,y).statistic,raw_prediction_r=pearsonr(y,p).statistic,adjusted_prediction_r=pearsonr(yr,pr).statistic,purity_linear_r2=pearsonr(x,y).statistic**2,score_residual_sd=float(np.std(yr,ddof=1))))
df=pd.DataFrame(rows); df.to_csv(out/'per_patient.csv',index=False)
rng=np.random.default_rng(42); summary=[]
for (model,target),g in df.groupby(['model','target']):
 row=dict(model=model,target=target,n_patients=len(g),n_tiles=int(g.n_tiles.sum()))
 for col in ['purity_score_spearman','purity_score_pearson','raw_prediction_r','adjusted_prediction_r','purity_linear_r2']:
  v=g[col].to_numpy(); boot=np.mean(rng.choice(v,size=(10000,len(v)),replace=True),axis=1); row[col+'_mean']=v.mean(); row[col+'_median']=np.median(v); row[col+'_ci_low'],row[col+'_ci_high']=np.quantile(boot,[.025,.975])
 summary.append(row)
s=pd.DataFrame(summary); s.to_csv(out/'summary.csv',index=False)
print('tiles:',len(tiles),'patients:',tiles.patient_id.nunique())
print(s[['model','target','n_patients','n_tiles','purity_score_spearman_median','purity_linear_r2_median','raw_prediction_r_mean','adjusted_prediction_r_mean','adjusted_prediction_r_ci_low','adjusted_prediction_r_ci_high']].round(3).to_string(index=False))
