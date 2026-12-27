from pathlib import Path
import glob
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

out=Path('results/purity_exploration')
tiles=pd.concat([pd.read_csv(p,dtype={'tile_id':str}) for p in sorted(glob.glob('tile_signature_matrix/tiles_signature_matrix_*.csv')) if not p.endswith('_cohort.csv')],ignore_index=True)
assert not tiles.duplicated(['patient_id','tile_id']).any()
a=pd.read_csv('results/phase1_ridge/cv_predictions.csv',dtype={'tile_id':str})
b=pd.read_csv('results/phase2_abmil/cv_predictions.csv',dtype={'tile_id':str})
keys=['patient_id','tile_id','target']
assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
d=a.rename(columns={'mu_pred':'ridge'}).merge(b[keys+['mu_pred','outer_fold','y_true']].rename(columns={'mu_pred':'abmil','outer_fold':'abmil_fold','y_true':'abmil_true'}),on=keys,validate='one_to_one')
assert len(d)==len(a)==len(b) and (d.outer_fold==d.abmil_fold).all() and np.allclose(d.y_true,d.abmil_true)
d=d.merge(tiles[['patient_id','tile_id','tile_purity']],on=['patient_id','tile_id'],validate='many_to_one',indicator=True)
assert (d['_merge']=='both').all() and d[['tile_purity','y_true','ridge','abmil']].notna().all().all()
assert d.groupby('patient_id').outer_fold.nunique().eq(1).all()
d['purity_baseline']=np.nan
for (target,fold),test in d.groupby(['target','outer_fold']):
 train=d[(d.target==target)&(d.outer_fold!=fold)]
 assert set(train.patient_id).isdisjoint(test.patient_id)
 m=LinearRegression().fit(train[['tile_purity']],train.y_true)
 d.loc[test.index,'purity_baseline']=m.predict(test[['tile_purity']])
assert d.purity_baseline.notna().all()
d[keys+['outer_fold','tile_purity','y_true','ridge','abmil','purity_baseline']].to_csv(out/'baseline_predictions.csv',index=False)
rows=[]
for cutoff in [0.3,0.6,0.8]:
 for (target,patient),g in d[d.tile_purity>=cutoff].groupby(['target','patient_id']):
  if len(g)<5:continue
  if any(np.std(g[c])<1e-12 for c in ['y_true','ridge','abmil','purity_baseline']):continue
  row={'cutoff':cutoff,'target':target,'patient_id':patient,'n_tiles':len(g)}
  for col in ['purity_baseline','ridge','abmil']:row[col+'_r']=pearsonr(g.y_true,g[col]).statistic
  rows.append(row)
p=pd.DataFrame(rows);p.to_csv(out/'baseline_rich_per_patient.csv',index=False)
rng=np.random.default_rng(42); results=[]
for (cutoff,target),g in p.groupby(['cutoff','target']):
 row={'cutoff':cutoff,'target':target,'patients':len(g),'tiles':int(g.n_tiles.sum()),'median_tiles':float(g.n_tiles.median())}
 indices=rng.integers(0,len(g),size=(10000,len(g)))
 for col in ['purity_baseline_r','ridge_r','abmil_r']:
  x=g[col].to_numpy(); row[col]=x.mean(); row[col+'_lo'],row[col+'_hi']=np.quantile(x[indices].mean(axis=1),[.025,.975])
 for col in ['ridge_r','abmil_r']:
  x=(g[col]-g.purity_baseline_r).to_numpy();row[col+'_minus_baseline']=x.mean();row[col+'_minus_baseline_lo'],row[col+'_minus_baseline_hi']=np.quantile(x[indices].mean(axis=1),[.025,.975])
 results.append(row)
s=pd.DataFrame(results);s.to_csv(out/'baseline_rich_summary.csv',index=False)
print(s[['cutoff','target','patients','tiles','median_tiles','purity_baseline_r','ridge_r','abmil_r','ridge_r_minus_baseline','ridge_r_minus_baseline_lo','ridge_r_minus_baseline_hi']].round(3).to_string(index=False))
matched=[]
for cutoff in [0.6,0.8]:
 for (target,patient),subset in p[p.cutoff==cutoff].groupby(['target','patient_id']):
  alltiles=d[(d.target==target)&(d.patient_id==patient)]
  row={'cutoff':cutoff,'target':target,'patient_id':patient,'all_n_tiles':len(alltiles),'rich_n_tiles':int(subset.n_tiles.iloc[0])}
  for col in ['purity_baseline','ridge','abmil']:
   row[col+'_all_r']=pearsonr(alltiles.y_true,alltiles[col]).statistic
   row[col+'_rich_r']=float(subset[col+'_r'].iloc[0])
  matched.append(row)
m=pd.DataFrame(matched);m.to_csv(out/'rich_matched_per_patient.csv',index=False)
print('\nMatched patients, all tiles vs rich tiles')
for (cutoff,target),g in m.groupby(['cutoff','target']):
 print(cutoff,target,len(g),round(g.ridge_all_r.mean(),3),round(g.ridge_rich_r.mean(),3),round(g.abmil_all_r.mean(),3),round(g.abmil_rich_r.mean(),3))
