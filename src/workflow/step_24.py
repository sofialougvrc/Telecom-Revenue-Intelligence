from pathlib import Path
import os,sys,io,json,hashlib,zipfile,itertools
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from scipy.stats import norm
SEED=20261128
BASE=Path(os.environ.get('RELAY_DIAGNOSTIC_OUTPUT',Path.cwd())).resolve()
ASSETS=Path(os.environ.get('RELAY_DIAGNOSTIC_ASSETS',BASE)).resolve()
for name in ['tables','evidence','figures']:(BASE/name).mkdir(parents=True,exist_ok=True)
def save(data,name):pd.DataFrame(data).to_csv(BASE/'tables'/f'{name}.csv',index=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
archive_candidates=sorted((ASSETS/'data').glob('*.zip')) if (ASSETS/'data').exists() else []
ARCHIVE=Path(os.environ['RELAY_ARCHIVE']) if os.environ.get('RELAY_ARCHIVE') else (archive_candidates[0] if len(archive_candidates)==1 else None)
if ARCHIVE is None:raise FileNotFoundError('Put the original ZIP in data/ or set RELAY_ARCHIVE to its portable path.')
archive_hash=sha(ARCHIVE)
assert archive_hash=='88d34730eca68789734477a5adc05067d41435b414fbaca53cf5c9e5ed7181c7','Unexpected source archive'
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    r,c=[pd.read_csv(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('/'+f))))) for f in ['Record.csv','Client.csv']]
    files=[{'filename':i.filename,'bytes':i.file_size,'sha256':hashlib.sha256(z.read(i)).hexdigest()} for i in z.infolist() if not i.is_dir()]
assert r.Customer_ID.is_unique and c.Customer_ID.is_unique and set(r.Customer_ID)==set(c.Customer_ID)
raw=r.merge(c,on='Customer_ID',validate='one_to_one')
raw_digest=hashlib.sha256(pd.util.hash_pandas_object(raw,index=True).values.tobytes()).hexdigest()
pred=FRESH_PREDICTIONS.copy(deep=True);part=FRESH_MEMBERSHIP.copy(deep=True)
assert pred.Customer_ID.is_unique and set(pred.Customer_ID)==set(part.loc[part.partition=='reused_holdout','Customer_ID'])
test=pred.merge(raw,on='Customer_ID',validate='one_to_one')
assert np.array_equal(test.actual_churn,test.churn)
TRAIN_PRIOR=float(raw.loc[raw.Customer_ID.isin(part.loc[part.partition=='development_CV','Customer_ID']),'churn'].mean())
th=dict(CURRENT_THRESHOLDS)
def safe_ratio(a,b):return (a/b).where(a.notna()&b.notna()&(a>=0)&(b>0))
usage=safe_ratio(test.avg3mou,test.avg6mou);calls=safe_ratio(test.avg3qty,test.avg6qty)
failure=safe_ratio(test.drop_vce_Mean+test.blck_vce_Mean,test.plcd_vce_Mean).where(test.plcd_vce_Mean>=30)
failure=failure.where(failure<=1)
flags=pd.DataFrame({'engagement':(usage<.5)|(calls<.5),
 'equipment':(test.eqpdays>=th['equipment_q75'])&(usage<.8),
 'reliability':failure>=th['failure_q75'],'subscription':(test.uniqsubs-test.actvsubs)>=1})
test['diagnostic_flag']=flags.any(axis=1)
for col in flags:test['flag_'+col]=flags[col]
eligible=(test.rev_Mean>0)&(test.totmrc_Mean>=0)&(test.ovrrev_Mean>=0)&(test.ovrrev_Mean<=test.rev_Mean)
population=test.loc[eligible].copy().reset_index(drop=True)
assert population.Customer_ID.is_unique
def p_adjust(df,model,prior):
    return expit(logit(np.clip(df[model+'_selected_probability'].to_numpy(),1e-9,1-1e-9))+logit(prior)-logit(TRAIN_PRIOR))
def ranking(df,score):return np.lexsort((df.Customer_ID.to_numpy(),-np.asarray(score)))
K=len(population)//10
rosters={};overlay_rows=[];histrows=[];robust=[]
for model in ['LightGBM','XGBoost']:
    p=p_adjust(population,model,.03)
    risk=ranking(population,p)[:K];value=ranking(population,p*population.rev_Mean.to_numpy())[:K]
    overlay=value[population.diagnostic_flag.to_numpy()[value]]
    rosters[model]={'Risk':risk,'Revenue':value,'RELAY':overlay}
    for policy,ii in rosters[model].items():
        d=population.iloc[ii]
        overlay_rows.append({'model':model,'policy':policy,'n':len(d),'observed_sample_churn':d.churn.mean(),
          'mean_monthly_revenue':d.rev_Mean.mean(),'median_monthly_revenue':d.rev_Mean.median(),
          'historical_churner_monthly_revenue':(d.rev_Mean*d.churn).sum(),'candidate_cap':K,
          'unused_contact_capacity':K-len(d),'scope':'Fixed ranking at hypothetical 3% prior; exploratory reused evaluation data'})
    for cap in [.05,.1,.2]:
        for prior in [.01,.03,.05,.1]:
            p=p_adjust(population,model,prior);kk=int(len(population)*cap)
            for policy,score in [('Risk',p),('Revenue',p*population.rev_Mean.to_numpy())]:
                ii=ranking(population,score)[:kk];d=population.iloc[ii]
                robust.append({'model':model,'prior_assumed':prior,'capacity_fraction':cap,'policy':policy,'n':len(d),
                  'observed_precision':d.churn.mean(),'historical_churner_revenue_capture':(d.rev_Mean*d.churn).sum()/(population.rev_Mean*population.churn).sum()})
    equal_n=len(overlay)
    for design,count in [('Natural 10% cap',K),('Equal contact capacity',equal_n)]:
        for policy in ['Risk','Revenue','RELAY']:
            ii=rosters[model][policy][:count];d=population.iloc[ii]
            histrows.append({'model':model,'design':design,'policy':policy,'eligible_n':len(population),'contact_cap':count,
              'selected_n':len(ii),'unused_capacity':count-len(ii),'observed_precision':d.churn.mean(),
              'historical_churner_monthly_revenue':(d.rev_Mean*d.churn).sum(),
              'historical_churner_revenue_capture':(d.rev_Mean*d.churn).sum()/(population.rev_Mean*population.churn).sum(),
              'scope':'Historical targeting, not recovered revenue or intervention benefit'})
save(files,'source_files');save(overlay_rows,'overlay_reproduction');save(histrows,'historical_policy_comparison');save(robust,'XGBoost_ranking_robustness')
overlay_df=pd.DataFrame(overlay_rows);historical=pd.DataFrame(histrows);robustness=pd.DataFrame(robust)
idrows=[]
for model,policies in rosters.items():
    for policy,ii in policies.items():
        idrows.extend({'model':model,'policy':policy,'Customer_ID':int(population.Customer_ID.iloc[j])} for j in ii)
pd.DataFrame(idrows).to_csv(BASE/'evidence/fixed_policy_rosters.csv',index=False)
population[['Customer_ID','churn','rev_Mean','totmrc_Mean','diagnostic_flag','LightGBM_selected_probability','XGBoost_selected_probability']].to_csv(BASE/'evidence/eligible_population.csv',index=False)
print(overlay_df.to_string(index=False),flush=True)

