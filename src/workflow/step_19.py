from pathlib import Path
import os,sys,io,json,hashlib,zipfile,platform,itertools
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit,logit
from scipy.stats import norm
from threadpoolctl import threadpool_limits
BASE=Path(os.environ.get('RELAY_COMMERCIAL_OUTPUT',Path.cwd())).resolve()
sys.path.insert(0,str(BASE/'code'))
from relay_features import RAW_NUMERIC,CATEGORICAL
threadpool_limits(2)
SEED=20261128
rng=np.random.default_rng(SEED)
for d in ['tables','evidence','figures']:(BASE/d).mkdir(exist_ok=True)
def save(d,name):
    pd.DataFrame(d).to_csv(BASE/'tables'/f'{name}.csv',index=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ARCHIVE=Path(os.environ.get('RELAY_ARCHIVE',str(DATASET_FILE)))
archive_sha=sha(ARCHIVE)
assert archive_sha=='88d34730eca68789734477a5adc05067d41435b414fbaca53cf5c9e5ed7181c7'
input_hashes={}  # No external analytical inputs in this submission
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    frames=[pd.read_csv(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('/'+f))))) for f in ['Record.csv','Client.csv']]
raw=frames[0].merge(frames[1],on='Customer_ID',validate='one_to_one')
assert len(raw)==100000 and raw.Customer_ID.is_unique
raw_hash=hashlib.sha256(pd.util.hash_pandas_object(raw,index=True).values.tobytes()).hexdigest()
part=FRESH_MEMBERSHIP.copy(deep=True)
TRAIN_PRIOR=float(raw.loc[raw.Customer_ID.isin(part.loc[part.partition=='development_CV','Customer_ID']),'churn'].mean())
pred=FRESH_PREDICTIONS.copy(deep=True)
test=pred.merge(raw,on='Customer_ID',validate='one_to_one')
assert len(test)==20000 and np.array_equal(test.actual_churn,test.churn)
assert set(test.Customer_ID)==set(part.loc[part.partition=='reused_holdout','Customer_ID'])
model=FRESH_MODELS['LightGBM']
assert np.allclose(model.predict_proba(test)[:,1],test.LightGBM_selected_probability,atol=1e-12,rtol=0)
dev=raw.set_index('Customer_ID').loc[part.loc[part.partition=='calibration_check','Customer_ID']].reset_index().sample(2000,random_state=SEED)
features=model.named_steps['features'].transform(dev)
prep=model.named_steps['preprocess']
xx=prep.transform(features)
names=prep.get_feature_names_out()
sv=np.asarray(model.named_steps['model'].predict(xx,pred_contrib=True))
raw_score=model.named_steps['model'].predict(xx,raw_score=True)
assert np.allclose(sv.sum(axis=1),raw_score,atol=1e-10)
assert np.allclose(expit(sv.sum(axis=1)),model.predict_proba(dev)[:,1],atol=1e-12)
def group_name(n):
    n=n.split('__',1)[-1]
    if n.startswith('missingindicator_'):return n[len('missingindicator_'):]+' [missing]'
    for c in CATEGORICAL:
        if n.startswith(c+'_'):return c
    return n
groups=[group_name(n) for n in names]
shap_group=pd.DataFrame(sv[:,:-1],columns=groups).T.groupby(level=0).sum().T
assert np.allclose(shap_group.sum(axis=1)+sv[:,-1],raw_score,atol=1e-10)
importance=pd.DataFrame({'feature':shap_group.columns,'mean_absolute_SHAP_log_odds':shap_group.abs().mean().values,
                         'mean_signed_SHAP':shap_group.mean().values}).sort_values('mean_absolute_SHAP_log_odds',ascending=False)
def mechanism(c):
    if '[missing]' in c:return 'Data availability proxy; investigate collection process'
    if c in ['months','new_cell']:return 'Non-actionable relationship history; stratification only'
    if c in ['hnd_price','dualband','hnd_webcap','refurb_new','phones','models']:return 'Device/service proxy; not proof of replacement benefit'
    if c in ['eqpdays']:return 'Potential device diagnostic indicator; replacement effect unknown'
    if c in ['household_gap','uniqsubs','actvsubs']:return 'Subscription reconciliation indicator; no household key or contagion evidence'
    if any(k in c for k in ['drop','blck','failure','comp_']):return 'Potential reliability diagnostic; adjust for usage, verify fault'
    if any(k in c for k in ['care','cc_','ccrnd']):return 'Service-use association; frequent contact is not necessarily dissatisfaction'
    if any(k in c for k in ['rev','mrc','ovr','overage']):return 'Billing/plan diagnostic; prices and concessions not causal treatments'
    return 'Engagement/usage indicator; verify customer need before intervention'
importance['commercial_interpretation']=importance.feature.map(mechanism)
save(importance,'native_SHAP_global')
dep=dev[['Customer_ID','eqpdays','months','mou_Mean','totmrc_Mean','ovrrev_Mean']].reset_index(drop=True)
for c in shap_group:dep['SHAP_'+c]=shap_group[c].values
dep.to_csv(BASE/'evidence/development_SHAP.csv',index=False)
# Logistic coefficients are standardized associations under clipping, imputation and L2 regularization.
lr=FRESH_MODELS['Logistic regression']
lprep=lr.named_steps['preprocess']
# NumericClipper preserves order but does not implement sklearn's optional naming API.
lnum=lprep.named_transformers_['numeric'].named_steps['impute'].get_feature_names_out(lprep.transformers_[0][2])
lcat=lprep.named_transformers_['category'].get_feature_names_out(lprep.transformers_[1][2])
lnames=np.r_[['numeric__'+n for n in lnum],['category__'+n for n in lcat]]
coef=lr.named_steps['model'].coef_[0]
assert len(lnames)==len(coef)
save([{'transformed_feature':n,'coefficient':float(b),'odds_ratio_per_transformed_unit':float(np.exp(b)),
       'interpretation':'Numeric: one training SD after train-only clipping/imputation; missing flags also standardized. One-hot: conditional contrast requires coefficient difference, not a reference OR.'}
      for n,b in zip(lnames,coef)],'logistic_coefficients')
# Illustrations chosen by score quantiles, never by realized outcome.
ordered=test.sort_values(['LightGBM_selected_probability','Customer_ID']).reset_index(drop=True)
examples=ordered.iloc[[int((len(ordered)-1)*q) for q in [.1,.5,.9]]].copy()
ex_x=prep.transform(model.named_steps['features'].transform(examples))
ex_sv=np.asarray(model.named_steps['model'].predict(ex_x,pred_contrib=True))
ex_g=pd.DataFrame(ex_sv[:,:-1],columns=groups).T.groupby(level=0).sum().T
ex_rows=[]
for i,(_,r) in enumerate(examples.iterrows()):
    for c in ex_g:
        ex_rows.append({'Customer_ID':int(r.Customer_ID),'score_quantile':[.1,.5,.9][i],
          'sample_probability':r.LightGBM_selected_probability,'baseline_log_odds':ex_sv[i,-1],
          'feature':c,'SHAP_log_odds':ex_g.loc[i,c],'feature_value':str(model.named_steps['features'].transform(examples).iloc[i].get(c,np.nan)),
          'scope':'Prediction explanation only; not a causal offer prescription'})
save(ex_rows,'individual_explanations')
print('Newly trained scores reconciled; native SHAP additivity verified on development sample.',flush=True)

