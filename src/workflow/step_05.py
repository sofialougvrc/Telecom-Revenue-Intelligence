from pathlib import Path
import os, io, json, hashlib, zipfile, platform
import numpy as np
import pandas as pd
from docx import Document
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

BASE=Path(os.environ.get('RELAY_PHASE_OUTPUT',Path.cwd())).resolve()
for name in ['tables','figures','evidence']:(BASE/name).mkdir(parents=True,exist_ok=True)
ARCHIVE=Path(os.environ.get('RELAY_ARCHIVE',str(DATASET_FILE)))
SEED=20261128
threadpool_limits(limits=2)
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    members=z.namelist()
    source_manifest={'archive_sha256':hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
      'members':[{'name':n,'bytes':z.getinfo(n).file_size,'sha256':hashlib.sha256(z.read(n)).hexdigest()} for n in members]}
    c=pd.read_csv(io.BytesIO(z.read(next(n for n in members if n.endswith('/Client.csv')))))
    r=pd.read_csv(io.BytesIO(z.read(next(n for n in members if n.endswith('/Record.csv')))))
    doc=Document(io.BytesIO(z.read(next(n for n in members if 'Dataset Overview.docx' in n))))
definitions={}
for table in doc.tables:
    for row in table.rows:
        if len(row.cells)>1:definitions[row.cells[0].text.strip()]=row.cells[1].text.strip()
for d in [c,r]:assert d.Customer_ID.notna().all() and d.Customer_ID.is_unique
assert set(c.Customer_ID)==set(r.Customer_ID)
raw=r.merge(c,on='Customer_ID',validate='one_to_one')
assert raw.churn.notna().all() and set(raw.churn.unique())=={0,1}
assert set(c.Customer_ID)==set(raw.Customer_ID)
required=['rev_Mean','totmrc_Mean','ovrrev_Mean','ovrmou_Mean','vceovr_Mean','datovr_Mean','avg3rev','avg6rev','change_rev',
 'change_mou','avg3mou','avg6mou','avg3qty','avg6qty','eqpdays','uniqsubs','actvsubs',
 'drop_vce_Mean','blck_vce_Mean','plcd_vce_Mean','comp_vce_Mean','custcare_Mean','cc_mou_Mean','ccrndmou_Mean','totrev','adjrev']
assert all(k in raw and definitions.get(k) not in [None,'NaN',''] for k in required)
pd.DataFrame([{'column':k,'documented_definition':definitions[k],'dtype':str(raw[k].dtype)} for k in required]).to_csv(BASE/'tables/verified_variable_definitions.csv',index=False)
(BASE/'source_manifest.json').write_text(json.dumps(source_manifest,indent=2))
raw_digest=hashlib.sha256(pd.util.hash_pandas_object(raw,index=True).values.tobytes()).hexdigest()
data=raw.copy(deep=True)

flow=[];decisions=[]
def step(name,before,after,affected=0,scope='all customers',note=''):
    flow.append({'step':name,'scope':scope,'records_before':before,'records_after':after,
      'records_removed_from_primary':before-after if scope=='all customers' else 0,
      'records_allocated_elsewhere':before-after if name=='Partition' else 0,
      'records_outside_analysis_scope':before-after if name=='Analysis-specific eligibility' else 0,
      'affected_records_or_cells':affected,'explanation':note})
step('Validate Client identifiers',len(c),len(c),note='No missing or duplicated IDs; fail rather than silently deduplicate if changed')
step('Validate Record identifiers',len(r),len(r),note='No missing or duplicated IDs; common summaries across distinct IDs retained')
step('One-to-one inner join',len(r),len(raw),note='All source IDs match; no join inflation')
step('Validate target',len(raw),len(raw),note='Observed binary 0/1, no target imputation')
# Preserve signed billing adjustments. Invalid measurement flags never overwrite raw.
impossible_cols=['eqpdays','mou_Mean','ovrmou_Mean','phones','models','uniqsubs','actvsubs',
 'drop_vce_Mean','drop_dat_Mean','blck_vce_Mean','blck_dat_Mean','plcd_vce_Mean','plcd_dat_Mean',
 'comp_vce_Mean','comp_dat_Mean','custcare_Mean','cc_mou_Mean','ccrndmou_Mean',
 'avg3mou','avg6mou','avg3qty','avg6qty']
invalid_cells=0
for col in impossible_cols:
    mask=data[col]<0;invalid_cells+=int(mask.sum());data.loc[mask,col]=np.nan
    if mask.any():
        pd.DataFrame({'Customer_ID':raw.loc[mask,'Customer_ID'],'column':col,'raw_value':raw.loc[mask,col]}).to_csv(BASE/'evidence'/f'invalid_{col}.csv',index=False)
step('Mask impossible negative measurements',len(data),len(data),invalid_cells,note='Negative age/usage/count cells become missing in prepared view; customers retained')
bill_cols=[k for k in raw.select_dtypes('number') if any(x in k.lower() for x in ['rev','mrc','price']) and k not in ['change_rev']]
neg_bill=(raw[bill_cols]<0).any(axis=1)
step('Preserve signed billing adjustments',len(data),len(data),int(neg_bill.sum()),note='Negative revenue/charges may be credits; retained for signed net ledger and model. Positive-domain ratios have separate eligibility.')
step('Retain extreme but possible observations',len(data),len(data),note='No row removed for outliers. Primary tree pipeline does not clip; logistic model-only clipping fitted on training rows.')
step('Retain missing and undocumented categories',len(data),len(data),int(data.isna().any(axis=1).sum()),note='No blanket complete-case deletion; no global assumption that U means unknown')
decisions += [
 {'decision':'Raw files and observations','rule':'Read ZIP members into memory; raw dataframe never mutated; verify archive SHA-256 before/after','reason':'Preserve provenance'},
 {'decision':'Negative age, usage and count','rule':'Set impossible negative cells to NaN in prepared view only; add model missingness indicator','reason':'Cannot be a valid age or nonnegative measurement; no customer deletion'},
 {'decision':'Negative billing','rule':'Retain signed monetary values; do not log1p signed revenue; use signed log for explanatory regression','reason':'Credits/refunds and billing adjustments may be legitimate'},
 {'decision':'Extreme values','rule':'Keep all rows. Robust summaries, training-quantile bins and exposure sensitivity. Tree model unclipped; linear model train-fitted 0.5/99.5% clipping','reason':'A large account can be commercially important; no automatic winsorization of exposure'},
 {'decision':'Categories','rule':'Preserve nominal strings including U/UNKW. Constant missing marker and one-hot encoding; handle unseen categories without refitting','reason':'Full code mappings unavailable; label integers would impose artificial order'},
 {'decision':'Sensitive and proxy variables','rule':'Operational feature allowlist; no ethnicity, children, marital, estimated income, credit flags/codes, home/vehicle ownership or geography in primary targeting','reason':'No compelling justification; geography used only for aggregate reliability diagnostics'},
 {'decision':'Changes','rule':'change_mou/change_rev magnitudes excluded from primary predictive model; sign-only diagnostic separately labeled provisional','reason':'Percentage definition conflicts with observed ranges'},
 {'decision':'Recent versus historical averages','rule':'Use labeled ratios of overlapping summaries only with positive denominator; do not call them independent periods','reason':'Six-month means include recent three months'},
 {'decision':'Preceding-three-month reconstruction','rule':'2*avg6 - avg3 examined only as a conditional arithmetic diagnostic; excluded from primary EDA conclusions/model','reason':'Aligned endpoints, month weighting and rounding are not certified; negative implied values exist'},
 {'decision':'Ratio bounds','rule':'Retain raw billing; overage share for positive revenue, nonnegative overage and share<=1; flag excluded cases','reason':'Share interpretation fails for negative/zero totals and accounting inconsistencies'},
 {'decision':'Failure denominator','rule':'Separate voice/data failed-call proxies from corresponding attempted calls; minimum-volume sensitivity 10/30/100. Rates>1 masked','reason':'Avoid confusing usage volume with reliability; dropped/blocked events may have different scopes'},
 {'decision':'Learning discipline','rule':'Fixed original 60/20/20 customer split, seed 20261128. Fit imputation, encoders, clipping, scaling and quantile cutoffs on training only','reason':'Prevent transformation leakage. Existing holdout is reused, not new independent evidence'},
 {'decision':'Missingness','rule':'Audit associations for all fields; primary missingness model and flags restricted to operational allowlist','reason':'Demographic availability should not become an indirect retention eligibility variable'}]
pd.DataFrame(decisions).to_csv(BASE/'tables/cleaning_decisions.csv',index=False)

idx=np.arange(len(data))
train_idx,tmp=train_test_split(idx,test_size=.4,stratify=data.churn,random_state=SEED)
val_idx,test_idx=train_test_split(tmp,test_size=.5,stratify=data.churn.iloc[tmp],random_state=SEED)
splits=np.full(len(data),'train',dtype=object);splits[val_idx]='validation';splits[test_idx]='test'
assert not (set(train_idx)&set(test_idx) or set(val_idx)&set(test_idx) or set(train_idx)&set(val_idx))
pd.DataFrame({'Customer_ID':data.Customer_ID,'split':splits}).to_csv(BASE/'evidence/split_membership.csv',index=False)
for name,ix in [('training',train_idx),('validation',val_idx),('previously inspected test',test_idx)]:
    step('Partition',len(data),len(ix),scope=name,note='Partition, not a deletion; three partitions sum to full sample')

data['household_gap']=data.uniqsubs-data.actvsubs
data['household_gap_present']=(data.household_gap>0).astype(float).where(data.household_gap.notna())
data['provisional_mou_decline']=(data.change_mou<0).astype(float).where(data.change_mou.notna())
data['provisional_rev_decline']=(data.change_rev<0).astype(float).where(data.change_rev.notna())
ratio_log=[]
def ratio(name,numerator,denominator,minimum=0,upper=None):
    eligible=numerator.notna()&denominator.notna()&(numerator>=0)&(denominator>minimum)
    values=(numerator/denominator).where(eligible)
    if upper is not None:eligible=eligible&(values<=upper)
    data[name]=values.where(eligible)
    ratio_log.append({'feature':name,'eligible_n':int(eligible.sum()),'excluded_n':int((~eligible).sum()),'denominator_rule':f'denominator > {minimum}', 'upper_bound':upper})
ratio('overage_share',data.ovrrev_Mean,data.rev_Mean,upper=1)
ratio('usage_3_to_6',data.avg3mou,data.avg6mou)
ratio('calls_3_to_6',data.avg3qty,data.avg6qty)
ratio('revenue_3_to_6',data.avg3rev,data.avg6rev)
ratio('usage_3_to_lifetime',data.avg3mou,data.avgmou)
ratio('revenue_3_to_lifetime',data.avg3rev,data.avgrev)
ratio('voice_failure_rate',data.drop_vce_Mean+data.blck_vce_Mean,data.plcd_vce_Mean,minimum=29.999999,upper=1)
ratio('data_failure_rate',data.drop_dat_Mean+data.blck_dat_Mean,data.plcd_dat_Mean,minimum=9.999999,upper=1)
ratio('voice_completion_rate',data.comp_vce_Mean,data.plcd_vce_Mean,minimum=29.999999,upper=1)
ratio('care_minutes_per_call',data.cc_mou_Mean,data.custcare_Mean)
data['monthly_revenue_less_recurring']=data.rev_Mean-data.totmrc_Mean
data['unreconciled_billing_residual']=data.rev_Mean-data.totmrc_Mean-data.ovrrev_Mean
data['usage_down_20pct_overlap']=(data.usage_3_to_6<.8).astype(float).where(data.usage_3_to_6.notna())
data['calls_down_20pct_overlap']=(data.calls_3_to_6<.8).astype(float).where(data.calls_3_to_6.notna())
data['revenue_down_20pct_overlap']=(data.revenue_3_to_6<.8).astype(float).where(data.revenue_3_to_6.notna())
pd.DataFrame(ratio_log).to_csv(BASE/'tables/ratio_eligibility.csv',index=False)
for name,mask in [('observed signed monthly revenue',raw.rev_Mean.notna()),('interpretable overage share',data.overage_share.notna()),('voice failure proxy with >=30 attempts',data.voice_failure_rate.notna())]:
    step('Analysis-specific eligibility',len(data),int(mask.sum()),scope=name,note='Rows outside scope remain in the full portfolio and model sample')
pd.DataFrame(flow).to_csv(BASE/'tables/sample_flow.csv',index=False)

# Definitions-derived operational allowlist. No inferred sensitive codes or identifiers.
num_features=['rev_Mean','totmrc_Mean','ovrrev_Mean','ovrmou_Mean','vceovr_Mean','datovr_Mean',
 'mou_Mean','avg3mou','avg6mou','avg3qty','avg6qty','avg3rev','avg6rev','avgrev','avgmou','avgqty',
 'months','eqpdays','phones','models','hnd_price','uniqsubs','actvsubs','household_gap',
 'drop_vce_Mean','blck_vce_Mean','plcd_vce_Mean','comp_vce_Mean','drop_dat_Mean','blck_dat_Mean','plcd_dat_Mean',
 'custcare_Mean','cc_mou_Mean','ccrndmou_Mean','overage_share','voice_failure_rate',
 'usage_3_to_6','calls_3_to_6','revenue_3_to_6']
cat_features=['new_cell','dualband','refurb_new','hnd_webcap']
features=num_features+cat_features
for col in cat_features:data[col]=data[col].astype(object).where(data[col].notna(),np.nan)
sensitive=['ethnic','marital','income','crclscod','asl_flag','creditcd','kid0_2','kid3_5','kid6_10','kid11_15','kid16_17',
 'adults','HHstatin','prizm_social_one','ownrent','dwlltype','dwllsize','lor','truck','rv','numbcars','forgntvl','infobase','area']
assert not set(features)&set(sensitive+['Customer_ID','churn'])
feature_policy=[]
for col in data:
    feature_policy.append({'column':col,'primary_feature':col in features,
      'reason':'operational allowlist' if col in features else 'excluded sensitive/proxy field or geography' if col in sensitive else 'target, ID, cumulative measure, redundant or ambiguous diagnostic',
      'definition':definitions.get(col,'Derived; see code and cleaning_decisions.csv')})
pd.DataFrame(feature_policy).to_csv(BASE/'tables/feature_policy.csv',index=False)
(BASE/'preparation_summary.json').write_text(json.dumps({'rows_raw':len(raw),'rows_prepared':len(data),'columns_raw':len(raw.columns),
 'impossible_cells_masked':invalid_cells,'negative_billing_customers_retained':int(neg_bill.sum()),
 'seed':SEED,'primary_features':features,'excluded_sensitive_or_proxy':sensitive,
 'holdout_status':'Same customer split as Phase I, already inspected. New tests are exploratory extension, not independent prospective replication.',
 'currency':'MU, unspecified','raw_dataframe_digest':raw_digest},indent=2))
print('Preparation:',len(raw),'->',len(data),'customers;',invalid_cells,'impossible cells masked;',len(features),'operational features')

