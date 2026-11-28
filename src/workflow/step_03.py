from pathlib import Path
import os, sys, json, hashlib, zipfile, re, platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from docx import Document

BASE = Path(os.environ.get('RELAY_OUTPUT', Path.cwd())).resolve()
BASE.mkdir(parents=True, exist_ok=True)
for folder in ['tables', 'figures', 'evidence']:
    (BASE/folder).mkdir(exist_ok=True)
ARCHIVE = Path(os.environ.get('RELAY_ARCHIVE', str(DATASET_FILE)))
SOURCE = BASE/'source'
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None, 'Archive CRC check failed'
    for i in z.infolist():
        p=Path(i.filename)
        assert not p.is_absolute() and '..' not in p.parts
        assert not i.flag_bits & 1, 'Encrypted member'
    manifest = [{'filename':i.filename, 'bytes':i.file_size, 'sha256':hashlib.sha256(z.read(i)).hexdigest()} for i in z.infolist()]
    z.extractall(SOURCE)
manifest_obj={'archive':str(ARCHIVE), 'archive_bytes':ARCHIVE.stat().st_size,
              'archive_sha256':hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), 'crc_check':'passed','files':manifest}
(BASE/'source_manifest.json').write_text(json.dumps(manifest_obj,indent=2))
pd.DataFrame(manifest).to_csv(BASE/'tables/file_manifest.csv',index=False)
client_path=next(SOURCE.rglob('Client.csv')); record_path=next(SOURCE.rglob('Record.csv'))
client=pd.read_csv(client_path); record=pd.read_csv(record_path)
KEY='Customer_ID'
audit={}
for name, d in [('Client',client),('Record',record)]:
    audit[name]={'rows':len(d),'columns':len(d.columns),'missing_ids':int(d[KEY].isna().sum()),
        'unique_ids':int(d[KEY].nunique()),'duplicate_id_rows':int(d[KEY].duplicated().sum()),
        'duplicate_complete_rows':int(d.duplicated().sum()),
        'duplicate_rows_excluding_id':int(d.drop(columns=KEY).duplicated().sum()),
        'id_min':int(d[KEY].min()),'id_max':int(d[KEY].max()),
        'ids_in_file_sorted':bool(d[KEY].is_monotonic_increasing)}
    assert d[KEY].notna().all() and d[KEY].is_unique
audit['join']={'client_only_ids':len(set(client[KEY])-set(record[KEY])),
 'record_only_ids':len(set(record[KEY])-set(client[KEY])),
 'matched_ids':len(set(record[KEY])&set(client[KEY])), 'relationship':'one-to-one'}
df=record.merge(client,on=KEY,how='inner',validate='one_to_one',indicator=True)
assert df['_merge'].eq('both').all(); df=df.drop(columns='_merge')
audit['join'].update({'merged_rows':len(df),'merged_columns':len(df.columns),'duplicated_customer_rows':int(df[KEY].duplicated().sum())})
audit['join']['duplicate_merged_rows_excluding_id']=int(df.drop(columns=KEY).duplicated().sum())
audit['target']={'location':'Record.csv','definition':'Instance of churn between 31-60 days after observation date',
 'source':'ENG_Company _A_ Dataset Overview.docx, Column Descriptions',
 'missing':int(df.churn.isna().sum()),'values':sorted(df.churn.dropna().unique().tolist()),
 'counts':{str(k):int(v) for k,v in df.churn.value_counts().sort_index().items()},'rate':float(df.churn.mean()),
 'encoding':'Tutorial maps 0=stayed, 1=churned; overview does not separately spell out encoding'}
assert df.churn.notna().all() and set(df.churn.unique())=={0,1}
overview=Document(next(SOURCE.rglob('ENG_Company*docx')))
definitions={}
for table in overview.tables:
    for row in table.rows:
        if len(row.cells)>=2:
            k,v=[x.text.strip() for x in row.cells[:2]]
            if k in df: definitions[k]=v
undefined=[k for k in df if not definitions.get(k) or definitions.get(k) in ['NaN','nan','']]
audit['documentation']={'undefined_descriptions':undefined,
 'currency':'not documented','market':'not explicitly documented; area labels resemble US regions, not proof',
 'observation_dates':'none supplied','sampling':'not documented',
 'household_identifier':'none supplied; uniqsubs and actvsubs are counts, not identifiers',
 'longitudinal_rows':'none; one row per ID in each table',
 'predictor_availability':'Descriptions imply historical summaries, but dates and extraction lineage absent; cannot independently certify timing',
 'version_conflict':'README and tutorial PDF say September 2026; overview and notebook refer to Winter. User scope and README govern.'}
numeric=df.select_dtypes(include='number').columns.tolist()
categorical=[c for c in df if c not in numeric]
profile=df[numeric].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99,.999]).T
profile['negative_count']=(df[numeric]<0).sum()
profile['zero_count']=(df[numeric]==0).sum()
profile['missing_count']=df[numeric].isna().sum()
profile.to_csv(BASE/'tables/numeric_profile.csv',index_label='column')
categories=[]; raw_tokens=[]
for name,p in [('Client',client_path),('Record',record_path)]:
    raw=pd.read_csv(p,keep_default_na=False,dtype=str)
    for c in raw:
        for val,n in raw[c].value_counts().items():
            if str(val).strip().lower() in {'','na','n/a','nan','null','none','unknown','unkw','?','-','u'}:
                raw_tokens.append({'table':name,'column':c,'token':val,'count':int(n),
                  'interpretation':'blank parsed as missing' if val=='' else 'candidate placeholder; meaning not assumed'})
for c in categorical:
    for val,n in df[c].value_counts(dropna=False).items():
        categories.append({'column':c,'value':'<MISSING>' if pd.isna(val) else val,'count':int(n),
                           'fraction':n/len(df),'codebook_status':'No full category mapping supplied; preserve as nominal'})
pd.DataFrame(categories).to_csv(BASE/'tables/categorical_levels.csv',index=False)
pd.DataFrame(raw_tokens).to_csv(BASE/'tables/placeholder_tokens.csv',index=False)
missing=pd.DataFrame({'column':df.columns,'missing_count':df.isna().sum().values,'missing_fraction':df.isna().mean().values,
                     'unique_nonmissing':[df[c].nunique() for c in df]})
missing.sort_values('missing_count',ascending=False).to_csv(BASE/'tables/missingness.csv',index=False)
patterns=df.isna().apply(lambda row:'|'.join(df.columns[row.to_numpy()]),axis=1).value_counts()
patterns.rename_axis('missing_columns').reset_index(name='rows').to_csv(BASE/'tables/missing_patterns.csv',index=False)
pd.DataFrame({'missing_fields':df.isna().sum(axis=1)}).value_counts().rename('customers').reset_index().to_csv(BASE/'tables/missing_fields_per_row.csv',index=False)
missing_target=[]
for c in df.columns:
    if df[c].isna().any():
        missing_target.append({'column':c,'missing_n':int(df[c].isna().sum()),'missing_churn_rate':df.loc[df[c].isna(),'churn'].mean(),
                               'present_churn_rate':df.loc[df[c].notna(),'churn'].mean()})
pd.DataFrame(missing_target).to_csv(BASE/'tables/missingness_by_target.csv',index=False)
anomalies=[]
def flag(name,mask,severity,explanation):
    mask=mask.fillna(False)
    anomalies.append({'check':name,'count':int(mask.sum()),'fraction':float(mask.mean()),'severity':severity,'interpretation':explanation})
    if mask.any():
        pd.DataFrame({'Customer_ID':df.loc[mask,KEY],'check':name}).to_csv(BASE/'evidence'/f'flag_{name}.csv',index=False)
for c in numeric:
    if c not in [KEY,'churn']:
        flag('negative_'+c,df[c]<0,'valid_signed_change' if c in ['change_mou','change_rev'] else 'review',
             'Signed change may be negative' if c in ['change_mou','change_rev'] else 'Negative equipment age is implausible; preserve raw and treat as missing in model view' if c=='eqpdays' else 'Could be invalid or legitimate billing adjustment; do not erase raw value')
        assert not np.isinf(df[c].dropna().to_numpy()).any(),c
flag('active_above_unique',df.actvsubs>df.uniqsubs,'review','Counts disagree if unique includes all household subscribers; definitions do not fully specify scope')
flag('zero_active_subscribers',df.actvsubs==0,'review','May describe inactive household relationship, not automatically an invalid target')
flag('overage_above_revenue',(df.ovrrev_Mean>df.rev_Mean)&df.rev_Mean.notna(),'review','Components may have different accounting bases; no exact revenue identity assumed')
flag('equipment_older_than_tenure',df.eqpdays>df.months*31,'review','31-day month is only a plausibility bound; device may predate service')
flag('failure_ratio_above_one',(df.drop_blk_Mean>df.attempt_Mean)&(df.attempt_Mean>0),'review','Dropped/blocked and attempted calls may have different scope')
flag('completed_above_attempted',df.complete_Mean>df.attempt_Mean+1e-6,'review','Check rounding or definitions')
flag('large_household_counts',df.uniqsubs>20,'review','Review threshold only; no automatic deletion')
pd.DataFrame(anomalies).to_csv(BASE/'tables/quality_checks.csv',index=False)
extremes=[]
for c in numeric:
    if c in [KEY,'churn']:continue
    s=df[c].dropna(); q1,q3=s.quantile([.25,.75]);iqr=q3-q1
    lo=q1-3*iqr;hi=q3+3*iqr
    extremes.append({'column':c,'lower_3IQR':lo,'upper_3IQR':hi,'below':int((s<lo).sum()),'above':int((s>hi).sum()),
                     'interpretation':'Review heuristic, not an error label. Zero-inflated distributions can have zero IQR.'})
pd.DataFrame(extremes).to_csv(BASE/'tables/extreme_value_flags.csv',index=False)
top=[]
for c in ['rev_Mean','ovrrev_Mean','mou_Mean','eqpdays','uniqsubs','change_mou','change_rev']:
    a=df.nlargest(10,c)[[KEY,c,'churn']].copy();a.columns=['Customer_ID','value','churn'];a['column']=c;top.append(a)
pd.concat(top).to_csv(BASE/'evidence/extreme_observations.csv',index=False)
corr=df[numeric].drop(columns=KEY).corr()
pairs=[]
for i,c in enumerate(corr):
    for j in range(i):
        if abs(corr.iloc[i,j])>=.95:pairs.append({'feature1':c,'feature2':corr.columns[j],'pearson_r':corr.iloc[i,j]})
pd.DataFrame(pairs).to_csv(BASE/'tables/high_correlations.csv',index=False)
idbands=df.assign(id_decile=pd.qcut(df[KEY],10,labels=False)+1).groupby('id_decile').agg(n=('churn','size'),churn_rate=('churn','mean'),id_min=(KEY,'min'),id_max=(KEY,'max'),mean_tenure=('months','mean'))
idbands.to_csv(BASE/'tables/id_order_diagnostics.csv')
audit['row_missingness']={'complete_rows':int(df.notna().all(axis=1).sum()),'rows_any_missing':int(df.isna().any(axis=1).sum()),'unique_missing_patterns':len(patterns)}
audit['constant_columns']=[c for c in df if df[c].nunique(dropna=False)<=1]
audit['documented_change_conflict']={'change_mou_min':float(df.change_mou.min()),'change_mou_max':float(df.change_mou.max()),
 'below_minus100_count':int((df.change_mou < -100).sum()),'interpretation':'Definition says percentage; values below -100 cannot be ordinary percentage declines from a nonnegative baseline. Use direction only and do not label magnitude as percent.'}
dictionary=[]
for c in df:
    meaning=definitions.get(c,'Not defined in supplied overview')
    role='identifier' if c==KEY else 'target' if c=='churn' else 'predictor candidate'
    unit='not specified'
    if c=='eqpdays':unit='days'
    elif c=='months':unit='months'
    elif c in ['change_mou','change_rev']:unit='documentation says percent; disputed by observed range'
    elif any(k in c.lower() for k in ['rev','price','mrc']):unit='unspecified monetary units (MU)'
    elif 'mou' in c.lower():unit='minutes'
    elif c in ['uniqsubs','actvsubs','phones','models','adults','numbcars']:unit='count'
    elif c in categorical:unit='nominal categorical code; mapping incomplete'
    elif c not in [KEY,'churn'] and any(k in meaning.lower() for k in ['calls','number']):unit='count or mean count'
    note=[]
    if meaning in ['NaN','nan',''] or c==KEY:note.append('Description absent; name alone is not a codebook')
    if c in categorical:note.append('See categorical_levels.csv for all observed codes; no numeric ordering assumed')
    if c in ['change_mou','change_rev']:note.append('Direction usable; magnitude ambiguous')
    if c=='income':note.append('Values appear coded; do not treat as actual currency income')
    if c in ['ethnic','marital','kid0_2','kid3_5','kid6_10','kid11_15','kid16_17']:note.append('Excluded from commercial model; no action recommendation from this attribute')
    if c in numeric and (df[c]<0).any():note.append(f'Negative values: {int((df[c]<0).sum())}')
    dictionary.append({'column':c,'source_table':'both' if c==KEY else 'Record.csv' if c in record else 'Client.csv',
        'dtype_observed':str(df[c].dtype),'role':role,'definition_documented':meaning,'unit_or_scale':unit,
        'missing_count':int(df[c].isna().sum()),'missing_fraction':float(df[c].isna().mean()),'unique_nonmissing':int(df[c].nunique()),
        'min':df[c].min() if c in numeric else None,'max':df[c].max() if c in numeric else None,
        'timing_status':'future outcome 31-60 days' if c=='churn' else 'not applicable' if c==KEY else 'Historical/current per descriptions; timestamp not verifiable',
        'caveats':'; '.join(note)})
pd.DataFrame(dictionary).to_csv(BASE/'data_dictionary.csv',index=False)
(BASE/'data_dictionary.json').write_text(json.dumps(dictionary,indent=2,default=str))
(BASE/'audit_summary.json').write_text(json.dumps(audit,indent=2,default=str))
df.to_pickle(BASE/'evidence/merged_raw.pkl')
print(json.dumps(audit,indent=2))

