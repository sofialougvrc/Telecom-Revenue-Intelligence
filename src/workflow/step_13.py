from pathlib import Path
import os,sys,io,json,hashlib,zipfile,platform,time
import numpy as np
import pandas as pd
from docx import Document
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss,precision_score,recall_score,f1_score,accuracy_score,confusion_matrix
from sklearn.isotonic import IsotonicRegression
from scipy.special import expit,logit
from scipy.stats import norm
from threadpoolctl import threadpool_limits
import importlib.metadata as metadata
BASE=Path(os.environ.get('RELAY_MODEL_OUTPUT',Path.cwd())).resolve()
for name in ['tables','evidence','figures','models']:(BASE/name).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(BASE/'code'))
from relay_features import CommercialFeatures,NumericClipper,RAW_NUMERIC,CATEGORICAL,CORE,EXTENDED,EXCLUDED,numeric_columns,feature_dictionary
# On macOS DYLD_LIBRARY_PATH must be set before Python/kernel launch; see launch scripts.
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
SEED=20261128
threadpool_limits(limits=2)
ARCHIVE=Path(os.environ.get('RELAY_ARCHIVE',str(DATASET_FILE)))
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    names=z.namelist()
    client=pd.read_csv(io.BytesIO(z.read(next(n for n in names if n.endswith('/Client.csv')))))
    record=pd.read_csv(io.BytesIO(z.read(next(n for n in names if n.endswith('/Record.csv')))))
    overview=Document(io.BytesIO(z.read(next(n for n in names if 'Dataset Overview.docx' in n))))
    manifest={'archive_sha256':hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
      'members':[{'filename':n,'sha256':hashlib.sha256(z.read(n)).hexdigest(),'bytes':z.getinfo(n).file_size} for n in names]}
for d in [client,record]:assert d.Customer_ID.is_unique and d.Customer_ID.notna().all()
assert set(client.Customer_ID)==set(record.Customer_ID)
raw=record.merge(client,on='Customer_ID',validate='one_to_one')
assert raw.churn.notna().all() and set(raw.churn.unique())=={0,1}
definitions={}
for table in overview.tables:
    for row in table.rows:
        if len(row.cells)>1:definitions[row.cells[0].text.strip()]=row.cells[1].text.strip()
assert '31-60' in definitions['churn']
assert all(k in raw and definitions.get(k) not in [None,'NaN',''] for k in RAW_NUMERIC+CATEGORICAL)
(BASE/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
pd.DataFrame([{'column':k,'definition':definitions[k]} for k in RAW_NUMERIC+CATEGORICAL+['churn']]).to_csv(BASE/'tables/source_definitions.csv',index=False)
raw_hash=hashlib.sha256(pd.util.hash_pandas_object(raw,index=True).values.tobytes()).hexdigest()
y=raw.churn
train_idx,temp=train_test_split(np.arange(len(raw)),test_size=.4,stratify=y,random_state=SEED)
oldval_idx,test_idx=train_test_split(temp,test_size=.5,stratify=y.iloc[temp],random_state=SEED)
calfit_idx,calcheck_idx=train_test_split(oldval_idx,test_size=.5,stratify=y.iloc[oldval_idx],random_state=SEED+1)
part=np.full(len(raw),'development_CV',dtype=object)
part[calfit_idx]='calibration_fit';part[calcheck_idx]='calibration_check';part[test_idx]='reused_holdout'
assert len(set(train_idx)|set(calfit_idx)|set(calcheck_idx)|set(test_idx))==len(raw)
assert sum(map(len,[train_idx,calfit_idx,calcheck_idx,test_idx]))==len(raw)
pd.DataFrame({'Customer_ID':raw.Customer_ID,'partition':part}).to_csv(BASE/'evidence/partition_membership.csv',index=False)
split_rows=[]
for p in ['development_CV','calibration_fit','calibration_check','reused_holdout']:
    a=y[part==p];split_rows.append({'partition':p,'n':len(a),'stayed':int((a==0).sum()),'churned':int(a.sum()),'churn_fraction':a.mean()})
pd.DataFrame(split_rows).to_csv(BASE/'tables/partition_counts.csv',index=False)
folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED).split(train_idx,y.iloc[train_idx]))
foldmembership=np.full(len(raw),-1)
for f,(_,v) in enumerate(folds):foldmembership[train_idx[v]]=f+1
pd.DataFrame({'Customer_ID':raw.Customer_ID.iloc[train_idx],'CV_validation_fold':foldmembership[train_idx]}).to_csv(BASE/'evidence/cv_folds.csv',index=False)

def make_pipeline(family,params,representation='core'):
    nums=numeric_columns(representation)
    steps=[('impute',SimpleImputer(strategy='median',add_indicator=True))]
    if family=='Logistic regression':steps += [('clip',NumericClipper(len(nums))),('scale',StandardScaler())]
    preprocess=ColumnTransformer([('numeric',Pipeline(steps),nums),
      ('category',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='<MISSING>')),
       ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CATEGORICAL)])
    if family=='Dummy':est=DummyClassifier(strategy='prior')
    elif family=='Logistic regression':est=LogisticRegression(max_iter=1500,random_state=SEED,**params)
    elif family=='LightGBM':est=LGBMClassifier(objective='binary',learning_rate=.05,n_jobs=2,random_state=SEED,
        deterministic=True,force_col_wise=True,verbosity=-1,**params)
    elif family=='XGBoost':est=XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',
        learning_rate=.05,n_jobs=2,random_state=SEED,verbosity=0,**params)
    else:raise ValueError(family)
    return Pipeline([('features',CommercialFeatures(representation)),('preprocess',preprocess),('model',est)])

grids={
 'Dummy':[{}],
 'Logistic regression':[{'C':c} for c in [.1,1,10]],
 'LightGBM':[
   {'n_estimators':200,'num_leaves':15,'min_child_samples':150,'reg_lambda':10},
   {'n_estimators':350,'num_leaves':15,'min_child_samples':100,'reg_lambda':10},
   {'n_estimators':250,'num_leaves':31,'min_child_samples':100,'reg_lambda':20}],
 'XGBoost':[
   {'n_estimators':200,'max_depth':3,'min_child_weight':20,'reg_lambda':10,'subsample':.9,'colsample_bytree':.9},
   {'n_estimators':350,'max_depth':4,'min_child_weight':20,'reg_lambda':10,'subsample':.9,'colsample_bytree':.9},
   {'n_estimators':250,'max_depth':5,'min_child_weight':30,'reg_lambda':20,'subsample':.9,'colsample_bytree':.9}]}
design={'seed':SEED,'target_definition':definitions['churn'],'target_encoding':'0=stayed, 1=churned per supplied tutorial',
 'test_integrity':'No genuinely untouched customer remains after earlier portfolio EDA. Existing 20% test partition is reused; no new confirmation claim.',
 'timing':'No observation dates; temporal validation impossible. Random split does not establish future production performance.',
 'groups':'No genuine household identifiers; cannot establish household-independent validation. Counts are not keys.',
 'preprocessing':'All learned imputation, encoding, clipping and scaling fit within each CV training fold. No ID or sensitive feature/proxy fields.',
 'CV':'Three stratified folds within 60,000 development customers; finite three-configuration search per non-dummy family.',
 'representation_rule':'Tune core representation; evaluate raw/core/extended for best CV family. Prefer core if within 0.002 ROC-AUC of best, otherwise simplest within 0.002 of best. If representation changes, re-evaluate selected config of each other family in same CV folds.',
 'calibration':'Fit sigmoid and isotonic on separate calibration_fit slice. Compare raw/sigmoid/isotonic on calibration_check. Prefer raw within 0.0005 Brier of best, then sigmoid, then isotonic.',
 'model_choice':'Among non-dummy families within 0.005 of best development CV ROC-AUC, consider calibration-check Brier, low-decile ranking and subgroup stability. Numeric tie within 0.0005 Brier favors model with better worst eligible subgroup AUC, then simpler family. Decisions frozen before reused holdout scoring.',
 'threshold':'Report fixed 0.5 for every model; optionally select F1 threshold only on calibration_check, explicitly not a profit optimum. Top-decile contact policy uses scores, not final labels.',
 'hyperparameter_grids':grids,'population':'Sampling unknown, sample near-balanced. Dataset calibration is not production calibration.'}
(BASE/'validation_design.json').write_text(json.dumps(design,indent=2))
catalog=feature_dictionary();catalog.to_csv(BASE/'feature_dictionary.csv',index=False)
extended=CommercialFeatures('extended').fit_transform(raw)
profiles=[]
for col in CORE+EXTENDED:
    s=extended[col];profiles.append({'feature':col,'nonmissing_n':int(s.notna().sum()),'missing_or_ineligible_n':int(s.isna().sum()),
      'min':s.min(),'median':s.median(),'p99':s.quantile(.99),'max':s.max(),
      'handling':'No row deletion; invalid domain -> missing; train-fitted median and indicator. Linear model clips numeric extremes on fold training only.'})
pd.DataFrame(profiles).to_csv(BASE/'tables/engineered_feature_domains.csv',index=False)
print('Design fixed:',split_rows,flush=True)

