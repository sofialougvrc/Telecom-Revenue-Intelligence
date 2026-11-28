from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.base import BaseEstimator,TransformerMixin
import joblib

X=data[features].copy();y=data.churn
class TrainClipper(BaseEstimator,TransformerMixin):
    def __init__(self,n_continuous):self.n_continuous=n_continuous
    def fit(self,X,y=None):
        self.lo_=np.quantile(X,.005,axis=0);self.hi_=np.quantile(X,.995,axis=0)
        self.lo_[self.n_continuous:]=-np.inf;self.hi_[self.n_continuous:]=np.inf
        return self
    def transform(self,X):return np.clip(X,self.lo_,self.hi_)

def prep(nums,cats,indicators=True,linear=False):
    steps=[('imputer',SimpleImputer(strategy='median',add_indicator=indicators))]
    if linear:steps.extend([('clip',TrainClipper(len(nums))),('scale',StandardScaler())])
    components=[]
    if nums:components.append(('numeric',Pipeline(steps),nums))
    if cats:components.append(('nominal',Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value='<MISSING>')),
      ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats))
    return ColumnTransformer(components)
def hgb():return HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,learning_rate=.07,
    l2_regularization=10,min_samples_leaf=100,early_stopping=True,random_state=SEED)
equipment=['eqpdays','phones','models','hnd_price','new_cell','dualband','refurb_new','hnd_webcap']
specs={
 'Primary operational HGB':(num_features,cat_features,True,False),
 'Operational HGB without numeric missing indicators':(num_features,cat_features,False,False),
 'Operational HGB without equipment':([c for c in num_features if c not in equipment],[],True,False),
 'Tenure only HGB':(['months'],[],False,False),
 'Tenure plus equipment HGB':(['months']+[c for c in equipment if c in num_features],[c for c in equipment if c in cat_features],True,False),
 'Operational logistic comparator':(num_features,cat_features,True,True)}
pipe_models={};scores=[];probabilities={}
def validation_scores(name,p):
    actual=y.iloc[val_idx].to_numpy();order=np.argsort(-p,kind='stable')[:int(.1*len(p))]
    v=data.iloc[val_idx].iloc[order];allv=data.iloc[val_idx]
    return {'model':name,'split':'validation only; diagnostic, no test model selection',
     'roc_auc':roc_auc_score(actual,p),'average_precision':average_precision_score(actual,p),'brier_score':brier_score_loss(actual,p),
     'top10_n':len(order),'top10_churn_rate':actual[order].mean(),
     'top10_observed_churner_monthly_billing_sum':v.loc[v.churn==1,'rev_Mean'].sum(),
     'share_of_validation_churner_monthly_billing':v.loc[v.churn==1,'rev_Mean'].sum()/allv.loc[allv.churn==1,'rev_Mean'].sum(),
     'interpretation':'Predictive enrichment/historical billing capture, not incremental retention value'}
for name,(nums,cats,ind,linear) in specs.items():
    pipe=Pipeline([('preprocess',prep(nums,cats,ind,linear)),('classifier',LogisticRegression(C=1,max_iter=1500,random_state=SEED) if linear else hgb())])
    pipe.fit(X.iloc[train_idx],y.iloc[train_idx]);p=pipe.predict_proba(X.iloc[val_idx])[:,1]
    pipe_models[name]=pipe;probabilities[name]=p;scores.append(validation_scores(name,p))
    print(name,scores[-1]['roc_auc'],flush=True)

# Only allowed operational missingness; no demographics, credit codes, geography or their availability.
MX=X.isna().astype(int)
missing_model=LogisticRegression(C=1,max_iter=1000,random_state=SEED)
missing_model.fit(MX.iloc[train_idx],y.iloc[train_idx]);p=missing_model.predict_proba(MX.iloc[val_idx])[:,1]
probabilities['Operational missingness only logistic']=p
scores.append(validation_scores('Operational missingness only logistic',p))
store('preprocessing_and_equipment_ablation',pd.DataFrame(scores))

# Paired validation-customer bootstrap differences avoid treating shared predictions as independent.
comparisons=[('Primary operational HGB','Operational HGB without numeric missing indicators'),
 ('Primary operational HGB','Operational HGB without equipment'),
 ('Tenure plus equipment HGB','Tenure only HGB')]
rng=np.random.default_rng(SEED);deltas=[];actual=y.iloc[val_idx].to_numpy()
for a,b in comparisons:
    aa=probabilities[a];bb=probabilities[b];vals=[]
    for _ in range(250):
        ii=rng.integers(0,len(actual),len(actual));vals.append(roc_auc_score(actual[ii],aa[ii])-roc_auc_score(actual[ii],bb[ii]))
    deltas.append({'model_a':a,'model_b':b,'validation_auc_difference':roc_auc_score(actual,aa)-roc_auc_score(actual,bb),
      'paired_bootstrap_ci_low':np.quantile(vals,.025),'paired_bootstrap_ci_high':np.quantile(vals,.975),
      'replicates':250,'note':'Same validation rows; exploratory fixed ablation, not causal; no tuning on test'})
store('ablation_paired_bootstrap',pd.DataFrame(deltas))

primary=pipe_models['Primary operational HGB']
assert primary.named_steps['preprocess'].feature_names_in_.tolist()==features
transformed=primary.named_steps['preprocess'].transform(X.iloc[val_idx])
assert np.isfinite(transformed).all()
for scope,ix in [('training',train_idx),('validation',val_idx),('test_reused',test_idx)]:
    matrix=primary.named_steps['preprocess'].transform(X.iloc[ix])
    assert len(matrix)==len(ix) and np.isfinite(matrix).all()
    flow.append({'step':'Primary imputation and nominal encoding','scope':scope,'records_before':len(ix),'records_after':len(matrix),
      'records_removed_from_primary':0,'records_allocated_elsewhere':0,'records_outside_analysis_scope':0,
      'affected_records_or_cells':0,'explanation':'Fit on training only; transform without filtering rows. Primary tree inputs are not clipped or scaled.'})
pd.DataFrame(flow).to_csv(BASE/'tables/sample_flow.csv',index=False)
fitted=[]
imp=primary.named_steps['preprocess'].named_transformers_['numeric'].named_steps['imputer']
for c,value in zip(num_features,imp.statistics_):fitted.append({'column':c,'training_median':value,'training_missing_n':int(X[c].iloc[train_idx].isna().sum()),'validation_missing_n':int(X[c].iloc[val_idx].isna().sum())})
store('training_preprocessing_parameters',pd.DataFrame(fitted))
unseen=[]
for col in cat_features:
    levels=set(X[col].iloc[train_idx].dropna());
    for split,ix in [('validation',val_idx),('test_reused',test_idx)]:
        s=X[col].iloc[ix];unseen.append({'column':col,'split':split,'unseen_nonmissing_n':int((s.notna()&~s.isin(levels)).sum()),'rule':'one-hot ignore unseen; no encoder refit'})
store('unseen_category_checks',pd.DataFrame(unseen))
fp=pipe_models['Operational logistic comparator'].named_steps['preprocess'].named_transformers_['numeric']
trainimp=fp.named_steps['imputer'].transform(X[num_features].iloc[train_idx]);clip=fp.named_steps['clip']
cliprows=[]
for j,col in enumerate(num_features):
    cliprows.append({'feature':col,'training_p005_after_imputation':clip.lo_[j],'training_p995_after_imputation':clip.hi_[j],
     'training_transformed_cells_outside_bounds':int(((trainimp[:,j]<clip.lo_[j])|(trainimp[:,j]>clip.hi_[j])).sum()),
     'scope':'Logistic model view only; primary HGB, ledger and EDA values unchanged'})
store('linear_model_clipping',pd.DataFrame(cliprows))
pd.DataFrame({'Customer_ID':data.Customer_ID.iloc[val_idx].to_numpy(),'actual_churn':actual,
 'primary_validation_prediction':probabilities['Primary operational HGB']}).to_csv(BASE/'evidence/validation_predictions.csv',index=False)
assert hashlib.sha256(pd.util.hash_pandas_object(raw,index=True).values.tobytes()).hexdigest()==raw_digest
assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==source_manifest['archive_sha256']
print('Pipeline fitted and exported; raw dataframe and archive integrity unchanged.')
