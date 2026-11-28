"""Original model families and fold-local pipeline construction.

The exact raw-schema factory is retained below; original configurations are in configuration.py. Prepared-frame helpers support component tests and do not replace the submitted workflow.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from .preprocessing import make_preprocessor

SEED=20261128


def make_prepared_pipeline(family,params,numeric_columns,categorical_columns,seed=SEED):
    preprocess=make_preprocessor(numeric_columns,categorical_columns,linear=family=='Logistic regression')
    if family=='Dummy':est=DummyClassifier(strategy='prior')
    elif family=='Logistic regression':est=LogisticRegression(max_iter=1500,random_state=seed,**params)
    elif family=='LightGBM':
        from lightgbm import LGBMClassifier
        est=LGBMClassifier(objective='binary',learning_rate=.05,n_jobs=2,random_state=seed,
            deterministic=True,force_col_wise=True,verbosity=-1,**params)
    elif family=='XGBoost':
        from xgboost import XGBClassifier
        est=XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',
            learning_rate=.05,n_jobs=2,random_state=seed,verbosity=0,**params)
    else:raise ValueError('Unknown model family')
    return Pipeline([('preprocess',preprocess),('model',est)])


def cross_validate_config(X,y,family,params,numeric_columns,categorical_columns,seed=SEED):
    """Recreate a fresh preprocessing/model pipeline inside each original CV fold."""
    y=np.asarray(y);out=np.empty(len(y));rows=[]
    folds=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed)
    for fold,(a,b) in enumerate(folds.split(X,y),start=1):
        model=make_prepared_pipeline(family,params,numeric_columns,categorical_columns,seed)
        model.fit(X.iloc[a],y[a]);p=model.predict_proba(X.iloc[b])[:,1];out[b]=p
        rows.append({'fold':fold,'roc_auc':roc_auc_score(y[b],p),
            'average_precision':average_precision_score(y[b],p),'brier':brier_score_loss(y[b],p)})
    return rows,out


def native_tree_contributions(pipeline,X):
    """Validate native LightGBM SHAP/raw-score additivity; not a causal estimate."""
    if 'features' in pipeline.named_steps:X=pipeline.named_steps['features'].transform(X)
    transformed=pipeline.named_steps['preprocess'].transform(X)
    estimator=pipeline.named_steps['model']
    values=np.asarray(estimator.predict(transformed,pred_contrib=True))
    raw=estimator.predict(transformed,raw_score=True)
    if not np.allclose(values.sum(axis=1),raw,atol=1e-10):
        raise AssertionError('Contribution additivity failed')
    return values


def select_representation(rows,tolerance=.002):
    """Original block-level tolerance rule; rows must come from development CV."""
    result=pd.DataFrame(rows)
    best=result.cv_mean_roc_auc.max()
    core=result.loc[result.representation=='core','cv_mean_roc_auc']
    if len(core) and float(core.iloc[0])>=best-tolerance:return 'core'
    return next(name for name in ['raw','core','extended']
        if any((result.representation==name)&(result.cv_mean_roc_auc>=best-tolerance)))


def choose_preferred_family(development_summary,auc_tolerance=.005,brier_tolerance=.0005):
    """Original pre-holdout selection rule; never pass test outcomes to this function."""
    selection=development_summary.copy()
    non_dummy=selection.model!='Dummy'
    best=selection.loc[non_dummy,'cv_mean_roc_auc'].max()
    candidate=non_dummy&(selection.cv_mean_roc_auc>=best-auc_tolerance)
    minimum=selection.loc[candidate,'brier'].min()
    eligible=selection[candidate&(selection.brier<=minimum+brier_tolerance)].copy()
    eligible['simplicity']=eligible.model.map({'Logistic regression':0,'LightGBM':1,'XGBoost':2})
    eligible=eligible.sort_values(['worst_eligible_subgroup_auc','simplicity'],ascending=[False,True])
    return eligible.iloc[0].model

# Exact original raw-schema model factory, preserved from the submitted project.
from .feature_schema import CommercialFeatures,NumericClipper,numeric_columns,CATEGORICAL
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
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
