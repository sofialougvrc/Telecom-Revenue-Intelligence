"""Probability evaluation and development-only calibration from the project."""
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss,precision_score,recall_score,f1_score,accuracy_score
from .modeling import SEED


def metrics(actual,p,threshold=.5):
    predicted=np.asarray(p)>=threshold
    return {'n':len(actual),'churned':int(np.asarray(actual).sum()),'prevalence':float(np.mean(actual)),
      'roc_auc':roc_auc_score(actual,p),'average_precision_AP':average_precision_score(actual,p),
      'precision':precision_score(actual,predicted,zero_division=0),'recall':recall_score(actual,predicted,zero_division=0),
      'f1':f1_score(actual,predicted,zero_division=0),'accuracy':accuracy_score(actual,predicted),
      'brier':brier_score_loss(actual,p),'log_loss':log_loss(actual,p),'threshold':threshold}


def fit_calibrator(method,p,actual):
    if method=='raw':return None
    if method=='sigmoid':
        return LogisticRegression(C=1e6,max_iter=1000,random_state=SEED).fit(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1),actual)
    if method!='isotonic':raise ValueError('Unknown calibration method')
    return IsotonicRegression(out_of_bounds='clip').fit(p,actual)


def apply_calibrator(method,cal,p):
    if method=='raw':return np.asarray(p)
    if method=='sigmoid':return cal.predict_proba(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1))[:,1]
    if method!='isotonic':raise ValueError('Unknown calibration method')
    return cal.predict(p)


def choose_calibration(options,tolerance=.0005):
    """Original preference: raw, sigmoid, isotonic within development Brier tolerance."""
    best=min(row['brier'] for row in options)
    return next(method for method in ['raw','sigmoid','isotonic']
        if any(row['calibration']==method and row['brier']<=best+tolerance for row in options))


def prior_adjustment(probabilities,source_prior,target_prior,clip=1e-9):
    """Label-shift arithmetic; both priors must be supplied, not inferred as production truth."""
    if not 0<source_prior<1 or not 0<target_prior<1:raise ValueError('Priors must be strictly between zero and one')
    return expit(logit(np.clip(probabilities,clip,1-clip))+logit(target_prior)-logit(source_prior))
