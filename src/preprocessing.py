"""Original train-fitted clipping, imputation and nominal encoding methodology."""
import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler


class NumericClipper(BaseEstimator,TransformerMixin):
    """Training quantiles only; preserve binary missing-indicator columns."""
    def __init__(self,n_continuous):self.n_continuous=n_continuous
    def fit(self,X,y=None):
        self.low_=np.quantile(X,.005,axis=0);self.high_=np.quantile(X,.995,axis=0)
        self.low_[self.n_continuous:]=-np.inf;self.high_[self.n_continuous:]=np.inf
        return self
    def transform(self,X):return np.clip(X,self.low_,self.high_)


def make_preprocessor(numeric_columns,categorical_columns,linear=False):
    steps=[('impute',SimpleImputer(strategy='median',add_indicator=True))]
    if linear:steps += [('clip',NumericClipper(len(numeric_columns))),('scale',StandardScaler())]
    return ColumnTransformer([
        ('numeric',Pipeline(steps),numeric_columns),
        ('category',Pipeline([
            ('impute',SimpleImputer(strategy='constant',fill_value='<MISSING>')),
            ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))
        ]),categorical_columns)
    ])
