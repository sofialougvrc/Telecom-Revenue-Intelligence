"""Independent programming fixtures, unrelated to the course dataset or findings."""
import numpy as np
import pandas as pd


def make_synthetic_method_fixture(n=96,seed=17):
    if n<24:raise ValueError('Use enough fictional observations for disjoint slices')
    rng=np.random.default_rng(seed)
    X=pd.DataFrame({'f_a':rng.normal(size=n),'f_b':rng.normal(size=n),
                    'nominal':np.where(rng.random(n)>.5,'toy_a','toy_b')})
    X.loc[np.arange(0,n,11),'f_a']=np.nan
    y=pd.Series(np.resize([0,1],n)[rng.permutation(n)],name='synthetic_label')
    return X,y
