"""Original interval and multiplicity-control helpers; no empirical test results."""
import numpy as np
from scipy.stats import norm


def wilson(k,n):
    if n==0:return np.nan,np.nan
    p=k/n;z=norm.ppf(.975);den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return mid-half,mid+half


def bh(values):
    p=np.array(values,float);out=np.full(len(p),np.nan);valid=np.isfinite(p);v=p[valid]
    if len(v):
        order=np.argsort(v);qs=np.minimum.accumulate((v[order]*len(v)/np.arange(1,len(v)+1))[::-1])[::-1]
        tmp=np.empty(len(v));tmp[order]=np.minimum(qs,1);out[valid]=tmp
    return out
