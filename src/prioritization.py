"""Outcome-independent rankings and original greedy resource-accounting policy."""
import numpy as np


def rank_order(scores,tie_key):
    return np.lexsort((np.asarray(tie_key),-np.asarray(scores)))


def revenue_exposure(probability,revenue):
    """Assumed probability-weighted monthly exposure, not retained revenue."""
    return np.asarray(probability)*np.asarray(revenue)


def select_under_budget(scores,tie_key,cash_cost,reserve_cost,contact_cap,
                        cash_budget=np.inf,reserve_budget=np.inf,eligible=None,positive_value=None):
    order=rank_order(scores,tie_key)
    if contact_cap<=0:return np.array([],dtype=int)
    if eligible is not None:order=order[np.asarray(eligible,dtype=bool)[order]]
    if positive_value is not None:order=order[np.asarray(positive_value)[order]>0]
    cash_values=np.asarray(cash_cost);reserve_values=np.asarray(reserve_cost)
    chosen=[];cash=0.;reserve=0.
    for j in order:
        c=cash_values[j];r=reserve_values[j]
        if c<0 or r<0:raise ValueError('Resource costs must be nonnegative')
        if cash+c<=cash_budget+1e-9 and reserve+r<=reserve_budget+1e-9:
            chosen.append(j);cash+=c;reserve+=r
        if len(chosen)>=contact_cap:break
    return np.asarray(chosen,dtype=int)
