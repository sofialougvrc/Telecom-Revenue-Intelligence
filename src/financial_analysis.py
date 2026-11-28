"""Project financial mechanisms with caller-supplied assumptions and arrays.

No project revenue, scenario settings, estimated response or production prior
is included. Monetary units are unspecified. These are conditional models,
not estimates of causal intervention effectiveness.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from .evaluation import prior_adjustment


def primary(p,s,R,D,m,H,C):
    v0=(1-p)*R*m*H
    v1=(1-p+p*s)*(R-D)*m*H-C
    return v1-v0


def frontier(p,s,R,m,H,C):
    q=1-p+p*s
    return np.divide(p*s*R-C/(m*H),q,out=np.full(np.broadcast(p,q,R).shape,np.nan),where=q>0)


def diagnostic_financials(probability,revenue,*,acceptance,effectiveness,margin,
        horizon,departure_month,persistence,contact_cost,diagnostic_cost,
        escalation_rate,escalation_cost,extra_recovery_monthly_cost):
    """Array-interface refactor of the submitted diagnostic customer-finance function.

    Contact is charged to everyone, diagnostics to every acceptor, escalation
    to an assumed fraction of all acceptors, including natural stayers.
    """
    p,R=np.broadcast_arrays(np.asarray(probability,dtype=float),np.asarray(revenue,dtype=float))
    p=p.ravel();R=R.ravel()
    if np.any((p<0)|(p>1)) or np.any(R<0):raise ValueError('Financial inputs outside eligible domain')
    for v in [acceptance,effectiveness,margin,persistence,escalation_rate]:
        if not 0<=v<=1:raise ValueError('Probability/fraction outside domain')
    for v in [horizon,departure_month,contact_cost,diagnostic_cost,escalation_cost,extra_recovery_monthly_cost]:
        if v<0:raise ValueError('Costs and timing must be nonnegative')
    a=acceptance;s=effectiveness;m=margin
    T=max(0,horizon-departure_month)*persistence
    units=a*p*s*T;contribution_per_month=m*R-extra_recovery_monthly_cost
    contact=np.full(len(p),contact_cost);diag=np.full(len(p),a*diagnostic_cost)
    escalation=np.full(len(p),a*escalation_rate*escalation_cost);cash=contact+diag+escalation
    gross_revenue=units*R;recovery=units*extra_recovery_monthly_cost
    value=m*gross_revenue-recovery-cash
    dmax=p*s*T*contribution_per_month-contact_cost/a-escalation_rate*escalation_cost if a>0 else np.full(len(p),np.nan)
    gain_s1=a*p*T*contribution_per_month
    smin=np.divide(cash,gain_s1,out=np.full(len(p),np.inf),where=gain_s1>0)
    return pd.DataFrame({'expected_window_departures_prevented':a*p*s,'rescued_active_months':units,
        'gross_incremental_revenue':gross_revenue,'gross_incremental_contribution':m*gross_revenue,
        'contact_cash':contact,'diagnostic_cash':diag,'escalation_cash':escalation,'extra_recovery_cash':recovery,
        'diagnostic_cash_natural_stayers':diag*(1-p),'escalation_cash_natural_stayers':escalation*(1-p),
        'all_in_upfront_cash':cash,'incremental_contribution_before_fixed':value,
        'max_diagnostic_cost_per_acceptor_before_fixed':dmax,
        'max_all_in_cost_per_contact_before_fixed':gain_s1*s,
        'break_even_s_before_fixed':smin,'contribution_gain_at_s1':gain_s1})


def portfolio_economics(frame,fixed_cost):
    sums=frame.sum(numeric_only=True)
    before=sums.incremental_contribution_before_fixed;net=before-fixed_cost
    expenditure=sums.all_in_upfront_cash+sums.extra_recovery_cash+fixed_cost
    slope=sums.contribution_gain_at_s1
    return {'contribution_before_fixed':before,'planned_net_contribution':net,
        'maximum_justified_fixed_cost':max(0.,before),
        'break_even_effectiveness':(sums.all_in_upfront_cash+fixed_cost)/slope if slope>0 else np.inf,
        'conditional_ROI':net/expenditure if expenditure>0 else np.nan,
        'net_after_common_no_launch_gate':net if len(frame)>0 and net>0 else 0.}


def break_even_prior(source_probability,source_prior,revenue,settings,fixed_cost):
    def objective(prior):
        p=prior_adjustment(source_probability,source_prior,prior)
        return diagnostic_financials(p,revenue,**settings).incremental_contribution_before_fixed.sum()-fixed_cost
    low,high=1e-9,1-1e-9
    if objective(low)>=0:return 0.
    if objective(high)<=0:return np.nan
    return brentq(objective,low,high,xtol=1e-12)
