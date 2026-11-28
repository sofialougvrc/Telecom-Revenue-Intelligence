# Independent algebra checks and explicit hypothetical decision model.
def primary(p,s,R,D,m,H,C):
    v0=(1-p)*R*m*H
    v1=(1-p+p*s)*(R-D)*m*H-C
    return v1-v0
def frontier(p,s,R,m,H,C):
    q=1-p+p*s
    return np.divide(p*s*R-C/(m*H),q,out=np.full(np.broadcast(p,q,R).shape,np.nan),where=q>0)
def corrected(p,prior):
    return expit(logit(np.clip(p,1e-9,1-1e-9))+logit(prior)-logit(TRAIN_PRIOR))
def economics(df,sc):
    p=corrected(df.LightGBM_selected_probability.to_numpy(),sc['prior'])
    R=df.rev_Mean.to_numpy();D=df.ovrrev_Mean.to_numpy()*sc['concession_fraction']
    a,m,s,H,t,C0,C1=[sc[k] for k in ['acceptance','margin','effectiveness','horizon','departure_month','contact_cost','accepted_cost']]
    L=max(0,H-t);A0=(1-p)*H+p*min(t,H);A=A0+p*s*L
    gross=a*p*s*R*L
    natural=a*D*(1-p)*H;before=a*D*p*min(t,H);saved=a*D*p*s*L
    discounts=natural+before+saved;cash=np.full(len(df),C0+a*C1)
    delta=m*gross-discounts-cash
    dmax=np.divide(m*R*p*s*L-C1-C0/a,A,out=np.full(len(df),np.nan),where=A>0) if a>0 else np.full(len(df),np.nan)
    denom=p*L*(m*R-D)
    smin=np.divide(D*A0+C1+C0/a,denom,out=np.full(len(df),np.inf),where=denom>0) if a>0 else np.full(len(df),np.inf)
    # Full-horizon discount commitment reserve avoids hiding unequal offer budgets.
    reserve=cash+a*D*H
    return pd.DataFrame({'p_assumed':p,'R':R,'D':D,'expected_incremental_retained':a*p*s,
       'gross_incremental_revenue':gross,'stayer_cannibalization':natural,'predeparture_discounts':before,
       'rescued_period_discounts':saved,'total_discounts':discounts,'incremental_revenue':gross-discounts,
       'intervention_cash':cash,'incremental_contribution':delta,'Dmax_extended':dmax,
       'break_even_effectiveness':smin,'commitment_reserve':reserve},index=df.index)
checks=[]
for p,s,R,m,H,C in itertools.product([0,.01,.3,1],[0,.1,.8],[20.,100.],[.4,.8],[3.,12.],[0.,5.]):
    q=1-p+p*s;D=3.
    direct=primary(p,s,R,D,m,H,C)
    expanded=m*H*(p*s*R-q*D)-C
    assert np.isclose(direct,expanded,atol=1e-10)
    if q>0:
        d=float(frontier(p,s,R,m,H,C))
        assert np.isclose(primary(p,s,R,d,m,H,C),0,atol=1e-9)
    checks.append({'p':p,'s':s,'R':R,'m':m,'H':H,'C':C,'delta_direct':direct,'delta_expanded':expanded,'passed':True})
save(checks,'primary_algebra_grid_checks')
scenarios=[
 dict(name='Conservative',prior=.01,margin=.4,effectiveness=.05,acceptance=.2,horizon=3.,departure_month=1.5,contact_cost=2.,accepted_cost=8.,concession_fraction=.25,fixed_cost=5000.),
 dict(name='Base',prior=.03,margin=.6,effectiveness=.2,acceptance=.4,horizon=6.,departure_month=1.5,contact_cost=2.,accepted_cost=5.,concession_fraction=.25,fixed_cost=5000.),
 dict(name='Optimistic',prior=.05,margin=.75,effectiveness=.4,acceptance=.6,horizon=12.,departure_month=1.5,contact_cost=1.,accepted_cost=3.,concession_fraction=.1,fixed_cost=5000.)]
save(scenarios,'financial_assumptions')
base=scenarios[1]
R=test.rev_Mean;M=test.totmrc_Mean;O=test.ovrrev_Mean
valid=R.notna()&M.notna()&O.notna()&(R>0)&(M>=0)&(O>=0)&(O<=R)
switch=valid&(O>0)
cohort=test.loc[switch].copy().reset_index(drop=True)
audit=[{'step':'Frozen reused holdout','n':len(test),'excluded_since_previous':0},
 {'step':'Financial billing eligibility: R>0, MRC>=0, 0<=overage<=R, all observed','n':int(valid.sum()),'excluded_since_previous':int((~valid).sum())},
 {'step':'Switch simulation: positive observed overage','n':len(cohort),'excluded_since_previous':int((valid&~switch).sum())}]
save(audit,'commercial_cohort_flow')
assert len(cohort)>1000 and cohort.Customer_ID.is_unique
def rank_ids(df,ec,policy):
    score={'A Risk':ec.p_assumed,'B Revenue':ec.p_assumed*ec.R,'C RELAY':ec.incremental_contribution}[policy]
    return np.lexsort((df.Customer_ID.to_numpy(),-score.to_numpy()))
def select(df,ec,policy,K,cash_budget=np.inf,reserve_budget=np.inf,positive_only=False):
    idx=[];cash=0.;reserve=0.
    order=rank_ids(df,ec,policy)
    if positive_only:order=order[ec.incremental_contribution.to_numpy()[order]>0]
    cash_values=ec.intervention_cash.to_numpy();reserve_values=ec.commitment_reserve.to_numpy()
    for j in order:
        c=cash_values[j];r=reserve_values[j]
        if cash+c<=cash_budget+1e-9 and reserve+r<=reserve_budget+1e-9:
            idx.append(j);cash+=c;reserve+=r
        if len(idx)>=K:break
    return np.asarray(idx,dtype=int)
def summarize(df,ec,idx,sc,policy,design,K,cash_budget=np.inf,reserve_budget=np.inf):
    e=ec.iloc[idx];d=df.iloc[idx];ch=d.churn.to_numpy();den=(df.rev_Mean*df.churn).sum()
    sums=e.select_dtypes('number').sum()
    contribution=sums.get('incremental_contribution',0.);cash=sums.get('intervention_cash',0.);fixed=sc['fixed_cost']
    net=contribution-fixed
    return dict(scenario=sc['name'],design=design,policy=policy,eligible_n=len(df),contact_cap=K,selected_n=len(idx),
      historical_churners=int(ch.sum()),historical_precision=float(ch.mean()) if len(ch) else np.nan,
      historical_monthly_revenue_associated_with_churners=float((d.rev_Mean*d.churn).sum()),
      share_historical_churner_revenue=float((d.rev_Mean*d.churn).sum()/den),
      historical_MRC_associated_with_churners=float((d.totmrc_Mean*d.churn).sum()),
      expected_incremental_retained=sums.get('expected_incremental_retained',0.),
      gross_incremental_revenue=sums.get('gross_incremental_revenue',0.),
      stayer_cannibalization=sums.get('stayer_cannibalization',0.),predeparture_discounts=sums.get('predeparture_discounts',0.),
      rescued_period_discounts=sums.get('rescued_period_discounts',0.),total_discounts=sums.get('total_discounts',0.),
      incremental_revenue=sums.get('incremental_revenue',0.),intervention_cash=cash,
      commitment_reserve=sums.get('commitment_reserve',0.),cash_budget=cash_budget,reserve_budget=reserve_budget,
      contribution_before_fixed=contribution,fixed_cost_if_launched=fixed,planned_net_contribution=net,
      maximum_justified_implementation_spend=max(0.,contribution),conditional_cash_ROI=net/(cash+fixed) if cash+fixed>0 else np.nan,
      conditional_resource_ROI=net/(cash+fixed+sums.get('total_discounts',0.)) if cash+fixed+sums.get('total_discounts',0.)>0 else np.nan,
      launch_gate_passed=bool(len(idx)>0 and net>0),net_with_common_no_launch_gate=net if len(idx)>0 and net>0 else 0.,
      cash_ROI_with_common_no_launch_gate=net/(cash+fixed) if len(idx)>0 and net>0 and cash+fixed>0 else np.nan)
policies=['A Risk','B Revenue','C RELAY']
rows=[];hist=[];gainrows=[]
for sc in scenarios:
    ec=economics(cohort,sc);K=int(len(cohort)*.1)
    cb=K*(sc['contact_cost']+sc['acceptance']*sc['accepted_cost'])
    rb=K*(sc['contact_cost']+sc['acceptance']*sc['accepted_cost']+sc['acceptance']*sc['horizon']*ec.D.median())
    for pol in policies:
        for mode,cb_,rb_,pos in [('Equal contacts',np.inf,np.inf,False),('Equal budgets',cb,rb,False),('Equal budgets + common viability gate',cb,rb,True)]:
            ids=select(cohort,ec,pol,K,cb_,rb_,pos)
            rows.append(summarize(cohort,ec,ids,sc,pol,mode,K,cb_,rb_))
    # Break-even identity checked for every eligible customer where a positive root is feasible.
    feasible=(ec.Dmax_extended>=0)&(ec.Dmax_extended<=ec.R)
    if feasible.any():
        p=ec.p_assumed.to_numpy();a=sc['acceptance'];m=sc['margin'];s=sc['effectiveness'];H=sc['horizon'];t=sc['departure_month'];L=H-t
        A=(1-p)*H+p*t+p*s*L
        atroot=a*(m*ec.R*p*s*L-ec.Dmax_extended*A-sc['accepted_cost'])-sc['contact_cost']
        assert np.allclose(atroot[feasible],0,atol=1e-9)
    ss=ec.break_even_effectiveness.to_numpy();mask=np.isfinite(ss)&(ss>=0)&(ss<=1)
    if mask.any():
        p=ec.p_assumed.to_numpy();a=sc['acceptance'];H=sc['horizon'];t=sc['departure_month'];L=H-t
        zero=a*(sc['margin']*ec.R*p*ss*L-ec.D*((1-p)*H+p*t+p*ss*L)-sc['accepted_cost'])-sc['contact_cost']
        assert np.allclose(zero[mask],0,atol=1e-8)
save(rows,'policy_financial_comparison')
financial=pd.DataFrame(rows)
# Exact capacity historical backtests in both all-billing and positive-overage populations.
for population,df in [('Financially eligible',test.loc[valid].copy().reset_index(drop=True)),('Positive overage',cohort)]:
    for prior in [.01,.03,.05,.1,TRAIN_PRIOR]:
        sc={**base,'prior':prior,'name':str(prior)};ec=economics(df,sc)
        for cap in [.05,.1,.2]:
            K=int(len(df)*cap)
            for pol in policies:
                ids=select(df,ec,pol,K)
                hist.append({**summarize(df,ec,ids,sc,pol,'Historical exact capacity',K),'population':population,'capacity_fraction':cap,'assumed_prior':prior})
        if population=='Positive overage' and prior==.03:
            for pol in policies:
                order=rank_ids(df,ec,pol);v=(df.rev_Mean*df.churn).to_numpy()[order]
                y=df.churn.to_numpy()[order]
                for k in np.unique(np.r_[1,np.linspace(1,len(df),101).astype(int)]):
                    gainrows.append({'policy':pol,'contact_fraction':k/len(df),'churner_revenue_capture':v[:k].sum()/v.sum(),
                      'churner_capture':y[:k].sum()/y.sum(),'n':k,'eligible_n':len(df)})
save(hist,'historical_targeting_backtest');save(gainrows,'historical_revenue_gains')
# Paired customer bootstrap; rerank each resample and preserve identical contact capacity.
boot=[];ec=economics(cohort,base);K=int(len(cohort)*.1)
for b in range(300):
    ii=rng.integers(0,len(cohort),len(cohort));d=cohort.iloc[ii].reset_index(drop=True);e=ec.iloc[ii].reset_index(drop=True)
    captures={}
    for pol in ['A Risk','B Revenue']:
        jj=select(d,e,pol,K);captures[pol]=(d.rev_Mean*d.churn).iloc[jj].sum()/(d.rev_Mean*d.churn).sum()
    boot.append(captures['B Revenue']-captures['A Risk'])
save([{'comparison':'B minus A historical churner monthly revenue share, positive-overage cohort, top10%, prior3%',
       'bootstrap_n':300,'CI_low':np.quantile(boot,.025),'CI_high':np.quantile(boot,.975),
       'scope':'Paired customer bootstrap conditional on frozen reused-holdout model and eligibility; not treatment profit or external validation'}],'targeting_bootstrap')
# Row-level decision support: every held-out customer, exclusions explicit, no realized outcomes used to rank.
customer=test[['Customer_ID','actual_churn','rev_Mean','totmrc_Mean','ovrrev_Mean','LightGBM_selected_probability']].copy()
customer['financial_billing_eligible']=valid;customer['Switch_simulation_eligible']=switch
for prior in [.01,.03,.05,.1]:
    customer[f'hypothetical_p_prior_{prior}']=corrected(customer.LightGBM_selected_probability,prior)
    customer[f'hypothetical_monthly_exposure_prior_{prior}']=customer[f'hypothetical_p_prior_{prior}']*customer.rev_Mean.where(valid)
ft=model.named_steps['features'].transform(test)
flags={'severe_engagement_diagnostic':(ft.usage_3_to_6<.5)|(ft.calls_3_to_6<.5),
       'device_and_engagement_diagnostic':(ft.eqpdays>=531)&(ft.usage_3_to_6<.8),
       'service_reliability_diagnostic':ft.voice_failure_rate>=.0868167,
       'subscription_reconciliation':ft.household_gap>=1,
       'overage_plan_review':ft.ovrrev_Mean>=20.175}
for k,v in flags.items():customer[k]=v.fillna(False).values
customer['primary_diagnostic']=np.select([customer[k] for k in flags],list(flags),default='No rule-based diagnostic flag')
customer['diagnostic_scope']='Overlapping indicators, not proven effective interventions; primary label follows listed order, not causal priority'
ee=economics(cohort,base);ee.insert(0,'Customer_ID',cohort.Customer_ID)
customer=customer.merge(ee,on='Customer_ID',how='left',validate='one_to_one')
customer.to_csv(BASE/'evidence/customer_decision_support.csv',index=False)
save([{'scenario':sc['name'],'eligible_n':len(cohort),'positive_customer_EV_n':int((economics(cohort,sc).incremental_contribution>0).sum()),
       'nonnegative_Dmax_n':int((economics(cohort,sc).Dmax_extended>=0).sum()),
       'median_Dmax':economics(cohort,sc).Dmax_extended.median(),
       'fraction_required_s_above_1':(economics(cohort,sc).break_even_effectiveness>1).mean()} for sc in scenarios],'frontier_feasibility')
print('Financial policies, historical captures, row-level evidence and break-even identities executed.',flush=True)

