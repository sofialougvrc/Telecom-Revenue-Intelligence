sensitivity=[]
parameter_dictionary=[
 ('p','Probability of departure in the documented target window under business as usual','Model scenario; production probability unverified'),
 ('s','Fraction of otherwise expected departures prevented, conditional on accepting','Hypothetical incremental response, not learned from churn labels'),
 ('R','Baseline monthly customer revenue in MU','Observed rev_Mean, assumed to persist over horizon'),
 ('D','Monthly concession in MU; fraction of observed overage','Hypothetical offer, not an observed replacement tariff'),
 ('m','Baseline contribution margin fraction','Hypothetical; costs unavailable'),
 ('H','Evaluation horizon in months','Hypothetical; no measured survival curve'),
 ('C','Original-model delivery cost per contacted customer, MU','Hypothetical; full acceptance in original formula'),
 ('a','Acceptance probability','Hypothetical and assumed independent of counterfactual churn'),
 ('C0','Contact delivery cost for every selected customer, MU','Hypothetical'),
 ('C1','Additional cost for each accepted offer, MU','Hypothetical'),
 ('tau','Departure month for otherwise departing customers','Hypothetical within documented 31–60-day event window'),
 ('F','Fixed implementation expense per evaluated portfolio, MU','Hypothetical; no extrapolation to Company A scale')]
save(pd.DataFrame(parameter_dictionary,columns=['symbol','definition','evidence_status']),'financial_parameter_dictionary')
# Predeclared broad grid, not tuned to create a positive result.
for prior,m,s,f in itertools.product([.01,.03,.05,.1],[.4,.6,.8],[0,.05,.1,.2,.4],[0,.1,.25,.5]):
    sc={**base,'name':'Grid','prior':prior,'margin':m,'effectiveness':s,'concession_fraction':f}
    ec=economics(cohort,sc);K=int(len(cohort)*.1)
    cb=K*(sc['contact_cost']+sc['acceptance']*sc['accepted_cost'])
    rb=K*(sc['contact_cost']+sc['acceptance']*sc['accepted_cost']+sc['acceptance']*sc['horizon']*ec.D.median())
    for pol in policies:
        ii=select(cohort,ec,pol,K,cb,rb,True)
        sensitivity.append({**summarize(cohort,ec,ii,sc,pol,'Common budgets and viability',K,cb,rb),
          'prior':prior,'margin':m,'effectiveness':s,'concession_fraction':f,
          'scope':'Hypothetical label shift and response; fixed costs charged in planned launch, zero if no launch. D=0 does not prove contact effectiveness.'})
save(sensitivity,'financial_sensitivity_grid')
sens=pd.DataFrame(sensitivity)
other=[]
for parameter,values in [('acceptance',[.2,.4,.6]),('horizon',[3.,6.,12.]),('contact_cost',[0.,2.,5.]),('accepted_cost',[0.,5.,10.]),('fixed_cost',[0.,5000.,20000.]),('departure_month',[1.,1.5,2.])]:
    for value in values:
        sc={**base,parameter:value};ec=economics(cohort,sc);K=int(len(cohort)*.1)
        cb=K*(sc['contact_cost']+sc['acceptance']*sc['accepted_cost'])
        rb=K*(sc['contact_cost']+sc['acceptance']*sc['accepted_cost']+sc['acceptance']*sc['horizon']*ec.D.median())
        for pol in policies:
            ii=select(cohort,ec,pol,K,cb,rb,True)
            other.append({**summarize(cohort,ec,ii,sc,pol,'One assumption varied',K,cb,rb),'parameter':parameter,'value':value})
save(other,'financial_other_sensitivity')
# Compare original frontier with alternatives at an illustrative actual revenue, not a synthetic customer claim.
representative_R=float(cohort.rev_Mean.median());representative_O=float(cohort.ovrrev_Mean.median())
front=[]
for p in np.linspace(0,.5,101):
    for s in [.1,.2,.4]:
        m=.6;H=6.;t=1.5;a=.4;C0=2.;C1=5.;R=representative_R
        q=1-p+p*s;A0=(1-p)*H+p*t;A=A0+p*s*(H-t)
        # Original uses delivery cost per targeted customer; all-acceptance C is C0+C1.
        original=float(frontier(p,s,R,m,H,C0+C1))
        dollar_for_dollar=(m*p*s*R-(C0+C1)/H)/q if q else np.nan
        extended=(m*R*p*s*(H-t)-C1-C0/a)/A if A>0 else np.nan
        front.append({'p_assumed':p,'s_assumed':s,'R_actual_cohort_median':R,'Dmax_original':original,
                     'Dmax_fixed_cost_discount':dollar_for_dollar,'Dmax_acceptance_timing':extended})
save(front,'concession_frontier_curves')
# Portfolio break-even response at fixed selected portfolio: solve linear Delta(s) exactly.
breaks=[]
for sc in scenarios:
    ec=economics(cohort,sc);K=int(len(cohort)*.1)
    for pol in policies:
        ii=select(cohort,ec,pol,K)
        zero=economics(cohort,{**sc,'effectiveness':0}).iloc[ii].incremental_contribution.sum()
        one=economics(cohort,{**sc,'effectiveness':1}).iloc[ii].incremental_contribution.sum()
        slope=one-zero
        smin=(sc['fixed_cost']-zero)/slope if slope>0 else np.inf
        breaks.append({'scenario':sc['name'],'policy':pol,'selected_n':len(ii),
          'portfolio_break_even_s_including_fixed':smin,'feasible_s_le_1':smin<=1,
          'portfolio_fixed_rank_delta_at_s0':zero,'portfolio_fixed_rank_slope':slope,
          'scope':'Ranking frozen at scenario assumptions; response constant across customers; s may exceed 1, meaning no feasible rescue rate'})
save(breaks,'portfolio_break_even')
# Proposed pilot: SD and treatment effect are assumptions, not measured profit variance.
power=[];alpha=.05/2;zsum=norm.ppf(1-alpha/2)+norm.ppf(.8)
for sd,delta in itertools.product([100.,250.,500.],[1.,3.,5.]):
    n=int(np.ceil(2*zsum**2*sd**2/delta**2))
    de=1+(2-1)*.05
    power.append({'profit_SD_assumed_MU':sd,'ITT_profit_effect_assumed_MU':delta,'two_sided_alpha_each_contrast':alpha,
      'power':.8,'n_per_arm_independent':n,'total_three_arm_n':3*n,
      'n_per_arm_with_assumed_cluster_DE_1_05_and_5pct_missing':int(np.ceil(n*de/.95)),
      'per_contact_effect_at_10pct_capacity':delta/.1,
      'scope':'Normal approximation, equal arms, two primary contrasts; SD/effect/ICC/cluster size/missingness all hypothetical'})
save(power,'proposed_pilot_power')
save([{'n_per_arm':n,'SD_assumed':sd,'MDE_80pct_power_MU_per_eligible':zsum*np.sqrt(2*sd*sd/n)}
      for n,sd in itertools.product([2000,5000,10000],[100.,250.,500.])],'proposed_pilot_MDE')
# Commercial diagnostic segment comparison in reused holdout; overlapping rows never summed.
segs=CURRENT_SEGMENTS.copy(deep=True)
segment_test=segs.loc[segs.split=='test_reused'].copy()
save(segment_test,'commercial_segment_evidence')
save([{**summarize(cohort,economics(cohort,{**base,'prior':prior}),
    select(cohort,economics(cohort,{**base,'prior':prior}),'C RELAY',int(len(cohort)*.1)),
    {**base,'name':label},'C RELAY','Probability assumption illustration',int(len(cohort)*.1)),
    'prior_assumed':prior,'warning':'Neither is a verified production probability. Near-balanced sample probabilities can badly inflate simulated benefits.'}
    for prior,label in [(TRAIN_PRIOR,'Unadjusted sample probability (invalid production assumption)'),(.03,'Hypothetical 3% label-shift correction')]],'probability_assumption_impact')
print('Sensitivity grid and proposed pilot power executed.',flush=True)

