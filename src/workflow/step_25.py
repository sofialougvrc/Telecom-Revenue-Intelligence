# Zero-concession intervention. All financial parameters below are unverified assumptions.
scenarios=[
 dict(name='Conservative',prior=.01,margin=.4,acceptance=.2,effectiveness=.05,horizon=3.,departure_month=1.5,persistence=.5,contact_cost=1.,diagnostic_cost=2.,escalation_rate=.3,escalation_cost=20.,extra_recovery_monthly_cost=0.,deployment_fixed=5000.,pilot_fixed=15000.),
 dict(name='Base',prior=.03,margin=.6,acceptance=.4,effectiveness=.2,horizon=6.,departure_month=1.5,persistence=.75,contact_cost=.5,diagnostic_cost=1.,escalation_rate=.15,escalation_cost=10.,extra_recovery_monthly_cost=0.,deployment_fixed=5000.,pilot_fixed=15000.),
 dict(name='Optimistic',prior=.05,margin=.75,acceptance=.6,effectiveness=.4,horizon=12.,departure_month=1.5,persistence=1.,contact_cost=.25,diagnostic_cost=.5,escalation_rate=.1,escalation_cost=5.,extra_recovery_monthly_cost=0.,deployment_fixed=5000.,pilot_fixed=15000.)]
save(scenarios,'scenario_assumptions');base=scenarios[1]
def customer_finance(df,model,sc):
    p=p_adjust(df,model,sc['prior']);R=df.rev_Mean.to_numpy()
    a,s,m,rho=[sc[k] for k in ['acceptance','effectiveness','margin','persistence']]
    T=max(0,sc['horizon']-sc['departure_month'])*rho
    units=a*p*s*T
    contribution_per_month=m*R-sc['extra_recovery_monthly_cost']
    contact=np.full(len(df),sc['contact_cost']);diag=np.full(len(df),a*sc['diagnostic_cost'])
    escalation=np.full(len(df),a*sc['escalation_rate']*sc['escalation_cost'])
    cash=contact+diag+escalation
    gross_revenue=units*R;recovery=units*sc['extra_recovery_monthly_cost']
    value=m*gross_revenue-recovery-cash
    dmax=p*s*T*contribution_per_month-sc['contact_cost']/a-sc['escalation_rate']*sc['escalation_cost'] if a>0 else np.full(len(df),np.nan)
    gain_s1=a*p*T*contribution_per_month
    smin=np.divide(cash,gain_s1,out=np.full(len(df),np.inf),where=gain_s1>0)
    return pd.DataFrame({'assumed_p':p,'R':R,'expected_window_departures_prevented':a*p*s,'rescued_active_months':units,
       'gross_incremental_revenue':gross_revenue,'gross_incremental_contribution':m*gross_revenue,
       'contact_cash':contact,'diagnostic_cash':diag,'escalation_cash':escalation,'extra_recovery_cash':recovery,
       'diagnostic_cash_natural_stayers':diag*(1-p),'escalation_cash_natural_stayers':escalation*(1-p),
       'all_in_upfront_cash':cash,'incremental_contribution_before_fixed':value,
       'max_diagnostic_cost_per_acceptor_before_fixed':dmax,'max_all_in_cost_per_contact_before_fixed':gain_s1*s,
       'break_even_s_before_fixed':smin,'contribution_gain_at_s1':gain_s1},index=df.index)
def aggregate(df,model,sc,ii,policy,design,cap,budget):
    d=df.iloc[ii];e=customer_finance(d,model,sc);n=len(d);sums=e.sum(numeric_only=True)
    F=sc['deployment_fixed'];value=sums.incremental_contribution_before_fixed;spend=sums.all_in_upfront_cash+sums.extra_recovery_cash
    gain_s1=sums.contribution_gain_at_s1
    smin=(sums.all_in_upfront_cash+F)/gain_s1 if gain_s1>0 else np.inf
    a=sc['acceptance'];T=max(0,sc['horizon']-sc['departure_month'])*sc['persistence']
    dmax=(sc['effectiveness']*gain_s1-n*sc['contact_cost']-n*a*sc['escalation_rate']*sc['escalation_cost']-F)/(n*a) if n*a>0 else np.nan
    # Root holds this roster and every other assumption fixed; no prevalence-driven reselection.
    def value_at_prior(prior):return customer_finance(d,model,{**sc,'prior':prior}).incremental_contribution_before_fixed.sum()-F
    if n and value_at_prior(1-1e-9)>0 and value_at_prior(1e-9)<0:
        prior_root=brentq(value_at_prior,1e-9,1-1e-9,xtol=1e-12)
    elif n and value_at_prior(1e-9)>=0:prior_root=0.
    else:prior_root=np.nan
    net=value-F;launched=n>0 and net>0
    return {'model':model,'scenario':sc['name'],'policy':policy,'design':design,'eligible_n':len(df),'contact_cap':cap,
       'selected_n':n,'unused_capacity':cap-n,'upfront_cash_budget':budget,'upfront_cash_used':sums.all_in_upfront_cash,
       'unused_upfront_budget':budget-sums.all_in_upfront_cash if np.isfinite(budget) else np.nan,
       'historical_churner_monthly_revenue':(d.churn*d.rev_Mean).sum(),
       'observed_sample_churn':d.churn.mean() if n else np.nan,'mean_assumed_production_p':e.assumed_p.mean() if n else np.nan,
       'expected_window_departures_prevented':sums.expected_window_departures_prevented,
       'gross_incremental_revenue':sums.gross_incremental_revenue,'gross_incremental_contribution':sums.gross_incremental_contribution,
       'contact_cash':sums.contact_cash,'diagnostic_cash':sums.diagnostic_cash,'escalation_cash':sums.escalation_cash,
       'extra_recovery_cash':sums.extra_recovery_cash,'stayer_diagnostic_cash':sums.diagnostic_cash_natural_stayers,
       'stayer_escalation_cash':sums.escalation_cash_natural_stayers,'contribution_before_fixed':value,
       'deployment_fixed_assumed':F,'planned_net_contribution':net,'max_justified_deployment_fixed':max(0.,value),
       'break_even_s_including_fixed':smin,'break_even_uniform_diagnostic_cost_per_acceptor_including_fixed':dmax,
       'break_even_uniform_diagnostic_cost_per_acceptor_before_fixed':dmax+F/(n*a) if n*a>0 else np.nan,
       'max_diagnostic_budget_per_contact_after_fixed':a*dmax if a>0 else np.nan,
       'break_even_production_prior_fixed_roster':prior_root,
       'conditional_ROI':net/(spend+F) if spend+F>0 else np.nan,'launch_gate_passed':launched,
       'net_after_common_no_launch_gate':net if launched else 0.,
       'ROI_after_no_launch_gate':net/(spend+F) if launched and spend+F>0 else np.nan}
financial_rows=[];frontier_rows=[]
for model in rosters:
    equal_n=len(rosters[model]['RELAY'])
    for sc in scenarios:
        unit=sc['contact_cost']+sc['acceptance']*(sc['diagnostic_cost']+sc['escalation_rate']*sc['escalation_cost'])
        for design,cap,budget,authorize in [('Natural contact cap',K,K*unit,False),('Equal contacts',equal_n,equal_n*unit,False),
          ('Equal total resource budget',K,K*unit,False),('Equal budget + common authorization',K,K*unit,True)]:
            for policy,candidates in rosters[model].items():
                cap_by_budget=int(np.floor((budget+1e-8)/unit)) if unit>0 else cap
                ii=candidates[:min(cap,cap_by_budget)]
                if authorize:
                    e=customer_finance(population.iloc[ii],model,sc)
                    ii=ii[e.incremental_contribution_before_fixed.to_numpy()>0]
                financial_rows.append(aggregate(population,model,sc,ii,policy,design,cap,budget))
        for label,ii in [('Diagnostic overlay',rosters[model]['RELAY']),('Broader revenue top decile',rosters[model]['Revenue'])]:
            e=customer_finance(population.iloc[ii],model,sc)
            frontier_rows.append({'model':model,'scenario':sc['name'],'population':label,'n':len(e),
              'positive_customer_EV_n':int((e.incremental_contribution_before_fixed>0).sum()),
              'median_max_diagnostic_cost_per_acceptor_before_fixed':e.max_diagnostic_cost_per_acceptor_before_fixed.median(),
              'median_max_all_in_cost_per_contact_before_fixed':e.max_all_in_cost_per_contact_before_fixed.median(),
              'median_break_even_s_before_fixed':e.break_even_s_before_fixed.median()})
financial=pd.DataFrame(financial_rows);save(financial,'diagnostic_policy_finance');save(frontier_rows,'customer_cost_frontier')
row_evidence=customer_finance(population,'LightGBM',base);row_evidence.insert(0,'Customer_ID',population.Customer_ID)
row_evidence.to_csv(BASE/'evidence/base_customer_financials.csv',index=False)
print(financial[(financial.model=='LightGBM')&(financial.design=='Natural contact cap')][['scenario','policy','selected_n','contribution_before_fixed','planned_net_contribution','break_even_s_including_fixed','break_even_production_prior_fixed_roster']].to_string(index=False),flush=True)

