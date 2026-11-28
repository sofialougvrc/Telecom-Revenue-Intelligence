grid=[]
overlay=rosters['LightGBM']['RELAY']
for prior,s,e,g in itertools.product([.01,.03,.05,.1],[.05,.1,.2,.4],[0,.15,.3,.6],[5.,10.,25.,50.]):
    sc={**base,'prior':prior,'effectiveness':s,'escalation_rate':e,'escalation_cost':g}
    row=aggregate(population,'LightGBM',sc,overlay,'RELAY','Fixed overlay sensitivity',len(overlay),np.inf)
    grid.append({**row,'prior':prior,'effectiveness':s,'escalation_rate':e,'escalation_cost':g})
save(grid,'escalation_prevalence_response_sensitivity');sensitivity=pd.DataFrame(grid)
one=[]
for name,values in [('diagnostic_cost',[0.,.5,1.,2.,5.]),('contact_cost',[0.,.25,.5,1.,2.]),
 ('extra_recovery_monthly_cost',[0.,1.,3.,5.]),('persistence',[.25,.5,.75,1.]),('horizon',[3.,6.,12.]),
 ('acceptance',[.2,.4,.6]),('margin',[.4,.6,.8]),('deployment_fixed',[0.,1000.,5000.,15000.]),('departure_month',[1.,1.5,2.])]:
    for val in values:
        sc={**base,name:val};row=aggregate(population,'LightGBM',sc,overlay,'RELAY','One assumption varied',len(overlay),np.inf)
        one.append({**row,'parameter':name,'value':val})
save(one,'other_financial_sensitivity')
# Hold the LightGBM candidate overlay fixed when checking model probability sensitivity.
fixed=[]
for model,sc in itertools.product(['LightGBM','XGBoost'],scenarios):
    fixed.append(aggregate(population,model,sc,overlay,'Fixed LightGBM overlay','Same customers, alternate scores',len(overlay),np.inf))
save(fixed,'fixed_overlay_model_robustness')
premium=[]
for model,sc in itertools.product(rosters,scenarios):
    n=len(rosters[model]['RELAY']);di=rosters[model]['RELAY'];ri=rosters[model]['Revenue'][:n]
    de=customer_finance(population.iloc[di],model,sc);re=customer_finance(population.iloc[ri],model,sc)
    required_s=(re.incremental_contribution_before_fixed.sum()+de.all_in_upfront_cash.sum())/de.contribution_gain_at_s1.sum()
    premium.append({'model':model,'scenario':sc['name'],'equal_contacts':n,'revenue_policy_assumed_s':sc['effectiveness'],
      'overlay_s_required_to_match_revenue_policy':required_s,'required_relative_response_premium':required_s/sc['effectiveness']-1,
      'per_contact_cost_reduction_alternative':(re.incremental_contribution_before_fixed.sum()-de.incremental_contribution_before_fixed.sum())/n,
      'scope':'Conditional requirement, not measured uplift. Same fixed expenses and cost protocol; holding rosters fixed.'})
save(premium,'overlay_response_premium_to_match_revenue')
# Three prespecified primary contrasts: D-A, D-B, D-C. D-C isolates added value beyond revenue weighting.
power=[];alpha=.05/3
for sd,delta,target_power in itertools.product([100.,250.,500.],[1.,3.,5.],[.8,.9]):
    z=norm.ppf(1-alpha/2)+norm.ppf(target_power)
    n=int(np.ceil(2*z*z*sd*sd/(delta*delta)))
    power.append({'profit_SD_assumed':sd,'ITT_effect_assumed':delta,'power':target_power,'alpha_each_two_sided':alpha,
      'n_per_arm_independent':n,'four_arm_total':4*n,'n_per_arm_cluster_1_05_and_5pct_incomplete':int(np.ceil(n*1.05/.95)),
      'scope':'Hypothetical equal-arm normal approximation, Bonferroni three primary contrasts; not an operationally confirmed requirement'})
save(power,'four_arm_power')
mde=[];pilot_budget=[]
overlay_fraction=len(overlay)/len(population)
for n,sd in itertools.product([1000,5000,10000],[100.,250.,500.]):
    mde.append({'n_per_arm':n,'assumed_SD':sd,'MDE_80pct_power_per_eligible':(norm.ppf(1-alpha/2)+norm.ppf(.8))*np.sqrt(2*sd*sd/n),
      'RELAY_contact_fraction_illustrative':overlay_fraction,'note':'Policy effect diluted by contact fraction; outcome/household variance unknown'})
for n,sc in itertools.product([1000,5000,10000],scenarios):
    unit=sc['contact_cost']+sc['acceptance']*(sc['diagnostic_cost']+sc['escalation_rate']*sc['escalation_cost'])
    counts={'A BAU':0,'B Risk':int(n*.1),'C Revenue':int(n*.1),'D RELAY':int(n*overlay_fraction)}
    for arm,count in counts.items():
        pilot_budget.append({'scenario':sc['name'],'n_per_arm_assumed':n,'arm':arm,'incremental_contacts_assumed':count,
          'expected_contact_diagnostic_escalation_cash':count*unit,'same_incremental_cash_authorization_per_treatment_arm':int(n*.1)*unit,
          'unused_treatment_authorization':int(n*.1)*unit-count*unit if arm!='A BAU' else np.nan,
          'shared_research_fixed_cost_total_not_per_arm':sc['pilot_fixed'],
          'scope':'Research instrumentation/setup is separate from deployment fixed cost; no monetary information-value claim. Actual escalation/outcome capture costs must be budgeted.'})
save(mde,'four_arm_MDE');save(pilot_budget,'pilot_research_budget')
pilot_complete=[]
for (scenario,n),g in pd.DataFrame(pilot_budget).groupby(['scenario','n_per_arm_assumed']):
    direct=g.expected_contact_diagnostic_escalation_cash.sum()
    research_setup=float(g.shared_research_fixed_cost_total_not_per_arm.iloc[0])
    for measurement in [0.,.5,2.]:
        pilot_complete.append({'scenario':scenario,'n_per_arm_assumed':n,'total_eligible_four_arms':4*n,
          'expected_direct_intervention_cash':direct,'shared_research_fixed':research_setup,
          'additional_measurement_cost_per_eligible_assumed':measurement,'measurement_cash':measurement*4*n,
          'total_conditional_research_cash':direct+research_setup+measurement*4*n,
          'scope':'Research-cost sensitivity, not a quote or monetary value of information. Avoid counting measurement twice if already covered in setup; no projected intervention revenue offsets this budget.'})
save(pilot_complete,'pilot_budget_completeness')
print('Sensitivity, model robustness, four-arm power and separate research budgets executed.',flush=True)

