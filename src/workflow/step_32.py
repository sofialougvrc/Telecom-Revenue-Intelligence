from scipy.special import expit,logit
from scipy.stats import norm
discrepancies=[];checked=[]
def compare(label,actual,expected,atol=1e-9):
    ok=bool(np.isclose(actual,expected,atol=atol,rtol=1e-10,equal_nan=True))
    checked.append({'check':label,'actual':actual,'verified_reference':expected,'passed':ok})
    if not ok:discrepancies.append(checked[-1])
for ref in VERIFIED_REFERENCE_ANCHORS['metrics']:
    row=FRESH_METRICS[(FRESH_METRICS.model==ref['model'])&(FRESH_METRICS.probability_variant=='selected:raw')].iloc[0]
    for key in ref:
        if key!='model':compare(ref['model']+' '+key,row[key],ref[key],1e-12)
for ref in VERIFIED_REFERENCE_ANCHORS['diagnostic_finance']:
    row=financial[(financial.model==ref['model'])&(financial.scenario==ref['scenario'])&(financial.policy==ref['policy'])&(financial.design==ref['design'])].iloc[0]
    for key in ['selected_n','contribution_before_fixed','planned_net_contribution']:compare(str({k:ref[k] for k in ['model','scenario','policy','design']})+' '+key,row[key],ref[key],1e-7)
for ref in VERIFIED_REFERENCE_ANCHORS['historical']:
    row=historical[(historical.model==ref['model'])&(historical.design==ref['design'])&(historical.policy==ref['policy'])].iloc[0]
    for key in ['selected_n','observed_precision','historical_churner_revenue_capture']:compare(str({k:ref[k] for k in ['model','design','policy']})+' '+key,row[key],ref[key],1e-10)
expected=VERIFIED_REFERENCE_ANCHORS['model_selection']
assert FRESH_SELECTION['parameters']==expected['parameters']
assert FRESH_SELECTION['representation']==expected['representation']
assert FRESH_SELECTION['preferred_model']==expected['preferred_model']
assert FRESH_SELECTION['family_calibration']==expected['family_calibration']
for key,v in expected['F1_thresholds_from_calibration_check'].items():compare(key+' development F1 threshold',FRESH_SELECTION['F1_thresholds_from_calibration_check'][key],v,1e-10)
sc_map={s['name']:s for s in scenarios}
def independent_state_values(df,model,sc):
    pp=expit(logit(np.clip(df[model+'_selected_probability'].to_numpy(),1e-9,1-1e-9))+logit(sc['prior'])-logit(TRAIN_PRIOR))
    a=sc['acceptance'];s=sc['effectiveness'];T=sc['persistence']*max(0,sc['horizon']-sc['departure_month'])
    c=sc['contact_cost'];cost=sc['diagnostic_cost']+sc['escalation_rate']*sc['escalation_cost']
    return ((1-a)*(-c)+a*(1-pp)*(-c-cost)+a*pp*(1-s)*(-c-cost)+a*pp*s*(T*(sc['margin']*df.rev_Mean.to_numpy()-sc['extra_recovery_monthly_cost'])-c-cost))
independent_financial_checks=0
for _,row in financial.iterrows():
    sc=sc_map[row.scenario];ii=rosters[row.model][row.policy][:int(row.contact_cap)]
    if 'authorization' in row.design:
        ii=ii[independent_state_values(population.iloc[ii],row.model,sc)>0]
    vv=independent_state_values(population.iloc[ii],row.model,sc)
    assert len(ii)==row.selected_n
    assert np.isclose(vv.sum(),row.contribution_before_fixed,atol=1e-8)
    assert np.isclose(vv.sum()-sc['deployment_fixed'],row.planned_net_contribution,atol=1e-8)
    if len(ii):
        d=population.iloc[ii]
        for field,param in [('break_even_s_including_fixed','effectiveness'),('break_even_uniform_diagnostic_cost_per_acceptor_including_fixed','diagnostic_cost'),('break_even_production_prior_fixed_roster','prior')]:
            value=row[field]
            if np.isfinite(value) and (param!='prior' or value>0):
                assert abs(independent_state_values(d,row.model,{**sc,param:value}).sum()-sc['deployment_fixed'])<1e-5
        no_effect=independent_state_values(d,row.model,{**sc,'effectiveness':0.})
        assert np.allclose(no_effect,-sc['contact_cost']-sc['acceptance']*(sc['diagnostic_cost']+sc['escalation_rate']*sc['escalation_cost']))
    independent_financial_checks+=1
for row in power:
    n=int(np.ceil(2*(norm.isf(.05/3/2)+norm.ppf(row['power']))**2*row['profit_SD_assumed']**2/row['ITT_effect_assumed']**2))
    assert n==row['n_per_arm_independent']
assert all(np.isclose(r['total_conditional_research_cash'],r['expected_direct_intervention_cash']+r['shared_research_fixed']+r['measurement_cash']) for r in pilot_complete)
assert hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest()==ORIGINAL_ARCHIVE_HASH
assert not list(WORK.rglob('*.joblib')), 'No model serialization should be needed'
show_table(pd.DataFrame(checked),'Numerical consistency against verified technical results',True)
show_table(pd.DataFrame(discrepancies),'Discrepancies (empty means none)')
FINAL_VERIFICATION={'status':'passed' if not discrepancies else 'numerical discrepancies reported',
 'original_archive_unchanged':True,'source_customers':len(raw),'reused_holdout':len(test),
 'trained_models':list(FRESH_MODELS),'training_and_CV_executed':True,'prior_saved_models_loaded':False,
 'external_analytical_assets_required':False,'diagnostic_overlay_n':len(rosters['LightGBM']['RELAY']),
 'independent_financial_policy_checks':independent_financial_checks,'power_checks':len(power),
 'research_budget_checks':len(pilot_complete),'numerical_reference_checks':len(checked),'numerical_discrepancies':len(discrepancies),
 'evidence_register_rows':len(evidence_register),'presentation_comparison':'Not verified: final presentation not supplied',
 'remaining_dependencies':'Original course ZIP; Python/Jupyter and documented numerical libraries/OpenMP',
 'validation_limits':'Previously inspected reused holdout, missing timestamps/household IDs, unknown production prevalence and causal response'}
display(FINAL_VERIFICATION)
assert not discrepancies, 'Numerical discrepancies are listed above; do not claim exact consistency.'

