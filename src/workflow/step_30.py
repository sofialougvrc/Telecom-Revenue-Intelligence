"""Consolidate row-addressable aggregate evidence; customer records are not asserted as causal claims."""
from pathlib import Path
import json,hashlib,os,pandas as pd
def build_register(destination,source_roots):
    destination=Path(destination);rows=[]
    for label,root,section in source_roots:
        for p in sorted(Path(root).glob('*.csv')):
            if p.name=='figure_register.csv':continue
            try:d=pd.read_csv(p)
            except pd.errors.EmptyDataError:continue
            name=p.stem
            if label=='Diagnostic':
                if name in ['scenario_assumptions']:kind='Unverified business assumption';calc='Explicit scenario inputs; not estimated'
                elif any(x in name for x in ['power','MDE','pilot_research']):kind='Proposed intervention';calc='Normal approximation: 2(z(1-alpha/2)+z(power))^2 SD^2/delta^2; expected policy contacts times assumed costs'
                elif any(x in name for x in ['historical','overlay','ranking_robustness']):kind='Model-derived result; Exploratory association';calc='Frozen risk or prior-adjusted p*revenue ranks; eligible selected outcome/revenue aggregates'
                elif name=='source_files':kind='Directly observed empirical finding';calc='Original ZIP member bytes and SHA256'
                else:kind='Hypothetical financial simulation';calc='customer_finance / aggregate; EV=a*p*s*rho*(H-tau)*(mR-k)-c-a(d+eg), then fixed cost; fixed-roster root finding'
            elif label=='Models':kind='Model-derived result';calc='Original CV, search, training, calibration and evaluation re-executed here with unchanged rules; no saved-model inputs'
            elif label=='Concession':kind='Hypothetical financial simulation' if any(x in name for x in ['financial','frontier','break_even','assumption','algebra','probability_assumption','policy_financial']) else 'Model-derived result; Exploratory association';calc='Original executed commercial phase, preserved; score explanations, fixed rankings or concession economics as named'
            elif any(x in name for x in ['adjusted','interaction','test_','group_','segment','threshold','ablation','missingness_assoc','nonlinearity']):kind='Exploratory association';calc='Original executed EDA/statistical validation; explicit segment eligibility, training cutoffs, adjusted regression or named test'
            else:kind='Directly observed empirical finding';calc='Original executed raw profile, descriptive aggregation or audit as named'
            keys=[c for c in ['model','scenario','policy','design','split','segment','population','metric','term','variable','column','parameter'] if c in d]
            for i,r in d.iterrows():
                identifier='; '.join(f'{k}={r[k]}' for k in keys)
                rel=Path(os.path.relpath(p,destination)).as_posix()
                values=json.dumps({k:(None if pd.isna(v) else v.item() if hasattr(v,'item') else v) for k,v in r.items()},ensure_ascii=False,default=str)
                rows.append({'claim_id':f'{label}:{name}:{i+1}','classification':kind,'source_table':rel,'data_row_1based':i+1,
                  'row_key':identifier,'values_and_numerical_claims_JSON':values,'calculation':calc,'population':str(r.get('eligible_n',r.get('population',r.get('split',r.get('scope','See source-table denominator and recorded scope'))))),
                  'notebook_section':section,'limitation':'Reused sampled evaluation, no causal treatment effect; scenario/power/production priors are unverified when applicable. Never equate historical exposure with benefit.',
                  'source_table_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    qualitative=[
      ('Diagnostic-first pilot','Proposed intervention','Bounded research, not authorized deployment; four-arm D-A/D-B/D-C ITT comparisons','Pilot_design.html; diagnostic_policy_finance.csv'),
      ('Overlay response advantage','Unverified business assumption','No advantage assumed or estimated; all policies use identical hypothetical effectiveness','scenario_assumptions.csv; fixed_policy_rosters.csv'),
      ('Information value','Proposed intervention','Pilot can resolve uncertainty; no invented monetary information valuation','Pilot_design.html; pilot_research_budget.csv'),
      ('Expansion','Proposed intervention','Require actual adjusted profit evidence beyond BAU and revenue weighting, all costs and safeguards','Pilot_design.html'),
      ('Production calibration','Unverified business assumption','Source calibration plus label shift required; neither certified','Original validation_design.json; scenario_assumptions.csv'),
      ('Original evidence preservation','Directly observed empirical finding','Original technical results preserved within checked tolerances; same-method predictive model refitting executed here','independent_validation.json')]
    for title,kind,text,source in qualitative:rows.append({'claim_id':'Interpretation:'+title,'classification':kind,'source_table':source,'row_key':title,'values_and_numerical_claims_JSON':text,'calculation':'Explicit interpretation of executed evidence or proposed design','population':'As scoped in source','notebook_section':'Supplement conclusions / pilot; master sections 8-9','limitation':'Not a causal or production profit claim'})
    result=pd.DataFrame(rows);result.to_csv(destination/'Evidence_register.csv',index=False)
    return result

register_sources=[('Audit',AUDIT/'tables','§2 audit'),('EDA',EDA/'tables','§3–4 EDA/statistics/robustness'),('Models',MODEL/'tables','§5–6 original CV/training/calibration/evaluation'),('Concession',COMMERCIAL/'tables','§7 original concession evidence'),('Diagnostic',DIAGNOSTIC/'tables','§8–9 diagnostic economics/pilot')]
evidence_register=build_register(WORK,register_sources)
show_table(evidence_register.groupby('classification').size().rename('claims').reset_index(),'Evidence classifications',True)
show_table(evidence_register,'Full row-addressable evidence register')

