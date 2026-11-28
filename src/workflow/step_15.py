import joblib
from sklearn.metrics import precision_recall_curve

def metrics(actual,p,threshold=.5):
    predicted=np.asarray(p)>=threshold
    return {'n':len(actual),'churned':int(np.asarray(actual).sum()),'prevalence':float(np.mean(actual)),
      'roc_auc':roc_auc_score(actual,p),'average_precision_AP':average_precision_score(actual,p),
      'precision':precision_score(actual,predicted,zero_division=0),'recall':recall_score(actual,predicted,zero_division=0),
      'f1':f1_score(actual,predicted,zero_division=0),'accuracy':accuracy_score(actual,predicted),
      'brier':brier_score_loss(actual,p),'log_loss':log_loss(actual,p),'threshold':threshold}
def fit_calibrator(method,p,actual):
    if method=='raw':return None
    if method=='sigmoid':
        return LogisticRegression(C=1e6,max_iter=1000,random_state=SEED).fit(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1),actual)
    return IsotonicRegression(out_of_bounds='clip').fit(p,actual)
def apply_calibrator(method,cal,p):
    if method=='raw':return np.asarray(p)
    if method=='sigmoid':return cal.predict_proba(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1))[:,1]
    return cal.predict(p)
def subgroup_masks(ix):
    d=raw.iloc[ix];derived=CommercialFeatures('core').fit_transform(d)
    cutoff=raw.ovrrev_Mean.iloc[train_idx].quantile(.8)
    return {
      'Tenure <=12m':d.months<=12,'Tenure 13–24m':d.months.between(13,24),'Tenure >24m':d.months>24,
      'Equipment <=365d':d.eqpdays.between(0,365),'Equipment 366–730d':d.eqpdays.between(366,730),'Equipment >730d':d.eqpdays>730,
      'No household gap':derived.household_gap==0,'Household gap':derived.household_gap>0,
      'Zero overage':d.ovrrev_Mean==0,'High overage':d.ovrrev_Mean>=cutoff,
      'Usage ratio <0.8':derived.usage_3_to_6<.8,'Usage ratio >=0.8':derived.usage_3_to_6>=.8,
      'Any core numeric missing':derived[numeric_columns('core')].isna().any(axis=1)}
def subgroup_metrics(family,ix,p,scope):
    actual=y.iloc[ix].to_numpy();rows=[]
    for name,mask in subgroup_masks(ix).items():
        m=np.asarray(mask);a=actual[m];pp=np.asarray(p)[m]
        enough=len(a)>=300 and min(a.sum(),len(a)-a.sum())>=50
        rows.append({'model':family,'scope':scope,'segment':name,'n':len(a),'churned':int(a.sum()),'observed_rate':float(a.mean()) if len(a) else np.nan,
           'mean_predicted':float(pp.mean()) if len(a) else np.nan,'calibration_gap':float(pp.mean()-a.mean()) if len(a) else np.nan,
           'roc_auc':roc_auc_score(a,pp) if enough else np.nan,'brier':brier_score_loss(a,pp) if len(a) else np.nan,
           'eligible_for_stability_comparison':bool(enough),'note':'Overlapping operational groups; min n=300 and each class >=50 for AUC; observational sample only'})
    return rows
models={};calibrators={};chosen_method={};check_predictions={};cal_rows=[];subgroup_check=[];thresholds={};cal_deltas=[]
for family in grids:
    model=make_pipeline(family,best_params[family],representation)
    model.fit(raw.iloc[train_idx],y.iloc[train_idx]);models[family]=model
    pfit=model.predict_proba(raw.iloc[calfit_idx])[:,1]
    pcheck=model.predict_proba(raw.iloc[calcheck_idx])[:,1]
    methods=['raw'] if family=='Dummy' else ['raw','sigmoid','isotonic']
    options=[]
    for method in methods:
        cal=fit_calibrator(method,pfit,y.iloc[calfit_idx]);calibrators[(family,method)]=cal
        p=apply_calibrator(method,cal,pcheck)
        row={'model':family,'calibration':method,'scope':'calibration_check',**metrics(y.iloc[calcheck_idx],p)}
        cal_rows.append(row);options.append(row)
        if method!='raw':
            differences=(p-y.iloc[calcheck_idx].to_numpy())**2-(pcheck-y.iloc[calcheck_idx].to_numpy())**2
            rng=np.random.default_rng(SEED);bs=[differences[rng.integers(0,len(differences),len(differences))].mean() for _ in range(300)]
            cal_deltas.append({'model':family,'calibration':method,'brier_difference_vs_raw':differences.mean(),
              'paired_bootstrap_ci_low':np.quantile(bs,.025),'paired_bootstrap_ci_high':np.quantile(bs,.975),
              'scope':'Calibration-check only; negative favors calibration; sampling uncertainty, not production transport'})
    best=min(o['brier'] for o in options)
    method=next(m for m in ['raw','sigmoid','isotonic'] if any(o['calibration']==m and o['brier']<=best+.0005 for o in options))
    chosen_method[family]=method
    pp=apply_calibrator(method,calibrators[(family,method)],pcheck)
    check_predictions[family]=pp
    subgroup_check.extend(subgroup_metrics(family,calcheck_idx,pp,'calibration_check'))
    # A descriptive F1 optimum, selected only on development calibration-check data.
    precision,recall,th=precision_recall_curve(y.iloc[calcheck_idx],pp)
    f1=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros_like(th),where=(precision[:-1]+recall[:-1])>0)
    thresholds[family]=float(th[np.argmax(f1)])
    print('Calibration',family,method,'check Brier',round(brier_score_loss(y.iloc[calcheck_idx],pp),6),flush=True)
calibration_comparison=pd.DataFrame(cal_rows)
calibration_comparison['selected_for_family']=[chosen_method[m]==c for m,c in zip(calibration_comparison.model,calibration_comparison.calibration)]
calibration_comparison.to_csv(BASE/'tables/calibration_comparison.csv',index=False)
pd.DataFrame(cal_deltas).to_csv(BASE/'tables/calibration_paired_differences.csv',index=False)
subgroup_check=pd.DataFrame(subgroup_check);subgroup_check.to_csv(BASE/'tables/calibration_check_subgroups.csv',index=False)
selection=final_cv[['model','cv_mean_roc_auc']].copy()
selection=selection.merge(calibration_comparison[calibration_comparison.selected_for_family][['model','calibration','brier','roc_auc']],on='model')
worst=subgroup_check.groupby('model').roc_auc.min();selection['worst_eligible_subgroup_auc']=selection.model.map(worst)
selection['candidate']= (selection.model!='Dummy')&(selection.cv_mean_roc_auc>=selection.loc[selection.model!='Dummy','cv_mean_roc_auc'].max()-.005)
minimum=selection.loc[selection.candidate,'brier'].min()
selection['brier_tie_band']=selection.candidate&(selection.brier<=minimum+.0005)
eligible=selection[selection.brier_tie_band].copy()
# Fixed tie rules make selection reviewable; test outcomes have not been read by this stage.
eligible['simplicity']=eligible.model.map({'Logistic regression':0,'LightGBM':1,'XGBoost':2})
eligible=eligible.sort_values(['worst_eligible_subgroup_auc','simplicity'],ascending=[False,True])
preferred=eligible.iloc[0].model
selection['preferred']=selection.model==preferred
selection.to_csv(BASE/'tables/model_selection_before_holdout.csv',index=False)
frozen={'preferred_model':preferred,'representation':representation,'parameters':best_params,'family_calibration':chosen_method,
 'F1_thresholds_from_calibration_check':thresholds,'fixed_metric_threshold':.5,'top_contact_fractions':[.1,.2,.3],
 'test_used_for_selection':False,'test_status':'Reused holdout, previously inspected in earlier phases; no untouched-test claim',
 'raw_source_sha256':manifest['archive_sha256'],'selection_rule':design['model_choice']}
(BASE/'frozen_decisions_before_holdout.json').write_text(json.dumps(frozen,indent=2))
print('Frozen preferred model BEFORE holdout scoring:',preferred,flush=True)

