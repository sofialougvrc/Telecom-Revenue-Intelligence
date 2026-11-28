# Model/calibration/threshold choices are already frozen above. No choices below feed them back.
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
frozen_sha=hashlib.sha256((BASE/'frozen_decisions_before_holdout.json').read_bytes()).hexdigest()
eval_rows=[];cm_rows=[];calibration_bins=[];deciles=[];subgroup_test=[];bootstrap_rows=[]
test_raw={};test_cal={};test_actual=y.iloc[test_idx].to_numpy()
tiekey=np.random.default_rng(SEED).random(len(test_idx))
def ranking_order(scores,tie=tiekey):return np.lexsort((tie,-np.asarray(scores)))
def ranking_table(family,scores,actual):
    order=ranking_order(scores);rows=[];n=len(actual);total=np.sum(actual)
    for j in range(10):
        block=order[int(j*n/10):int((j+1)*n/10)];prefix=order[:int((j+1)*n/10)]
        rows.append({'model':family,'rank_decile':j+1,'decile_n':len(block),'decile_churners':int(actual[block].sum()),
           'precision_in_decile':actual[block].mean(),'fraction_of_all_churners_in_decile':actual[block].sum()/total,
           'cumulative_n':len(prefix),'cumulative_precision':actual[prefix].mean(),'cumulative_recall_gains':actual[prefix].sum()/total,
           'cumulative_lift':actual[prefix].mean()/actual.mean(),'fraction_contacted':len(prefix)/n,
           'ranking':'Raw model risk; deterministic random tie-break independent of outcome; dummy ties random'})
    return rows
def reliability_rows(family,method,p,actual):
    # Fixed-width bins permit exact comparison and make empty bins explicit.
    bins=np.minimum((np.asarray(p)*10).astype(int),9)
    rows=[]
    for j in range(10):
        m=bins==j;a=actual[m];pp=np.asarray(p)[m];n=len(a)
        if n:
            z=1.96;rate=a.mean();den=1+z*z/n;mid=(rate+z*z/(2*n))/den;half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
        rows.append({'model':family,'calibration':method,'bin_low':j/10,'bin_high':(j+1)/10,'n':n,
          'mean_prediction':pp.mean() if n else np.nan,'observed_rate':a.mean() if n else np.nan,
          'observed_rate_ci_low':mid-half if n else np.nan,'observed_rate_ci_high':mid+half if n else np.nan})
    return rows
for family,model in models.items():
    p=model.predict_proba(raw.iloc[test_idx])[:,1];test_raw[family]=p
    cp=apply_calibrator(chosen_method[family],calibrators[(family,chosen_method[family])],p);test_cal[family]=cp
    options=[('raw',p,.5),('selected:'+chosen_method[family],cp,.5),('development_F1_threshold',cp,thresholds[family])]
    for label,pp,threshold in options:
        eval_rows.append({'model':family,'probability_variant':label,'scope':'reused_holdout',**metrics(test_actual,pp,threshold)})
        tn,fp,fn,tp=confusion_matrix(test_actual,pp>=threshold,labels=[0,1]).ravel()
        cm_rows.append({'model':family,'variant':label,'threshold':threshold,'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'n':len(pp)})
    calibration_bins.extend(reliability_rows(family,'raw',p,test_actual))
    if chosen_method[family]!='raw':calibration_bins.extend(reliability_rows(family,chosen_method[family],cp,test_actual))
    deciles.extend(ranking_table(family,p,test_actual))
    subgroup_test.extend(subgroup_metrics(family,test_idx,cp,'reused_holdout'))
    rng=np.random.default_rng(SEED);boot=[]
    for _ in range(300):
        ix=rng.integers(0,len(test_actual),len(test_actual));a=test_actual[ix];pp=cp[ix];rp=p[ix]
        top=ranking_order(rp,tiekey[ix])[:len(ix)//10]
        boot.append([roc_auc_score(a,pp),average_precision_score(a,pp),brier_score_loss(a,pp),a[top].mean()])
    bs=np.array(boot)
    for j,name in enumerate(['roc_auc','average_precision_AP','brier','precision_top10_raw_ranking']):
        point=[roc_auc_score(test_actual,cp),average_precision_score(test_actual,cp),brier_score_loss(test_actual,cp),test_actual[ranking_order(p)[:len(p)//10]].mean()][j]
        bootstrap_rows.append({'model':family,'metric':name,'point':point,'ci_low':np.quantile(bs[:,j],.025),'ci_high':np.quantile(bs[:,j],.975),
          'bootstrap_replicates':300,'note':'Customer bootstrap; sampling variability only, not household/time/sampling/selection uncertainty'})
    print('Holdout',family,'AUC',round(roc_auc_score(test_actual,cp),5),'Brier',round(brier_score_loss(test_actual,cp),6),flush=True)
evaluation=pd.DataFrame(eval_rows);evaluation.to_csv(BASE/'tables/holdout_metrics.csv',index=False)
pd.DataFrame(cm_rows).to_csv(BASE/'tables/confusion_matrices.csv',index=False)
calibration_bins=pd.DataFrame(calibration_bins);calibration_bins.to_csv(BASE/'tables/holdout_calibration_bins.csv',index=False)
deciles=pd.DataFrame(deciles);deciles.to_csv(BASE/'tables/ranking_deciles_and_gains.csv',index=False)
subgroup_test=pd.DataFrame(subgroup_test);subgroup_test.to_csv(BASE/'tables/holdout_subgroup_stability.csv',index=False)
pd.DataFrame(bootstrap_rows).to_csv(BASE/'tables/holdout_bootstrap_intervals.csv',index=False)
# ECE is descriptive and depends on chosen bins; Brier is the proper-score comparison.
ece=[]
for (family,method),g in calibration_bins.groupby(['model','calibration']):
    ece.append({'model':family,'calibration':method,'ten_bin_ECE':float((g.n*(g.mean_prediction-g.observed_rate).abs()).sum()/g.n.sum()),'note':'Descriptive fixed-bin ECE; not a proper scoring rule'})
pd.DataFrame(ece).to_csv(BASE/'tables/calibration_ECE.csv',index=False)
predout=pd.DataFrame({'Customer_ID':raw.Customer_ID.iloc[test_idx].to_numpy(),'actual_churn':test_actual})
for family in models:
    # Promote float32 library scores to float64 before CSV formatting, preserving exact binary values.
    predout[family+'_raw']=np.asarray(test_raw[family],dtype=np.float64)
    predout[family+'_selected_probability']=np.asarray(test_cal[family],dtype=np.float64)
predout.to_csv(BASE/'evidence/holdout_predictions.csv',index=False)
paired=[]
for other in [m for m in models if m!=preferred]:
    rng=np.random.default_rng(SEED);rows=[]
    for _ in range(300):
        ix=rng.integers(0,len(test_actual),len(test_actual));a=test_actual[ix]
        rows.append([roc_auc_score(a,test_cal[preferred][ix])-roc_auc_score(a,test_cal[other][ix]),
          np.mean((test_cal[preferred][ix]-a)**2-(test_cal[other][ix]-a)**2)])
    values=np.array(rows)
    for j,metric in enumerate(['ROC_AUC_difference','Brier_difference']):
        paired.append({'preferred':preferred,'comparator':other,'metric':metric,
          'difference':roc_auc_score(test_actual,test_cal[preferred])-roc_auc_score(test_actual,test_cal[other]) if j==0 else brier_score_loss(test_actual,test_cal[preferred])-brier_score_loss(test_actual,test_cal[other]),
          'ci_low':np.quantile(values[:,j],.025),'ci_high':np.quantile(values[:,j],.975),
          'note':'Paired customer bootstrap, descriptive reused-holdout comparison. Model choice remains frozen.'})
pd.DataFrame(paired).to_csv(BASE/'tables/paired_model_comparisons.csv',index=False)

# Probability transport: only a label-prior sensitivity, not demonstrated production calibration.
sample_prior=float(y.iloc[train_idx].mean())
def prior_correct(p,prior):
    return expit(logit(np.clip(p,1e-6,1-1e-6))+logit(prior)-logit(sample_prior))
prior_rows=[];prior_calibration=[]
for hypothetical in [.01,.03,.05,.1]:
    p=prior_correct(test_cal[preferred],hypothetical)
    # Weight the case-control sample under the *same unverified label-shift assumption*.
    weights=np.where(test_actual==1,hypothetical/test_actual.mean(),(1-hypothetical)/(1-test_actual.mean()))
    bins=np.minimum((p*10).astype(int),9)
    for j in range(10):
        m=bins==j
        prior_calibration.append({'hypothetical_prior':hypothetical,'bin':j+1,'sample_n':int(m.sum()),
          'weighted_mean_prediction':np.average(p[m],weights=weights[m]) if m.any() else np.nan,
          'weighted_outcome_fraction':np.average(test_actual[m],weights=weights[m]) if m.any() else np.nan,
          'scope':'Mathematical reweighting of reused sample; not an empirical production check'})
    for fraction in [.1,.2,1.]:
        ix=ranking_order(test_raw[preferred])[:int(len(p)*fraction)]
        weighted_event=np.average(test_actual[ix],weights=weights[ix])
        prior_rows.append({'hypothetical_prior':hypothetical,'top_fraction_of_fixed_sample_cohort':fraction,'sample_n':len(ix),
          'mean_adjusted_probability_in_fixed_cohort':p[ix].mean(),'median_adjusted_probability':np.median(p[ix]),
          'min_adjusted_probability':p[ix].min(),'max_adjusted_probability':p[ix].max(),
          'label_shift_reweighted_precision_for_fixed_score_cutoff':weighted_event,
          'label_shift_reweighted_population_share_above_fixed_cutoff':weights[ix].sum()/weights.sum(),
          'whole_reweighted_population_brier':np.average((p-test_actual)**2,weights=weights),
          'note':'All production prevalence inputs hypothetical. Fixed sample top10% is NOT necessarily production top10%.'})
prior_rows=pd.DataFrame(prior_rows);prior_rows.to_csv(BASE/'tables/hypothetical_prior_sensitivity.csv',index=False)
pd.DataFrame(prior_calibration).to_csv(BASE/'tables/hypothetical_weighted_reliability.csv',index=False)
for prior in [.01,.03,.05,.1]:
    p=prior_correct(test_cal[preferred],prior)
    assert np.all(np.diff(p[np.argsort(test_cal[preferred])])>=-1e-12)

# Interpretation uses development calibration-check rows only, never test importance selection.
sample=raw.iloc[calcheck_idx].sample(n=4000,random_state=SEED)
model=models[preferred]
# Operate after stateless feature engineering to permute meaningful numeric/categorical columns.
engineered=model.named_steps['features'].transform(sample)
downstream=Pipeline(model.steps[1:])
importance=permutation_importance(downstream,engineered,y.loc[sample.index],n_repeats=3,random_state=SEED,scoring='roc_auc',n_jobs=1)
pd.DataFrame({'feature':engineered.columns,'mean_auc_decrease':importance.importances_mean,'sd_across_repetitions':importance.importances_std,
 'scope':'Development calibration-check; correlated/derived features can dilute or distort importance; not causal'}).sort_values('mean_auc_decrease',ascending=False).to_csv(BASE/'tables/development_permutation_importance.csv',index=False)
assert hashlib.sha256((BASE/'frozen_decisions_before_holdout.json').read_bytes()).hexdigest()==frozen_sha
print('Frozen decisions unchanged after holdout reporting.',flush=True)

