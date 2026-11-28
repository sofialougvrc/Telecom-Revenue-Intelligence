from scipy.stats import mannwhitneyu, ks_2samp, fisher_exact

tables={};threshold_log=[]
def store(name,frame):
    tables[name]=frame.copy();frame.to_csv(BASE/'tables'/f'{name}.csv',index=False)
def wilson(k,n):
    if n==0:return np.nan,np.nan
    p=k/n;z=norm.ppf(.975);den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return mid-half,mid+half
def bh(values):
    p=np.array(values,float);out=np.full(len(p),np.nan);valid=np.isfinite(p);v=p[valid]
    if len(v):
        order=np.argsort(v);qs=np.minimum.accumulate((v[order]*len(v)/np.arange(1,len(v)+1))[::-1])[::-1]
        tmp=np.empty(len(v));tmp[order]=np.minimum(qs,1);out[valid]=tmp
    return out
def summarize(mask,frame=data):
    mask=pd.Series(mask,index=frame.index).fillna(False);g=frame.loc[mask];ch=g.churn==1
    n=len(g);k=int(ch.sum());lo,hi=wilson(k,n)
    d={'n':n,'portfolio_pct':100*n/len(data),'churners':k,'churn_rate':g.churn.mean(),
       'churn_lift_vs_portfolio':g.churn.mean()/data.churn.mean(),'rate_ci_low':lo,'rate_ci_high':hi}
    for c,prefix in [('rev_Mean','monthly_revenue'),('totmrc_Mean','monthly_recurring'),('ovrrev_Mean','monthly_overage')]:
        d.update({prefix+'_observed_n':int(g[c].notna().sum()),prefix+'_mean':g[c].mean(),prefix+'_median':g[c].median(),
          prefix+'_sum':g[c].sum(min_count=1),prefix+'_churner_observed_n':int(g.loc[ch,c].notna().sum()),
          prefix+'_churner_sum':g.loc[ch,c].sum(min_count=1)})
    for c in ['totrev','adjrev']:
        d[c+'_churner_observed_n']=int(g.loc[ch,c].notna().sum());d[c+'_churner_sum']=g.loc[ch,c].sum(min_count=1)
    d['mean_tenure_months']=g.months.mean();d['median_equipment_age']=g.eqpdays.median();d['mean_usage_minutes']=g.mou_Mean.mean()
    d['any_raw_missing_n']=int(raw.loc[g.index].isna().any(axis=1).sum())
    d['negative_billing_n']=int(neg_bill.loc[g.index].sum())
    d['invalid_equipment_age_n']=int((raw.loc[g.index,'eqpdays']<0).sum())
    return d
def group_summary(group,name,frame=data):
    rows=[]
    group=pd.Series(group,index=frame.index).astype(object).fillna('Missing/ineligible')
    for label in group.unique():rows.append({'group':str(label),**summarize(group==label,frame)})
    out=pd.DataFrame(rows);store(name,out);return out
def cuts(col,qs=(.2,.4,.6,.8),zero_separate=False,name=None):
    s=data[col];train=s.iloc[train_idx].dropna()
    if zero_separate:train=train[train>0]
    internal=np.unique(train.quantile(list(qs)).to_numpy())
    if zero_separate:internal=internal[internal>0]
    bins=np.r_[-np.inf,internal,np.inf];labels=[f'Q{i+1}' for i in range(len(bins)-1)]
    group=pd.cut(s,bins=bins,labels=labels,right=True).astype(object)
    if zero_separate:group.loc[s==0]='Zero';group.loc[s<0]='Negative/adjustment'
    threshold_log.append({'variable':col,'name':name or col,'basis':'positive training observations only' if zero_separate else 'training observations',
      'quantiles':list(qs),'internal_boundaries':internal.tolist(),'zero_separate':zero_separate})
    return group

# Portfolio ledger remains signed. Sums of monthly means are a cross-sectional exposure proxy.
profile_cols=['rev_Mean','totmrc_Mean','ovrrev_Mean','vceovr_Mean','datovr_Mean','ovrmou_Mean','totrev','adjrev','eqpdays','phones','models']
profile=raw[profile_cols].describe(percentiles=[.01,.05,.1,.25,.5,.75,.9,.95,.99,.999]).T.reset_index(names='column')
profile['missing_n']=[raw[c].isna().sum() for c in profile.column]
profile['negative_n']=[(raw[c]<0).sum() for c in profile.column]
profile['sum_observed']=[raw[c].sum(min_count=1) for c in profile.column]
store('portfolio_distributions',profile)
group_summary(data.churn.map({0:'Stayed',1:'Churned'}),'revenue_by_churn')
group_summary(pd.Series('All customers',index=data.index),'portfolio_baseline')

decile=data.rev_Mean.rank(method='first',na_option='keep',ascending=True)
decile=pd.qcut(decile,10,labels=[f'D{i:02d}' for i in range(1,11)]).astype(object)
revdec=group_summary(decile,'revenue_deciles')
for denom,col in [('monthly_revenue_sum','monthly_revenue_share'),('monthly_revenue_churner_sum','share_of_churner_monthly_billing'),
 ('totrev_churner_sum','share_of_churner_reported_total_revenue')]:
    revdec[col]=revdec[denom]/data.loc[data.rev_Mean.notna()&(data.churn.eq(1) if 'churner' in denom else True),
       'totrev' if denom=='totrev_churner_sum' else 'rev_Mean'].sum()
store('revenue_deciles',revdec)
conc=[]
for rankcol in ['rev_Mean','totrev','adjrev']:
    eligible=data[rankcol].notna();ordered=data.loc[eligible].sort_values([rankcol,'Customer_ID'],ascending=[False,True])
    for frac in [.01,.05,.1,.2]:
        g=ordered.head(int(np.ceil(len(ordered)*frac)))
        row={'rank_by':rankcol,'top_fraction':frac,'eligible_n':len(ordered),**summarize(data.index.isin(g.index))}
        row['share_of_ranked_measure']=g[rankcol].sum()/ordered[rankcol].sum()
        row['share_of_churner_ranked_measure']=g.loc[g.churn==1,rankcol].sum()/ordered.loc[ordered.churn==1,rankcol].sum()
        conc.append(row)
store('revenue_concentration',pd.DataFrame(conc))
churn_conc=[]
for rankcol in ['rev_Mean','totrev','adjrev']:
    g=data.loc[(data.churn==1)&data[rankcol].notna()].sort_values(rankcol,ascending=False)
    for frac in [.1,.2]:
        h=g.head(int(np.ceil(frac*len(g))))
        churn_conc.append({'rank_by':rankcol,'top_fraction_among_observed_churners':frac,'n':len(h),
          'eligible_churners':len(g),'measure_sum':h[rankcol].sum(),'share_of_churner_measure':h[rankcol].sum()/g[rankcol].sum(),
          'note':'Outcome-conditioned historical concentration, not a prospective targeting rule'})
store('concentration_within_observed_churners',pd.DataFrame(churn_conc))

composition=pd.DataFrame([{'measure':col,'observed_n':data[col].notna().sum(),'mean':data[col].mean(),'median':data[col].median(),
 'sum_signed':data[col].sum(min_count=1),'negative_n':(data[col]<0).sum()} for col in ['rev_Mean','totmrc_Mean','ovrrev_Mean','monthly_revenue_less_recurring','unreconciled_billing_residual']])
store('billing_composition',composition)
components=(data.ovrrev_Mean-data.vceovr_Mean-data.datovr_Mean)
store('billing_reconciliation',pd.DataFrame([
 {'check':'overage minus voice and data overage','eligible_n':int(components.notna().sum()),'nonzero_at_tolerance_1e_5':int((components.abs()>1e-5).sum()),'mean_residual':components.mean(),'min_residual':components.min(),'max_residual':components.max()},
 {'check':'monthly revenue minus recurring and overage','eligible_n':int(data.unreconciled_billing_residual.notna().sum()),'nonzero_at_tolerance_1e_5':int((data.unreconciled_billing_residual.abs()>1e-5).sum()),'mean_residual':data.unreconciled_billing_residual.mean(),'min_residual':data.unreconciled_billing_residual.min(),'max_residual':data.unreconciled_billing_residual.max()}]))

# All operational groups use training cutoffs, except clearly identified observed portfolio rank deciles.
groups={}
groups['overage_amount']=cuts('ovrrev_Mean',(.25,.5,.75),True)
groups['overage_share']=cuts('overage_share',(.25,.5,.75),True)
groups['equipment_quantiles']=cuts('eqpdays',(.2,.4,.6,.8))
groups['usage_quantiles']=cuts('mou_Mean',(.2,.4,.6,.8))
groups['tenure']=pd.cut(data.months,[-np.inf,6,12,24,36,np.inf],labels=['<=6','7-12','13-24','25-36','>36']).astype(object)
groups['equipment_intervals']=pd.cut(data.eqpdays,[0,180,365,730,np.inf],labels=['0-180 days','181-365 days','366-730 days','>730 days'],include_lowest=True).astype(object)
groups['household_structure']=pd.Series(np.select([data.actvsubs==0,(data.uniqsubs==1)&(data.actvsubs==1),
   (data.uniqsubs>1)&(data.household_gap==0),(data.uniqsubs>1)&(data.household_gap>0)],
 ['Zero active','Single active/unique','Multi; no gap','Multi; count gap'],default='Other/ineligible'),index=data.index)
groups['household_gap']=pd.cut(data.household_gap,[-np.inf,0,1,2,np.inf],labels=['No gap','Gap=1','Gap=2','Gap>=3']).astype(object)
groups['handsets']=pd.cut(data.phones,[-np.inf,1,2,3,5,np.inf],labels=['<=1','2','3','4-5','>=6']).astype(object)
groups['models']=pd.cut(data.models,[-np.inf,1,2,3,5,np.inf],labels=['<=1','2','3','4-5','>=6']).astype(object)
for col in ['usage_3_to_6','calls_3_to_6','revenue_3_to_6','usage_3_to_lifetime','revenue_3_to_lifetime']:
    groups[col]=pd.cut(data[col],[-np.inf,.5,.8,1,1.2,np.inf],labels=['<0.5','0.5-<0.8','0.8-<1','1-<1.2','>=1.2'],right=False).astype(object)
for col in ['change_mou','change_rev']:
    groups[col+'_sign']=data[col].map(lambda x:'Missing' if pd.isna(x) else 'Negative' if x<0 else 'Zero' if x==0 else 'Positive')
groups['care_calls']=cuts('custcare_Mean',(.5,.75,.9),True)
groups['care_minutes']=cuts('cc_mou_Mean',(.5,.75,.9),True)
groups['care_minutes_per_call']=cuts('care_minutes_per_call',(.25,.5,.75))
groups['voice_failure_rate']=cuts('voice_failure_rate',(.25,.5,.75))
groups['data_failure_rate']=cuts('data_failure_rate',(.25,.5,.75),True)
groups['voice_completion_rate']=cuts('voice_completion_rate',(.25,.5,.75))
for col in ['drop_vce_Mean','blck_vce_Mean','plcd_vce_Mean','comp_vce_Mean','ccrndmou_Mean']:
    groups[col]=cuts(col,(.25,.5,.75),True)
for name,g in groups.items():
    group_summary(g,'group_'+name)
    subset=data.iloc[test_idx]
    group_summary(g.loc[subset.index],'test_group_'+name,subset)
group_summary(data.area,'geographic_portfolio')
geo=[]
for area,g in data.groupby('area',dropna=False):
    valid=g.voice_failure_rate.notna()
    geo.append({'area':str(area),'n':len(g),'eligible_voice_n':int(valid.sum()),'churn_rate':g.churn.mean(),
      'mean_voice_failure_rate':g.voice_failure_rate.mean(),'median_voice_failure_rate':g.voice_failure_rate.median(),
      'pooled_voice_failure_proxy':(g.loc[valid,'drop_vce_Mean']+g.loc[valid,'blck_vce_Mean']).sum()/g.loc[valid,'plcd_vce_Mean'].sum() if valid.any() else np.nan,
      'mean_attempted_voice_calls':g.plcd_vce_Mean.mean(),'mean_care_calls':g.custcare_Mean.mean(),
      'note':'Geographic category, not identified network equipment; no geographic targeting'})
store('geographic_reliability',pd.DataFrame(geo))
geo_frame=tables['geographic_reliability'].copy()
geo_frame['share_of_eligible_voice_customers']=geo_frame.eligible_voice_n/geo_frame.eligible_voice_n.sum()
events=[]
for area,g in data.groupby('area',dropna=False):
    v=g.voice_failure_rate.notna()
    events.append({'area':str(area),'failed_voice_mean_events_sum':(g.loc[v,'drop_vce_Mean']+g.loc[v,'blck_vce_Mean']).sum(),
       'attempted_voice_mean_events_sum':g.loc[v,'plcd_vce_Mean'].sum()})
geo_frame=geo_frame.merge(pd.DataFrame(events),on='area',validate='one_to_one')
geo_frame['share_of_failed_voice_mean_events']=geo_frame.failed_voice_mean_events_sum/geo_frame.failed_voice_mean_events_sum.sum()
geo_frame['share_of_attempted_voice_mean_events']=geo_frame.attempted_voice_mean_events_sum/geo_frame.attempted_voice_mean_events_sum.sum()
store('geographic_reliability',geo_frame)
service_checks=[]
for kind,attempt,failed,completed in [('voice',data.plcd_vce_Mean,data.drop_vce_Mean+data.blck_vce_Mean,data.comp_vce_Mean),
 ('data',data.plcd_dat_Mean,data.drop_dat_Mean+data.blck_dat_Mean,data.comp_dat_Mean)]:
    service_checks.append({'kind':kind,'zero_attempt_n':int(attempt.eq(0).sum()),'positive_failures_zero_attempt_n':int((attempt.eq(0)&failed.gt(0)).sum()),
      'failed_above_attempts_n':int((failed>attempt+1e-6).sum()),'completed_above_attempts_n':int((completed>attempt+1e-6).sum()),
      'interpretation':'Event scopes/rounding may differ. Rates are labeled proxies and require minimum-volume rules.'})
store('service_denominator_checks',pd.DataFrame(service_checks))

# Period reconstruction feasibility: the algebra is conditional, not a validated new source series.
reconstruction=[]
for recent,six in [('avg3mou','avg6mou'),('avg3qty','avg6qty'),('avg3rev','avg6rev')]:
    present=data[recent].notna()&data[six].notna();tenured=present&(data.months>=6)
    implied=2*data[six]-data[recent]
    reconstruction.append({'recent':recent,'six_month':six,'paired_n':int(present.sum()),'paired_tenure_ge6_n':int(tenured.sum()),
       'negative_implied_preceding_n':int((present&(implied<0)).sum()),'negative_implied_tenure_ge6_n':int((tenured&(implied<0)).sum()),
       'median_implied_preceding_if_nonnegative':implied.loc[tenured&(implied>=0)].median(),
       'integer_valued_fraction_recent':float((data.loc[present,recent]%1==0).mean()),
       'integer_valued_fraction_six':float((data.loc[present,six]%1==0).mean()),
       'status':'Conditional algebra only: aligned endpoints, arithmetic month weights and rounding not documented. Not used as primary model feature or confirmed trend.'})
store('preceding_period_feasibility',pd.DataFrame(reconstruction))
agreement=pd.crosstab(groups['change_mou_sign'],groups['usage_3_to_6'],dropna=False).reset_index()
store('decline_measure_agreement',agreement)
store('window_missingness_by_tenure',data.groupby(groups['tenure'],observed=True).agg(n=('churn','size'),
 avg6mou_missing=('avg6mou',lambda s:s.isna().sum()),avg6rev_missing=('avg6rev',lambda s:s.isna().sum()),
 avg6qty_missing=('avg6qty',lambda s:s.isna().sum()),churn_rate=('churn','mean')).reset_index(names='tenure_group'))

# Commercial candidates use transparent, outcome-independent cutoffs. Severe contraction
# candidates follow exploratory inspection of the fixed <0.5 bins; no fresh confirmation is claimed.
tr=data.iloc[train_idx]
thresholds={'overage_q80':float(tr.ovrrev_Mean.quantile(.8)),
 'share_positive_q75':float(tr.loc[tr.overage_share>0,'overage_share'].quantile(.75)),
 'equipment_q75':float(tr.eqpdays.quantile(.75)),'low_usage_q25':float(tr.mou_Mean.quantile(.25)),
 'failure_q75':float(tr.voice_failure_rate.quantile(.75)), 'care_positive_q75':float(tr.loc[tr.custcare_Mean>0,'custcare_Mean'].quantile(.75))}
old=data.eqpdays>=thresholds['equipment_q75'];down=data.usage_3_to_6<.8;high=data.ovrrev_Mean>=thresholds['overage_q80']
share=data.overage_share>=thresholds['share_positive_q75'];gap=data.household_gap>0
fail=data.voice_failure_rate>=thresholds['failure_q75'];low=data.mou_Mean<=thresholds['low_usage_q25']
segments={
 'Severe usage contraction':(data.usage_3_to_6<.5,data.usage_3_to_6.notna(),'Low-cost disengagement diagnostic/re-engagement experiment','Overlapping summary ratio; no causal rescue evidence'),
 'Severe call contraction':(data.calls_3_to_6<.5,data.calls_3_to_6.notna(),'Inspect relationship disengagement and service needs','Call-count summaries overlap; no verified monthly timeline'),
 'High overage amount':(high,data.ovrrev_Mean.notna(),'Verify tariff fit; no automatic discount','Plan mismatch and response remain hypothetical'),
 'High overage share':(share,data.overage_share.notna(),'Review recurring plan and allowances','Price dissatisfaction not observed'),
 'High share and usage decline':(share&down,data.overage_share.notna()&data.usage_3_to_6.notna(),'Plan review experiment with no-action comparator','Intervention remains hypothetical'),
 'Old equipment and usage decline':(old&down,data.eqpdays.notna()&data.usage_3_to_6.notna(),'Device/service diagnostic; measure response before subsidies','Risk association supports triage only'),
 'Old equipment and low usage':(old&low,data.eqpdays.notna()&data.mou_Mean.notna(),'Diagnose low use and equipment needs','No causal device replacement evidence'),
 'High voice failure rate':(fail,data.voice_failure_rate.notna(),'Investigate customer service quality','Proxy has scope and denominator limits'),
 'High failure and usage decline':(fail&down,data.voice_failure_rate.notna()&data.usage_3_to_6.notna(),'Technical triage pilot','Service recovery effect unobserved'),
 'Household count gap':(gap,data.household_gap.notna(),'Verify subscriber status and billing','No household identity or contagion inference'),
 'Household gap and usage decline':(gap&down,data.household_gap.notna()&data.usage_3_to_6.notna(),'Subscription reconciliation diagnostic','No automatic household-wide offer'),
 'Frequent care contact':(data.custcare_Mean>=thresholds['care_positive_q75'],data.custcare_Mean.notna(),'Inspect issue resolution and contact purpose','Care contacts may indicate support or recovery, not dissatisfaction')}
segrows=[]
for split,frame in [('portfolio',data),('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
    for name,(mask,eligible,action,status) in segments.items():
        row={'split':split,'segment':name,**summarize(mask.reindex(frame.index)&eligible.reindex(frame.index),frame),
             'eligible_n':int(eligible.reindex(frame.index).sum()),'missing_ineligible_n':int((~eligible.reindex(frame.index)).sum()),
             'potential_intervention':action,'support_status':status,'overlap':'Segments overlap; do not sum exposure across rows'}
        a=frame.loc[(mask&eligible).reindex(frame.index),'churn'];b=frame.loc[(~mask&eligible).reindex(frame.index),'churn']
        row.update({'comparison_n':len(b),'comparison_rate':b.mean(),'difference_pp':100*(a.mean()-b.mean()),
          'difference_ci_low_pp':100*(a.mean()-b.mean()-1.96*np.sqrt(a.var(ddof=0)/len(a)+b.var(ddof=0)/len(b))),
          'difference_ci_high_pp':100*(a.mean()-b.mean()+1.96*np.sqrt(a.var(ddof=0)/len(a)+b.var(ddof=0)/len(b)))})
        pooled=(a.sum()+b.sum())/(len(a)+len(b));se=np.sqrt(pooled*(1-pooled)*(1/len(a)+1/len(b)))
        row['p_value']=2*norm.sf(abs((a.mean()-b.mean())/se)) if se else np.nan
        row['minimum_size_status']='adequate descriptive n' if len(a)>= (100 if split=='test_reused' else 500) else 'small; no reliable segment recommendation'
        segrows.append(row)
seg=pd.DataFrame(segrows)
for split in seg.split.unique():
    ix=seg.index[seg.split==split];seg.loc[ix,'BH_q_within_split']=bh(seg.loc[ix,'p_value'])
store('commercial_segments',seg)

# Sensitivity cutoffs are fixed quantities/quantiles, never optimized against churn.
sensitivity=[]
for oldq in [.65,.75,.85]:
    cutoff=tr.eqpdays.quantile(oldq)
    for ratio_cut in [.7,.8,.9,1.0]:
        for split,frame in [('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
            eligible=frame.eqpdays.notna()&frame.usage_3_to_6.notna()
            m=eligible&(frame.eqpdays>=cutoff)&(frame.usage_3_to_6<ratio_cut)
            a=frame.loc[m,'churn'];b=frame.loc[eligible&~m,'churn']
            sensitivity.append({'family':'equipment_and_usage','old_training_quantile':oldq,'age_cutoff':cutoff,'usage_ratio_cut':ratio_cut,'split':split,
               **summarize(m,frame),'complement_n':len(b),'complement_rate':b.mean(),'difference_pp':100*(a.mean()-b.mean())})
for q in [.7,.8,.9]:
    cut=tr.ovrrev_Mean.quantile(q)
    for split,frame in [('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
        m=frame.ovrrev_Mean>=cut;elig=frame.ovrrev_Mean.notna();b=frame.loc[elig&~m,'churn']
        sensitivity.append({'family':'high_overage','overage_training_quantile':q,'overage_cutoff':cut,'split':split,**summarize(m,frame),
          'complement_n':len(b),'complement_rate':b.mean(),'difference_pp':100*(frame.loc[m,'churn'].mean()-b.mean())})
for cut in [.4,.5,.6,.7]:
    for split,frame in [('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
        eligible=frame.usage_3_to_6.notna();m=eligible&(frame.usage_3_to_6<cut);b=frame.loc[eligible&~m,'churn']
        sensitivity.append({'family':'severe_usage_contraction','usage_ratio_cut':cut,'split':split,**summarize(m,frame),
          'complement_n':len(b),'complement_rate':b.mean(),'difference_pp':100*(frame.loc[m,'churn'].mean()-b.mean())})
for family,col,quantiles,positive in [('high_overage_share','overage_share',[.65,.75,.85],True),
 ('frequent_care','custcare_Mean',[.5,.75,.9],True)]:
    source=tr.loc[tr[col]>0,col] if positive else tr[col]
    for q in quantiles:
        cut=source.quantile(q)
        for split,frame in [('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
            eligible=frame[col].notna();m=eligible&(frame[col]>=cut);b=frame.loc[eligible&~m,'churn']
            sensitivity.append({'family':family,'training_quantile':q,'cutoff':cut,'split':split,**summarize(m,frame),
              'complement_n':len(b),'complement_rate':b.mean(),'difference_pp':100*(frame.loc[m,'churn'].mean()-b.mean())})
for gapcut in [1,2,3]:
    for split,frame in [('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
        eligible=frame.household_gap.notna();m=eligible&(frame.household_gap>=gapcut);b=frame.loc[eligible&~m,'churn']
        sensitivity.append({'family':'household_gap','gap_cutoff':gapcut,'split':split,**summarize(m,frame),
          'complement_n':len(b),'complement_rate':b.mean(),'difference_pp':100*(frame.loc[m,'churn'].mean()-b.mean())})
store('threshold_sensitivity',pd.DataFrame(sensitivity))
denom_sens=[]
for minimum in [10,30,100]:
    rate=(data.drop_vce_Mean+data.blck_vce_Mean)/data.plcd_vce_Mean
    elig=(data.plcd_vce_Mean>=minimum)&rate.between(0,1);q=rate.loc[elig&data.index.isin(train_idx)].quantile(.75)
    for split,frame in [('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
        e=elig.reindex(frame.index);m=e&(rate.reindex(frame.index)>=q);b=frame.loc[e&~m,'churn']
        denom_sens.append({'minimum_attempts':minimum,'training_rate_q75':q,'split':split,**summarize(m,frame),
         'eligible_n':int(e.sum()),'complement_rate':b.mean(),'difference_pp':100*(frame.loc[m,'churn'].mean()-b.mean())})
store('failure_denominator_sensitivity',pd.DataFrame(denom_sens))

# Missingness: primary model may use only operational missingness, regardless of audit association.
missing_rows=[]
for col in raw:
    m=raw[col].isna()
    if not m.any():continue
    a=raw.loc[m,'churn'];b=raw.loc[~m,'churn'];lo,hi=wilson(a.sum(),len(a))
    pooled=raw.churn.mean();se=np.sqrt(pooled*(1-pooled)*(1/len(a)+1/len(b)))
    contingency=np.array([[a.sum(),len(a)-a.sum()],[b.sum(),len(b)-b.sum()]])
    expected=np.outer(contingency.sum(axis=1),contingency.sum(axis=0))/contingency.sum()
    use_fisher=bool((expected<5).any())
    ptest=fisher_exact(contingency).pvalue if use_fisher else 2*norm.sf(abs((a.mean()-b.mean())/se))
    missing_rows.append({'column':col,'missing_n':len(a),'missing_rate':a.mean(),'present_n':len(b),'present_rate':b.mean(),
      'difference_pp':100*(a.mean()-b.mean()),'missing_rate_ci_low':lo,'missing_rate_ci_high':hi,
      'p_value':ptest,'test':'Fisher exact (small expected cell)' if use_fisher else 'Two-proportion pooled z',
      'minimum_size_note':'Tiny missing group; no commercial interpretation' if len(a)<100 else 'Adequate descriptive missing group',
      'eligible_for_primary_missingness_feature':col in features,
      'note':'Association only; excluded demographic/proxy missingness cannot determine targeting'})
miss=pd.DataFrame(missing_rows);miss['BH_q_all_missingness_tests']=bh(miss.p_value);store('missingness_associations',miss)

# Revenue distribution tests on observed signed revenue; no normality assumption.
disttests=[]
for col in ['rev_Mean','totmrc_Mean','ovrrev_Mean','totrev','adjrev']:
    for split,frame in [('train',data.iloc[train_idx]),('test_reused',data.iloc[test_idx])]:
        a=frame.loc[frame.churn==1,col].dropna();b=frame.loc[frame.churn==0,col].dropna()
        u=mannwhitneyu(a,b,alternative='two-sided',method='asymptotic');ks=ks_2samp(a,b,method='asymp')
        # Positive rank-biserial: a random churner has larger value more often than a stayer.
        disttests.append({'variable':col,'split':split,'churner_n':len(a),'stayer_n':len(b),'churner_mean':a.mean(),'stayer_mean':b.mean(),
          'churner_median':a.median(),'stayer_median':b.median(),'mean_difference':a.mean()-b.mean(),'median_difference':a.median()-b.median(),
          'rank_biserial':2*u.statistic/(len(a)*len(b))-1,'mann_whitney_p':u.pvalue,'KS_D':ks.statistic,'KS_p':ks.pvalue})
dt=pd.DataFrame(disttests)
for split in dt.split.unique():
    ix=dt.index[dt.split==split];dt.loc[ix,'BH_q_MWU_within_split']=bh(dt.loc[ix,'mann_whitney_p']);dt.loc[ix,'BH_q_KS_within_split']=bh(dt.loc[ix,'KS_p'])
store('revenue_distribution_tests',dt)

# Tail sensitivity changes an exposure denominator, never the primary analytical sample.
tail=[]
for col in ['rev_Mean','ovrrev_Mean','totrev']:
    ceiling=tr[col].quantile(.99)
    for label,mask in [('all_observed',data[col].notna()),('exclude_above_training_p99',data[col].notna()&(data[col]<=ceiling))]:
        g=data.loc[mask];tail.append({'variable':col,'sensitivity':label,'training_p99':ceiling,'n':len(g),'mean':g[col].mean(),'median':g[col].median(),
          'sum_measure':g[col].sum(),'churn_rate':g.churn.mean(),'note':'Sensitivity only; no row excluded from primary portfolio'})
store('tail_sensitivity',pd.DataFrame(tail))
(BASE/'evidence/thresholds.json').write_text(json.dumps({'segments':thresholds,'group_bins':threshold_log},indent=2))
print('EDA tables:',len(tables),'commercial segments:',len(segments))

