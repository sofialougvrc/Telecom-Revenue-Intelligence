from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2
from scipy.linalg import qr

def signedlog(s):return np.sign(s)*np.log1p(np.abs(s))
explanatory=pd.DataFrame(index=data.index)
explanatory['equipment_age_years']=data.eqpdays/365
explanatory['tenure_years']=data.months/12
explanatory['log_usage']=np.log1p(data.mou_Mean)
explanatory['signed_log_revenue']=signedlog(data.rev_Mean)
explanatory['signed_log_recurring']=signedlog(data.totmrc_Mean)
explanatory['usage_decline_20pct_overlap']=data.usage_down_20pct_overlap
explanatory['household_gap_present']=data.household_gap_present
explanatory['voice_failure_per_10pp']=data.voice_failure_rate*10
explanatory['log_care_calls']=np.log1p(data.custcare_Mean)
explanatory['log_overage']=np.log1p(data.ovrrev_Mean)
explanatory['overage_share_per_10pp']=data.overage_share*10
medians=explanatory.iloc[train_idx].median()
extrain=explanatory.iloc[train_idx]
indicators=[k for k in explanatory if extrain[k].isna().any()]
filled=explanatory.fillna(medians)
for col in indicators:filled[col+'_missing']=explanatory[col].isna().astype(float)
base_cols=[c for c in explanatory if c not in ['overage_share_per_10pp']]+[c+'_missing' for c in indicators if c!='overage_share_per_10pp']
knots=np.unique(extrain.log_overage.dropna().quantile([.25,.5,.75]).to_numpy())
knots=knots[knots>0]
for j,k in enumerate(knots):filled[f'overage_hinge_{j+1}']=np.maximum(filled.log_overage-k,0)
hinges=[f'overage_hinge_{j+1}' for j in range(len(knots))]

fit_diagnostics=[]
def logistic_fit(frame,yy,label,split):
    xx=np.column_stack([np.ones(len(frame)),frame.to_numpy(dtype=float)])
    names=['intercept']+frame.columns.tolist();yy=np.asarray(yy,float)
    assert np.isfinite(xx).all()
    _,rr,piv=qr(xx,mode='economic',pivoting=True);rank=np.linalg.matrix_rank(rr)
    keep=np.sort(piv[:rank]); dropped=[names[i] for i in range(len(names)) if i not in keep]
    xx=xx[:,keep];names=[names[i] for i in keep]
    # Center/scale for numeric stability, then map beta and covariance back to reported units.
    scale=np.std(xx,axis=0);scale[scale==0]=1;xs=xx/scale
    def loss(b):v=xs@b;return np.logaddexp(0,v).sum()-yy@v
    def grad(b):return xs.T@(expit(xs@b)-yy)
    fit=minimize(loss,np.zeros(xs.shape[1]),jac=grad,method='BFGS',options={'gtol':1e-5,'maxiter':500})
    assert np.max(np.abs(grad(fit.x)))<.02,(label,split,fit.message)
    p=expit(xs@fit.x);bread=np.linalg.pinv(xs.T@((p*(1-p))[:,None]*xs))
    meat=xs.T@(((yy-p)**2)[:,None]*xs);covscaled=bread@meat@bread
    beta=fit.x/scale;cov=covscaled/np.outer(scale,scale);se=np.sqrt(np.maximum(np.diag(cov),0))
    ps=2*norm.sf(np.abs(beta/se))
    coeff=pd.DataFrame({'model':label,'split':split,'term':names,'log_odds':beta,'robust_se':se,
      'odds_ratio':np.exp(np.clip(beta,-700,700)),'or_ci_low':np.exp(np.clip(beta-1.96*se,-700,700)),
      'or_ci_high':np.exp(np.clip(beta+1.96*se,-700,700)),'p_value':ps,'n':len(yy),
      'interpretation':'Adjusted observational association, customer HC0 sandwich CI; noncausal; train-fitted medians and missing indicators'})
    fit_diagnostics.append({'model':label,'split':split,'n':len(yy),'design_columns_before_rank_check':len(keep)+len(dropped),
       'full_rank_columns_fitted':len(keep),'dropped_rank_deficient_terms':'|'.join(dropped),
       'max_abs_gradient_scaled':float(np.max(np.abs(grad(fit.x)))),'log_likelihood':-loss(fit.x),
       'convergence_note':str(fit.message)})
    return {'coeff':coeff,'ll':-loss(fit.x),'k':len(beta),'beta':beta,'cov':cov,'names':names,'n':len(yy),'dropped_terms':dropped}

fits={};coef=[];joint=[]
for split,ix in [('train',train_idx),('test_reused',test_idx)]:
    linear=logistic_fit(filled.loc[ix,base_cols],data.loc[ix,'churn'],'Adjusted linear overage',split)
    spline=logistic_fit(filled.loc[ix,base_cols+hinges],data.loc[ix,'churn'],'Adjusted nonlinear overage',split)
    noovercols=[c for c in base_cols if c not in ['log_overage','log_overage_missing']]
    noover=logistic_fit(filled.loc[ix,noovercols],data.loc[ix,'churn'],'Controls without overage',split)
    # Share and amount not included together: they encode related billing structure.
    sharecols=noovercols+['overage_share_per_10pp']+(['overage_share_per_10pp_missing'] if 'overage_share_per_10pp_missing' in filled else [])
    share=logistic_fit(filled.loc[ix,sharecols],data.loc[ix,'churn'],'Adjusted overage share',split)
    for name,fit in [('linear',linear),('spline',spline),('share',share)]:
        fits[(split,name)]=fit;coef.append(fit['coeff'])
    for name,full,small in [('Nonlinear vs linear overage',spline,linear),('Any overage terms vs controls',spline,noover),('Overage share vs controls',share,noover)]:
        statistic=max(0,2*(full['ll']-small['ll']));dfree=full['k']-small['k']
        joint.append({'split':split,'test':name,'likelihood_ratio':statistic,'df':dfree,'p_value':chi2.sf(statistic,dfree),
           'n':len(ix),'note':'Nested likelihood-ratio comparison; assumes independent customers and chosen functional form; exploratory reuse of holdout'})
coeff=pd.concat(coef,ignore_index=True)
for (split,model),ix in coeff.groupby(['split','model']).groups.items():coeff.loc[ix,'BH_q_within_model']=bh(coeff.loc[ix,'p_value'])
store('adjusted_logistic_coefficients',coeff)
joints=pd.DataFrame(joint)
for split,ix in joints.groupby('split').groups.items():joints.loc[ix,'BH_q_within_split']=bh(joints.loc[ix,'p_value'])
store('overage_nonlinearity_tests',joints)

# Explicit interaction family; no search over arbitrary combinations.
interaction_pairs=[('age_x_decline','equipment_age_years','usage_decline_20pct_overlap'),
 ('tenure_x_decline','tenure_years','usage_decline_20pct_overlap'),
 ('failure_x_decline','voice_failure_per_10pp','usage_decline_20pct_overlap'),
 ('overage_x_decline','log_overage','usage_decline_20pct_overlap'),
 ('gap_x_decline','household_gap_present','usage_decline_20pct_overlap'),
 ('gap_x_overage','household_gap_present','log_overage'),
 ('failure_x_care','voice_failure_per_10pp','log_care_calls')]
inter=[]
for split,ix in [('train',train_idx),('test_reused',test_idx)]:
    for name,a,b in interaction_pairs:
        zz=filled[base_cols+hinges].copy();zz[name]=filled[a]*filled[b]
        result=logistic_fit(zz.loc[ix],data.loc[ix,'churn'],name,split)
        row=result['coeff'].loc[result['coeff'].term==name].iloc[0].to_dict()
        row['interaction_definition']=a+' * '+b
        inter.append(row)
inter=pd.DataFrame(inter)
for split,ix in inter.groupby('split').groups.items():inter.loc[ix,'BH_q_interaction_family']=bh(inter.loc[ix,'p_value'])
store('adjusted_interactions',inter)

# Complete-case sensitivity for the core adjusted model; all other analyses retain incomplete customers.
cc=explanatory[base_cols[:len([c for c in explanatory if c!='overage_share_per_10pp'])]].notna().all(axis=1)
ccrows=[]
for split,ix in [('train',train_idx),('test_reused',test_idx)]:
    use=[i for i in ix if cc.loc[i]]
    cols=[c for c in base_cols+hinges if not c.endswith('_missing')]
    fit=logistic_fit(filled.loc[use,cols],data.loc[use,'churn'],'Complete-case nonlinear sensitivity',split)
    ccrows.append(fit['coeff'])
store('complete_case_association_sensitivity',pd.concat(ccrows,ignore_index=True))

# Bootstrap differences for the practical scale of billing gaps (not just p-values).
rng=np.random.default_rng(SEED);boot=[]
frame=data.iloc[test_idx]
for col in ['rev_Mean','totmrc_Mean','ovrrev_Mean']:
    a=frame.loc[frame.churn==1,col].dropna().to_numpy();b=frame.loc[frame.churn==0,col].dropna().to_numpy()
    bs=[]
    for _ in range(300):
        aa=a[rng.integers(0,len(a),len(a))];bb=b[rng.integers(0,len(b),len(b))]
        bs.append([aa.mean()-bb.mean(),np.median(aa)-np.median(bb)])
    bs=np.array(bs)
    boot.append({'variable':col,'split':'test_reused','mean_difference':a.mean()-b.mean(),
      'mean_difference_ci_low':np.quantile(bs[:,0],.025),'mean_difference_ci_high':np.quantile(bs[:,0],.975),
      'median_difference':np.median(a)-np.median(b),'median_difference_ci_low':np.quantile(bs[:,1],.025),
      'median_difference_ci_high':np.quantile(bs[:,1],.975),'bootstrap_replicates':300})
store('billing_difference_bootstrap',pd.DataFrame(boot))
store('regression_fitting_checks',pd.DataFrame(fit_diagnostics))
(BASE/'evidence/regression_design.json').write_text(json.dumps({'base_terms':base_cols,'nonlinear_overage_hinges':hinges,
 'hinge_locations_log1p_overage_training':knots.tolist(),'train_imputation_medians':medians.to_dict(),
 'n_train':len(train_idx),'n_test_reused':len(test_idx),'complete_case_train_n':int(cc.iloc[train_idx].sum()),
 'complete_case_test_n':int(cc.iloc[test_idx].sum()),'inference':'Exploratory observational, not causal or fresh confirmatory evidence; no time or household identifiers'},indent=2))
print('Adjusted regressions and interaction family completed.')

