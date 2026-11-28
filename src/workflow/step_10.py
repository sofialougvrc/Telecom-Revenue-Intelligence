import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BLUE='#15566d';ORANGE='#c26935';GRAY='#6a7b83'
plt.rcParams.update({'figure.dpi':140,'savefig.dpi':160,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def savefig(name):plt.tight_layout();plt.savefig(BASE/'figures'/f'{name}.png',bbox_inches='tight');plt.close()

fig,axes=plt.subplots(1,3,figsize=(12,3.7))
for ax,col,title in zip(axes,['rev_Mean','totmrc_Mean','ovrrev_Mean'],['Monthly revenue','Monthly recurring charge','Monthly overage revenue']):
    for target,color,label in [(0,BLUE,'Stayed'),(1,ORANGE,'Churned')]:
        values=np.sort(raw.loc[raw.churn==target,col].dropna().to_numpy())
        ax.plot(np.sign(values)*np.log1p(np.abs(values)),np.arange(1,len(values)+1)/len(values),color=color,label=label)
    ax.set_title(title);ax.set_xlabel('Signed log(1 + |MU|)');ax.set_ylabel('Empirical cumulative fraction')
axes[0].legend();fig.suptitle('Billing distributions overlap substantially; all observed values retained',y=1.04);savefig('01_billing_distributions')

fig,axes=plt.subplots(1,2,figsize=(10,4))
g=tables['revenue_deciles'].query("group!='Missing/ineligible'").sort_values('group')
axes[0].bar(g.group,g.monthly_revenue_share*100,color=BLUE);axes[0].set(xlabel='Observed monthly revenue decile (full portfolio ranks)',ylabel='Share of signed monthly billing (%)',title='Billing is concentrated in upper deciles');axes[0].tick_params(axis='x',rotation=45)
g=tables['revenue_concentration'];g=g[g.rank_by=='rev_Mean'];axes[1].plot(g.top_fraction*100,g.share_of_ranked_measure*100,'o-',color=BLUE,label='All observed billing');axes[1].plot(g.top_fraction*100,g.share_of_churner_ranked_measure*100,'o-',color=ORANGE,label='Observed churner billing');axes[1].set(xlabel='Top customers ranked by monthly revenue (%)',ylabel='Share of corresponding billing (%)',title='Historical churner exposure is also concentrated');axes[1].legend(fontsize=8);savefig('02_revenue_concentration')

fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,name,title in zip(axes,['test_group_overage_amount','test_group_overage_share'],['Overage amount','Overage share']):
    g=tables[name];g=g[~g.group.isin(['Missing/ineligible','Negative/adjustment'])].copy();g['order']=g.group.map({'Zero':0,'Q1':1,'Q2':2,'Q3':3,'Q4':4});g=g.sort_values('order')
    ax.errorbar(g.group,g.churn_rate*100,yerr=[100*(g.churn_rate-g.rate_ci_low),100*(g.rate_ci_high-g.churn_rate)],fmt='o-',color=BLUE,capsize=3)
    ax.axhline(data.churn.iloc[test_idx].mean()*100,color=GRAY,ls='--',lw=1);ax.set(xlabel='Zero or positive training-quantile group',ylabel='Observed churn (%)',title=title)
fig.suptitle('Raw overage associations are modest and not simply linear',y=1.04);savefig('03_overage_associations')

fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,name,title in zip(axes,['test_group_usage_3_to_6','test_group_calls_3_to_6'],['Usage minutes','Call frequency']):
    order=['<0.5','0.5-<0.8','0.8-<1','1-<1.2','>=1.2'];g=tables[name].set_index('group').reindex(order)
    ax.errorbar(np.arange(len(order)),g.churn_rate*100,yerr=[100*(g.churn_rate-g.rate_ci_low),100*(g.rate_ci_high-g.churn_rate)],fmt='o-',color=BLUE,capsize=3)
    ax.set_xticks(np.arange(len(order)),order,rotation=25);ax.set(xlabel='Recent 3-month / overlapping 6-month average',ylabel='Observed churn (%)',title=title)
fig.suptitle('Disengagement signals use overlapping summaries, not independent periods',y=1.04);savefig('04_disengagement')

# Four cells use training age cutoff and fixed 0.8 usage ratio; not an interaction effect estimate.
fig,axes=plt.subplots(1,2,figsize=(10,4));frame=data.iloc[test_idx]
heat=np.full((2,2),np.nan);counts=np.zeros((2,2),int)
for oldstate in [0,1]:
    for downstate in [0,1]:
        valid=frame.eqpdays.notna()&frame.usage_3_to_6.notna()
        m=valid&((frame.eqpdays>=thresholds['equipment_q75'])==bool(oldstate))&((frame.usage_3_to_6<.8)==bool(downstate))
        counts[oldstate,downstate]=m.sum();heat[oldstate,downstate]=frame.loc[m,'churn'].mean()*100
im=axes[0].imshow(heat,cmap='Blues',vmin=35,vmax=70)
for i in [0,1]:
    for j in [0,1]:axes[0].text(j,i,f'{heat[i,j]:.1f}%\nn={counts[i,j]:,}',ha='center',va='center',color='black')
axes[0].set_xticks([0,1],['Ratio >=0.8','Ratio <0.8']);axes[0].set_yticks([0,1],['Age below train Q75','Age at/above train Q75']);axes[0].set_title('Observed churn in equipment/usage cells')
sens=tables['threshold_sensitivity'];sens=sens[(sens.family=='equipment_and_usage')&(sens.split=='test_reused')]
for q in [.65,.75,.85]:
    g=sens[sens.old_training_quantile==q];axes[1].plot(g.usage_ratio_cut,g.difference_pp,'o-',label=f'Age train Q{int(q*100)}')
axes[1].axhline(0,color=GRAY,lw=1);axes[1].set(xlabel='Upper cutoff for recent/6-month usage ratio',ylabel='Churn difference vs eligible complement (pp)',title='Direction is stable across alternative thresholds');axes[1].legend(fontsize=8);savefig('05_equipment_and_sensitivity')

fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,name,title in zip(axes,['test_group_voice_failure_rate','test_group_care_calls'],['Voice failure proxy, usage-normalized','Customer-care contacts']):
    g=tables[name];g=g[~g.group.isin(['Missing/ineligible','Negative/adjustment'])].copy();g['order']=g.group.map({'Zero':0,'Q1':1,'Q2':2,'Q3':3,'Q4':4});g=g.sort_values('order')
    ax.errorbar(g.group,g.churn_rate*100,yerr=[100*(g.churn_rate-g.rate_ci_low),100*(g.rate_ci_high-g.churn_rate)],fmt='o-',color=BLUE,capsize=3)
    ax.set(xlabel='Training-quantile group; zero separate for care',ylabel='Observed churn (%)',title=title)
fig.suptitle('Reliability and customer care convey different signals',y=1.04);savefig('06_reliability_and_care')

fig,ax=plt.subplots(figsize=(9,4.7));g=tables['commercial_segments'];g=g[g.split=='test_reused'].sort_values('difference_pp')
ax.errorbar(g.difference_pp,np.arange(len(g)),xerr=[g.difference_pp-g.difference_ci_low_pp,g.difference_ci_high_pp-g.difference_pp],fmt='o',color=BLUE,capsize=3);ax.set_yticks(np.arange(len(g)),g.segment);ax.axvline(0,color=GRAY,lw=1);ax.set(xlabel='Observed churn difference vs eligible complement (pp, nominal 95% CI)',title='Commercial candidate segments include contrary evidence');savefig('07_commercial_segments')

fig,axes=plt.subplots(1,2,figsize=(11,4.7));co=tables['adjusted_logistic_coefficients'];co=co[(co.split=='test_reused')&(co.model=='Adjusted nonlinear overage')]
names={'equipment_age_years':'Equipment age, +1 year','tenure_years':'Tenure, +1 year','usage_decline_20pct_overlap':'Usage ratio <0.8','household_gap_present':'Household count gap',
 'voice_failure_per_10pp':'Voice failure proxy, +10pp','log_care_calls':'Care, +1 log(1+calls)'}
co=co[co.term.isin(names)].copy();co['label']=co.term.map(names);co=co.iloc[::-1]
axes[0].errorbar(co.odds_ratio,np.arange(len(co)),xerr=[co.odds_ratio-co.or_ci_low,co.or_ci_high-co.odds_ratio],fmt='o',color=BLUE,capsize=3);axes[0].set_yticks(np.arange(len(co)),co.label);axes[0].axvline(1,color=GRAY,lw=1);axes[0].set(xlabel='Adjusted odds ratio, customer HC0 95% CI',title='Operational associations after adjustment')
ab=tables['ablation_paired_bootstrap'].iloc[::-1];labels=['Equipment added to tenure','Equipment added to full model','Numeric missing indicators']
axes[1].errorbar(ab.validation_auc_difference,np.arange(len(ab)),xerr=[ab.validation_auc_difference-ab.paired_bootstrap_ci_low,ab.paired_bootstrap_ci_high-ab.validation_auc_difference],fmt='o',color=ORANGE,capsize=3);axes[1].set_yticks(np.arange(len(ab)),labels);axes[1].axvline(0,color=GRAY,lw=1);axes[1].set(xlabel='Validation ROC-AUC difference, paired bootstrap 95% CI',title='Predictive value tested by fixed ablations');savefig('08_adjustment_and_ablation')
print('Eight focused figures generated.')

