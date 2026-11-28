import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from textwrap import wrap
NAVY='#142C46';TEAL='#25847C';AMBER='#D19A35';RED='#B65754';GRAY='#81909E';BG='#FCFCFA'
plt.rcdefaults()
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'text.color':NAVY,'axes.labelcolor':NAVY,
 'xtick.color':NAVY,'ytick.color':NAVY,'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':BG})
figures=[]
def finish(fig,stem,title,caption):
    fig.suptitle(title,x=.06,ha='left',fontsize=16,fontweight='bold')
    fig.text(.06,.025,'\n'.join(wrap(caption,145)),fontsize=8,va='bottom',color='#536576')
    fig.tight_layout(rect=[.04,.16,.98,.91])
    for ext in ['png','svg']:fig.savefig(BASE/'figures'/f'{stem}.{ext}',dpi=300)
    figures.append({'figure':stem,'title':title,'caption':caption,'claim_type':'Hypothetical financial simulation' if stem not in ['01_overlay_tradeoff','05_model_robustness'] else 'Exploratory association / model-derived historical result'})
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,6.4));d=overlay_df[(overlay_df.model=='LightGBM')&overlay_df.policy.isin(['Revenue','RELAY'])]
axes[0].bar(d.policy,d.observed_sample_churn,color=[AMBER,TEAL]);axes[0].yaxis.set_major_formatter(PercentFormatter(1));axes[0].set_ylabel('Observed sample churn');axes[0].set_ylim(0,1)
axes[1].bar(d.policy,d.mean_monthly_revenue,color=[AMBER,TEAL]);axes[1].set_ylabel('Mean monthly revenue (MU)')
finish(fig,'01_overlay_tradeoff','The diagnostic overlay increases churn concentration, not revenue',
 f'Reused evaluation cohort; Revenue n={len(rosters["LightGBM"]["Revenue"]):,}, overlay n={len(overlay):,}. Fixed revenue ranking uses hypothetical 3% prior. Diagnostic flags are observable indicators, not verified needs or treatment effectiveness.')
fig,axes=plt.subplots(1,2,figsize=(12,6.5));d=financial[(financial.model=='LightGBM')&(financial.design=='Natural contact cap')]
for ax,policy in zip(axes,['Revenue','RELAY']):
    z=d[d.policy==policy];ax.bar(z.scenario,z.planned_net_contribution/1000,color=[RED,AMBER,TEAL]);ax.axhline(0,color=GRAY,lw=1);ax.set_title(policy);ax.set_ylabel('Conditional net contribution (thousand MU)')
finish(fig,'02_scenario_economics','Zero concessions still require revenue to cover recovery costs',
 'Fixed Revenue and RELAY rosters; deployment includes 5,000 MU fixed cost in each scenario. Acceptance, response, prior, persistence, costs and margins are assumptions. No retained customer or profit outcome was observed; research-pilot costs are separate.')
fig,ax=plt.subplots(figsize=(10.8,6.5));d=financial[(financial.model=='LightGBM')&(financial.design=='Equal contacts')&(financial.policy=='RELAY')]
ax.bar(d.scenario,d.max_justified_deployment_fixed,color=[GRAY,AMBER,TEAL]);ax.axhline(5000,color=RED,ls='--',label='Assumed deployment fixed cost')
ax.set_ylabel('Maximum justified fixed deployment expense (MU)');ax.legend(frameon=False)
finish(fig,'03_fixed_cost_ceiling','Deployment scale and fixed expense can determine break-even',
 f'Fixed {len(overlay):,}-customer overlay. Ceiling is max(0, expected contribution before fixed cost), conditional on unverified financial assumptions. This ceiling is not a valuation of information from a validation pilot.')
fig,axes=plt.subplots(1,2,figsize=(12.5,6.5))
for ax,prior in zip(axes,[.03,.1]):
    d=sensitivity[(sensitivity.prior==prior)&(sensitivity.effectiveness==.2)]
    pv=d.pivot(index='escalation_rate',columns='escalation_cost',values='planned_net_contribution')/1000
    im=ax.imshow(pv,origin='lower',aspect='auto',cmap=LinearSegmentedColormap.from_list('profit',[RED,BG,TEAL]),vmin=-15,vmax=15)
    ax.set_xticks(range(len(pv.columns)),[f'{v:.0f}' for v in pv.columns]);ax.set_yticks(range(len(pv.index)),[f'{v:.0%}' for v in pv.index]);ax.set_xlabel('Cost per escalated accepted case (MU)');ax.set_ylabel('Escalation fraction among acceptors');ax.set_title(f'Hypothetical target-window prior {prior:.0%}')
    for i in range(len(pv)):
        for j in range(len(pv.columns)):ax.text(j,i,f'{pv.iloc[i,j]:.1f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=ax,label='Net contribution (thousand MU)',shrink=.85)
finish(fig,'04_escalation_sensitivity','Operational escalation costs can erase a low-cost proposition',
 'Fixed LightGBM overlay, other base assumptions including 20% prevention, 40% acceptance, 60% margin, 75% persistence, six months and 5,000 MU deployment expense. Costs apply to acceptors who would stay as well as potential churners. All financial results hypothetical.')
fig,ax=plt.subplots(figsize=(10.8,6.5));d=robustness[(robustness.prior_assumed==.03)&(robustness.capacity_fraction==.1)]
for j,model in enumerate(['LightGBM','XGBoost']):
    z=d[d.model==model].set_index('policy').loc[['Risk','Revenue']];ax.bar(np.arange(2)+j*.32,z.historical_churner_revenue_capture,.3,label=model,color=[NAVY,TEAL][j])
ax.set_xticks(np.arange(2)+.16,['Risk-only','Revenue-weighted']);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Historical churner monthly revenue capture');ax.legend(frameon=False)
finish(fig,'05_model_robustness','The commercial ranking result can be checked across frozen models',
 f'Identical {len(population):,} billing-eligible reused evaluation customers; {K:,} contacts per model and policy; hypothetical 3% prior adjustment. Original development method rerun; no new model-selection policy. Capture is historical exposure, not recovery.')
fig,ax=plt.subplots(figsize=(11,6.5));sc=base;e=customer_finance(population.iloc[overlay],'LightGBM',sc);sums=e.sum(numeric_only=True)
vals=[sums.gross_incremental_contribution,-sums.contact_cash,-sums.diagnostic_cash,-sums.escalation_cash,-sc['deployment_fixed']]
labels=['Recovered revenue\n× margin','Contact\ncost','Diagnostic\ncost','Escalation\ncost','Deployment\nfixed cost'];running=0
for j,v in enumerate(vals):
    nxt=running+v;ax.bar(j,abs(v),bottom=min(running,nxt),color=TEAL if v>0 else AMBER);ax.annotate(f'{v:+,.0f}',(j,max(running,nxt)),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9);running=nxt
ax.bar(5,running,color=TEAL if running>0 else RED);labels+=['Net\ncontribution'];ax.set_xticks(range(6),labels);ax.set_ylabel('Conditional contribution (MU)');ax.axhline(0,color=GRAY,lw=1)
finish(fig,'06_base_cost_waterfall','Diagnostic spending on natural stayers must remain in the economics',
 f'Base-case fixed overlay n={len(overlay):,}; all contact costs paid, diagnostics charged to all acceptors, and escalation to an assumed share of acceptors. No discounts. Fixed expense is deployment expense, not the separate research-pilot budget. Hypothetical, not realized.')
save(figures,'figure_register')

