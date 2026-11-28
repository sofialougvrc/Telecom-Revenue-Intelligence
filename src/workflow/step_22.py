import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FuncFormatter
from textwrap import wrap
NAVY='#142C46';TEAL='#25847C';AMBER='#D19A35';RED='#B65754';GRAY='#81909E';BG='#FCFCFA'
COLORS={'A Risk':NAVY,'B Revenue':AMBER,'C RELAY':TEAL}
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'text.color':NAVY,'axes.labelcolor':NAVY,
 'xtick.color':NAVY,'ytick.color':NAVY,'font.family':'DejaVu Sans','font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#B8C2CB','grid.color':'#E4E8EB',
 'svg.fonttype':'none','savefig.facecolor':BG})
figure_manifest=[]
def finish(fig,num,title,caption):
    fig.suptitle(title,x=.06,ha='left',fontsize=17,fontweight='bold',color=NAVY)
    fig.text(.06,.025,'\n'.join(wrap(caption,145)),ha='left',va='bottom',fontsize=8,color='#536576')
    fig.tight_layout(rect=[.04,.14,.98,.91])
    stem=f'{num:02d}_'+['model_drivers','driver_patterns','historical_revenue_gains','segment_opportunities','equal_budget_policies',
      'concession_frontier','financial_sensitivity','portfolio_break_even','contribution_waterfall','targeting_tradeoff'][num-1]
    for ext in ['png','svg']:fig.savefig(BASE/'figures'/f'{stem}.{ext}',dpi=300)
    figure_manifest.append({'number':num,'file':stem,'title':title,'caption':caption,'shortlist':True})
    plt.close(fig)

fig,ax=plt.subplots(figsize=(11,6.8));top=importance.head(12).iloc[::-1]
ax.barh(top.feature,top.mean_absolute_SHAP_log_odds,color=TEAL)
ax.set_xlabel('Mean absolute contribution to model score (log odds)');ax.grid(axis='x',alpha=.5);ax.set_axisbelow(True)
finish(fig,1,'Equipment age and usage dominate model explanations',
 'Native LightGBM SHAP; 2,000 development calibration-check customers. Contributions explain prediction, not the effect of changing a feature. Correlated variables share credit; missingness is separate.')

fig,axes=plt.subplots(1,2,figsize=(12,6.6))
for ax,c,label in zip(axes,['eqpdays','mou_Mean'],['Equipment age (days)','Monthly minutes of use']):
    val=pd.to_numeric(dev[c],errors='coerce').to_numpy();svv=shap_group[c].to_numpy();ok=np.isfinite(val)&(val>=0)
    ax.scatter(val[ok],svv[ok],s=9,c=TEAL,alpha=.28,edgecolors='none')
    ax.axhline(0,color=GRAY,lw=1);ax.set_xlabel(label);ax.set_ylabel('Feature SHAP contribution (log odds)')
    if c=='mou_Mean':ax.set_xscale('symlog',linthresh=10)
finish(fig,2,'Operational indicators have nonlinear model relationships',
 'Same 2,000 development customers; observed nonnegative values shown. Missing values omitted from this plot only. Usage axis uses symmetric log scaling above 10 minutes. Neither pattern estimates treatment benefit.')

g=pd.DataFrame(gainrows);fig,ax=plt.subplots(figsize=(10.7,6.7))
for pol in policies:
    d=g[g.policy==pol];ax.plot(d.contact_fraction,d.churner_revenue_capture,label=pol,color=COLORS[pol],lw=2.3)
ax.plot([0,1],[0,1],color=GRAY,ls='--',label='Random reference');ax.set_xlabel('Share of eligible customers contacted');ax.set_ylabel('Share of historical churner monthly revenue captured')
ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False)
finish(fig,3,'Revenue weighting captures more historical commercial exposure',
 f'Reused holdout: {len(cohort):,} eligible positive-overage customers. B uses hypothetical 3% prior-adjusted p × observed revenue; C uses base-case expected contribution. Historical capture is not retained revenue or profit; no treatment outcomes exist.')

fig,ax=plt.subplots(figsize=(11.6,7.2));d=segment_test
ax.scatter(d.monthly_revenue_mean,d.churn_rate,s=d.n/8,color=TEAL,alpha=.45,edgecolor=TEAL)
labels={'Severe usage contraction':'Severe usage contraction','High overage amount':'High overage amount',
 'Old equipment and usage decline':'Old device + decline','Household count gap':'Subscriber count gap',
 'Frequent care contact':'Frequent care contact','High voice failure rate':'High failure rate'}
for _,r in d.iterrows():
    if r.segment in labels:ax.annotate(labels[r.segment],(r.monthly_revenue_mean,r.churn_rate),xytext=(5,5),textcoords='offset points',fontsize=9)
ax.axhline(test.churn.mean(),color=GRAY,ls='--',label='Reused holdout baseline');ax.set_xlabel('Mean observed monthly revenue (MU)');ax.set_ylabel('Observed churn rate');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False)
finish(fig,4,'High risk and high revenue describe different opportunities',
 'Previously specified diagnostic segments in 20,000 reused holdout customers; circles scale with segment n (179–3,926). Segments overlap; do not add exposures. Overage segments have higher revenue but modest churn lift. Frequent care contact has lower churn.')

fig,axes=plt.subplots(1,3,figsize=(13.2,6.9),sharey=True)
for ax,sc in zip(axes,scenarios):
    d=financial[(financial.scenario==sc['name'])&(financial.design=='Equal budgets')]
    ax.bar(d.policy,d.planned_net_contribution/1000,color=[COLORS[p] for p in d.policy]);ax.axhline(0,color=GRAY,lw=1)
    ax.set_title(sc['name']);ax.tick_params(axis='x',rotation=20)
    for j,(_,r) in enumerate(d.iterrows()):ax.annotate(f'n={r.selected_n:,}',(j,r.planned_net_contribution/1000),xytext=(0,-14 if r.planned_net_contribution<0 else 4),textcoords='offset points',ha='center',fontsize=8)
axes[0].set_ylabel('Conditional planned net contribution (thousand MU)')
finish(fig,5,'Concession economics can overwhelm targeting gains',
 f'Fixed {len(cohort):,}-customer sample; cap 1,138 contacts. Each scenario gives all policies identical cash and discount-commitment budgets; counts differ when offers consume more budget. Includes 5,000 MU fixed cost. All three scenarios fail the common launch gate; conditional simulation only.')

ff=pd.DataFrame(front);fig,ax=plt.subplots(figsize=(11,6.7));d=ff[ff.s_assumed==.2]
for col,label,color in [('Dmax_original','Original: concession × margin',GRAY),('Dmax_fixed_cost_discount','Discount costs full MU',AMBER),('Dmax_acceptance_timing','Plus 40% acceptance and 1.5-month departure',TEAL)]:
    ax.plot(d.p_assumed,d[col],label=label,color=color,lw=2.1)
ax.axhline(0,color=RED,ls='--');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Assumed untreated / business-as-usual departure probability');ax.set_ylabel('Break-even monthly concession (MU)');ax.legend(frameon=False,fontsize=9)
finish(fig,6,'The usable concession frontier depends on cost and timing',
 f'Illustration uses actual eligible median revenue {representative_R:.2f} MU, assumed m=60%, s=20%, H=6 months, contact cost=2 and accepted delivery cost=5 MU. Negative frontier means no nonnegative concession is viable. Curves are assumptions, not measured response.')

fig,axes=plt.subplots(1,2,figsize=(13.2,6.7))
from matplotlib.colors import LinearSegmentedColormap
for ax,fraction in zip(axes,[0,.25]):
    d=sens[(sens.policy=='C RELAY')&(sens.margin==.6)&(sens.concession_fraction==fraction)]
    pv=d.pivot(index='effectiveness',columns='prior',values='planned_net_contribution').sort_index();v=pv.to_numpy()/1000
    im=ax.imshow(v,origin='lower',aspect='auto',cmap=LinearSegmentedColormap.from_list('commercial',[RED,BG,TEAL]),vmin=-5,vmax=5)
    ax.set_title(f'{fraction:.0%} of overage conceded');ax.set_xticks(range(len(pv.columns)),[f'{x:.0%}' for x in pv.columns]);ax.set_yticks(range(len(pv.index)),[f'{x:.0%}' for x in pv.index]);ax.set_xlabel('Hypothetical production prevalence');ax.set_ylabel('Assumed departures prevented')
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):ax.text(j,i,f'{v[i,j]:.1f}',ha='center',va='center',color=NAVY)
    fig.colorbar(im,ax=ax,label='Planned net contribution (thousand MU)',shrink=.85)
finish(fig,7,'Probability and response assumptions determine viability',
 'RELAY with common budgets and positive-customer-EV eligibility; 60% margin, 40% acceptance, six months, 5,000 MU fixed cost. Same assumed response at zero concession is unproven. Negative values include hypothetical launch cost even if no customer qualifies; operational no-launch value is zero. Label shift is unverified.')

fig,ax=plt.subplots(figsize=(11,6.7));br=pd.DataFrame(breaks)
for sc,color in zip(scenarios,[GRAY,NAVY,TEAL]):
    r=br[(br.scenario==sc['name'])&(br.policy=='C RELAY')].iloc[0]
    ss=np.linspace(0,1,101);net=r.portfolio_fixed_rank_delta_at_s0+r.portfolio_fixed_rank_slope*ss-sc['fixed_cost']
    ax.plot(ss,net/1000,label=f"{sc['name']} (break-even s={r.portfolio_break_even_s_including_fixed:.0%})",lw=2,color=color)
ax.axhline(0,color=GRAY,ls='--');ax.set_xlabel('Assumed fraction of departures prevented (s)');ax.set_ylabel('Conditional net contribution (thousand MU)');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False)
finish(fig,8,'Some portfolios cannot break even at any feasible rescue rate',
 'RELAY exact-contact portfolios, n=1,138 each; rankings frozen at each scenario before varying response. Includes acceptance, full discount costs, departure timing and fixed expense. Constant s is hypothetical; a break-even s above 100% is infeasible.')

fig,ax=plt.subplots(figsize=(12,6.7));w=financial[(financial.scenario=='Optimistic')&(financial.design=='Equal contacts')&(financial.policy=='C RELAY')].iloc[0]
gross=scenarios[2]['margin']*w.gross_incremental_revenue
vals=[gross,-w.stayer_cannibalization,-w.predeparture_discounts,-w.rescued_period_discounts,-w.intervention_cash,-w.fixed_cost_if_launched]
labs=['Recovered revenue\n× margin','Discounts to\nnatural stayers','Predeparture\ndiscounts','Rescued-period\ndiscounts','Delivery\ncash','Fixed\nimplementation']
running=0
for i,v in enumerate(vals):
    nxt=running+v;ax.bar(i,abs(v)/1000,bottom=min(running,nxt)/1000,color=TEAL if v>=0 else AMBER)
    ax.text(i,(max(running,nxt)+gross*.025)/1000,f'{v/1000:+.2f}',ha='center',fontsize=9);running=nxt
ax.bar(6,running/1000,color=TEAL if running>0 else RED);ax.text(6,running/1000,f'{running/1000:+.2f}',ha='center',va='top');labs+=['Net\ncontribution']
ax.set_xticks(range(7),labs);ax.set_ylabel('Conditional contribution (thousand MU)');ax.axhline(0,color=GRAY,lw=1)
ax.set_ylim(min(-1.2,running/1000-.8),gross/1000*1.15)
finish(fig,9,'Even the optimistic case falls short after implementation cost',
 f'Hypothetical optimistic RELAY exact-contact portfolio, n={w.selected_n:,}; expected additional departures prevented={w.expected_incremental_retained:.1f}. Discounts to natural stayers are cannibalization; all figures are conditional expectations, not realized revenue or an experiment.')

fig,axes=plt.subplots(1,2,figsize=(12,6.7))
h=pd.DataFrame(hist);h=h[(h.population=='Financially eligible')&(h.assumed_prior==.03)]
for pol in ['A Risk','B Revenue']:
    d=h[h.policy==pol]
    axes[0].plot(d.capacity_fraction,d.historical_precision,'o-',label=pol,color=COLORS[pol]);axes[1].plot(d.capacity_fraction,d.share_historical_churner_revenue,'o-',label=pol,color=COLORS[pol])
for ax in axes:ax.set_xlabel('Contact capacity');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False)
axes[0].set_ylabel('Observed churn precision');axes[1].set_ylabel('Historical churner monthly revenue capture')
finish(fig,10,'A commercial objective changes the targeting trade-off',
 f'Financially eligible reused holdout, n={int(valid.sum()):,}; same frozen scores and exact 5%, 10%, 20% contact capacities. B uses hypothetical 3% prior correction. Better revenue capture sacrifices churn precision; neither measure demonstrates successful retention.')
save(figure_manifest,'figure_shortlist')
print('Ten figures written in PNG (300 dpi) and SVG.',flush=True)

