import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
BLUE='#15566d';ORANGE='#c26935';GRAY='#70828b'
plt.rcParams.update({'font.size':10,'figure.dpi':140,'savefig.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
def savefig(name):plt.tight_layout();plt.savefig(BASE/'figures'/f'{name}.png',bbox_inches='tight');plt.close()
families=list(grids);colors={'Dummy':GRAY,'Logistic regression':'#769b73','LightGBM':BLUE,'XGBoost':ORANGE}
boot=pd.read_csv(BASE/'tables/holdout_bootstrap_intervals.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,metric,title in zip(axes,['roc_auc','average_precision_AP'],['ROC-AUC','Average precision (non-interpolated AP)']):
    a=boot[boot.metric==metric].set_index('model').loc[families]
    ax.errorbar(a.point,np.arange(len(a)),xerr=[a.point-a.ci_low,a.ci_high-a.point],fmt='o',color=BLUE,capsize=3)
    ax.set_yticks(np.arange(len(a)),families);ax.set(xlabel=title,title=title+' on reused holdout');ax.set_xlim(.45,.8)
fig.suptitle('Modest predictive signal with customer-bootstrap uncertainty',y=1.04);savefig('01_model_comparison')
fig,axes=plt.subplots(1,2,figsize=(10,4))
for family in families:
    p=test_cal[family];fpr,tpr,_=roc_curve(test_actual,p);pr,re,_=precision_recall_curve(test_actual,p)
    axes[0].plot(fpr,tpr,color=colors[family],label=family);axes[1].step(re,pr,where='post',color=colors[family],label=family)
axes[0].plot([0,1],[0,1],'--',color=GRAY);axes[0].set(xlabel='False-positive rate',ylabel='True-positive rate',title='ROC curves')
axes[1].axhline(test_actual.mean(),ls='--',color=GRAY);axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall curves');axes[1].legend(fontsize=8)
savefig('02_ROC_and_PR')
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
compare=calibration_comparison[calibration_comparison.model!='Dummy']
for j,method in enumerate(['raw','sigmoid','isotonic']):
    vals=[compare[(compare.model==m)&(compare.calibration==method)].brier.iloc[0] for m in families[1:]]
    axes[0].bar(np.arange(3)+(j-1)*.24,vals,width=.24,label=method)
axes[0].set_xticks(np.arange(3),families[1:],rotation=15);axes[0].set(ylabel='Brier score (lower is better)',title='Calibration-check comparison, separate from fitting');axes[0].legend(fontsize=8)
for family in families:
    b=pd.DataFrame(reliability_rows(family,chosen_method[family],test_cal[family],test_actual));b=b[b.n>=100]
    axes[1].plot(b.mean_prediction,b.observed_rate,'o-',color=colors[family],label=family)
axes[1].plot([0,1],[0,1],'--',color=GRAY);axes[1].set(xlabel='Mean selected-sample probability',ylabel='Observed churn fraction',title='Reused-holdout reliability, bins n>=100');savefig('03_calibration')
fig,axes=plt.subplots(1,2,figsize=(10,4.2))
for family in families:
    g=deciles[deciles.model==family];axes[0].plot(g.fraction_contacted,g.cumulative_recall_gains,'o-',color=colors[family],label=family)
    axes[1].plot(g.fraction_contacted,g.cumulative_lift,'o-',color=colors[family],label=family)
axes[0].plot([0,1],[0,1],'--',color=GRAY);axes[0].set(xlabel='Top fraction ranked by raw risk',ylabel='Fraction of observed churners captured',title='Cumulative gains')
axes[1].axhline(1,ls='--',color=GRAY);axes[1].set(xlabel='Top fraction ranked by raw risk',ylabel='Lift versus sample prevalence',title='Cumulative lift');axes[1].legend(fontsize=8);savefig('04_gains_and_lift')
fig,axes=plt.subplots(1,2,figsize=(10,4.2));g=deciles[deciles.model==preferred]
axes[0].bar(g.rank_decile,g.precision_in_decile*100,color=BLUE);axes[0].axhline(test_actual.mean()*100,color=GRAY,ls='--');axes[0].set(xlabel='Risk decile, 1 = highest',ylabel='Observed churn (%)',title=preferred+' precision by score decile')
matrix=confusion_matrix(test_actual,test_cal[preferred]>=.5,labels=[0,1]);axes[1].imshow(matrix,cmap='Blues')
for i in range(2):
    for j in range(2):axes[1].text(j,i,f'{matrix[i,j]:,}',ha='center',va='center',color='white' if matrix[i,j]>matrix.max()*.6 else 'black')
axes[1].set_xticks([0,1],['Predicted stay','Predicted churn']);axes[1].set_yticks([0,1],['Actual stay','Actual churn']);axes[1].set_title('Confusion matrix at fixed 0.5');savefig('05_deciles_and_confusion')
fig,axes=plt.subplots(1,2,figsize=(11,4.8))
g=subgroup_test[(subgroup_test.model==preferred)&subgroup_test.eligible_for_stability_comparison].copy().iloc[::-1]
axes[0].barh(g.segment,g.roc_auc,color=BLUE);axes[0].axvline(.5,color=GRAY,ls='--');axes[0].set(xlabel='Within-group ROC-AUC',title='Preferred model stability on reused holdout');axes[0].set_xlim(.45,.8)
im=pd.read_csv(BASE/'tables/development_permutation_importance.csv').head(10).iloc[::-1]
axes[1].barh(im.feature,im.mean_auc_decrease,xerr=im.sd_across_repetitions,color=ORANGE);axes[1].set(xlabel='Development ROC-AUC decrease after permutation',title='Predictive attribution, not intervention effects');savefig('06_stability_and_interpretation')
fig,axes=plt.subplots(1,2,figsize=(10,4.2))
g=represults.copy();axes[0].bar(g.representation,g.cv_mean_roc_auc,color=BLUE);axes[0].set(ylabel='Three-fold mean ROC-AUC',title='Feature block comparison: '+best_family);axes[0].set_ylim(0,.8)
for prior in [.01,.03,.05,.1]:
    xx=np.linspace(.01,.99,200);axes[1].plot(xx,prior_correct(xx,prior),label=f'Hypothetical {prior:.0%}')
axes[1].plot([0,1],[0,1],'--',color=GRAY);axes[1].set(xlabel='Sample probability',ylabel='Prior-adjusted probability',title='Label-shift arithmetic, not production validation');axes[1].legend(fontsize=8);savefig('07_features_and_prior_sensitivity')
print('Seven evaluation figures generated.',flush=True)

