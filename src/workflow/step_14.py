cv_rows=[];fold_rows=[];oof_cache={};best_params={}
def evaluate_config(family,params,rep,tag):
    oof=np.empty(len(train_idx));fold_values=[]
    for f,(a,b) in enumerate(folds):
        start=time.monotonic();model=make_pipeline(family,params,rep)
        model.fit(raw.iloc[train_idx[a]],y.iloc[train_idx[a]])
        p=model.predict_proba(raw.iloc[train_idx[b]])[:,1];actual=y.iloc[train_idx[b]]
        oof[b]=p
        row={'model':family,'representation':rep,'configuration':tag,'fold':f+1,'train_n':len(a),'validation_n':len(b),
          'roc_auc':roc_auc_score(actual,p),'average_precision':average_precision_score(actual,p),
          'brier_score':brier_score_loss(actual,p),'seconds':time.monotonic()-start}
        fold_rows.append(row);fold_values.append(row['roc_auc'])
    row={'model':family,'representation':rep,'configuration':tag,'parameters':json.dumps(params,sort_keys=True),
      'cv_mean_roc_auc':float(np.mean(fold_values)),'cv_sd_roc_auc':float(np.std(fold_values,ddof=1)),
      'oof_roc_auc':roc_auc_score(y.iloc[train_idx],oof),'oof_average_precision':average_precision_score(y.iloc[train_idx],oof),
      'oof_brier':brier_score_loss(y.iloc[train_idx],oof),'n':len(train_idx)}
    cv_rows.append(row);oof_cache[(family,rep,tag)]=oof
    pd.DataFrame(cv_rows).to_csv(BASE/'tables/cv_search.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(BASE/'tables/cv_fold_metrics.csv',index=False)
    print('CV',family,rep,tag,round(row['cv_mean_roc_auc'],5),flush=True)
    return row
for family,grid in grids.items():
    results=[]
    for j,p in enumerate(grid):results.append(evaluate_config(family,p,'core',f'core_{j+1}'))
    winner=max(results,key=lambda a:a['cv_mean_roc_auc'])
    best_params[family]=json.loads(winner['parameters'])
initial=pd.DataFrame(cv_rows)
best_by_family=initial.sort_values('cv_mean_roc_auc',ascending=False).drop_duplicates('model')
best_family=best_by_family[best_by_family.model!='Dummy'].iloc[0]['model']
representation_rows=[best_by_family[best_by_family.model==best_family].iloc[0].to_dict()]
for rep in ['raw','extended']:
    representation_rows.append(evaluate_config(best_family,best_params[best_family],rep,'representation_check'))
represults=pd.DataFrame(representation_rows)
best_auc=represults.cv_mean_roc_auc.max()
if float(represults.loc[represults.representation=='core','cv_mean_roc_auc'].iloc[0])>=best_auc-.002:
    representation='core'
else:
    representation=next(rep for rep in ['raw','core','extended'] if float(represults.loc[represults.representation==rep,'cv_mean_roc_auc'].iloc[0])>=best_auc-.002)
represults['selected_representation']=represults.representation==representation
represults.to_csv(BASE/'tables/feature_representation_comparison.csv',index=False)
if representation!='core':
    for family in grids:
        if family!=best_family:evaluate_config(family,best_params[family],representation,'selected_representation')
final_cv=[]
for family in grids:
    candidates=[r for r in cv_rows if r['model']==family and r['representation']==representation]
    winner=max(candidates,key=lambda r:r['cv_mean_roc_auc']);final_cv.append(winner)
    best_params[family]=json.loads(winner['parameters'])
final_cv=pd.DataFrame(final_cv)
final_cv.to_csv(BASE/'tables/selected_cv_models.csv',index=False)
catalog['retained_in_selected_representation']=catalog.feature.isin(CORE if representation=='core' else CORE+EXTENDED if representation=='extended' else [])
catalog['selection_basis']='Block-level CV comparison; individual causal usefulness is not established'
catalog.to_csv(BASE/'feature_dictionary.csv',index=False)
pd.DataFrame({'column':RAW_NUMERIC+CATEGORICAL+CORE+EXTENDED,
 'primary_feature':[c in numeric_columns(representation)+CATEGORICAL for c in RAW_NUMERIC+CATEGORICAL+CORE+EXTENDED]}).to_csv(BASE/'tables/final_feature_allowlist.csv',index=False)
oofout=pd.DataFrame({'Customer_ID':raw.Customer_ID.iloc[train_idx].to_numpy(),'actual_churn':y.iloc[train_idx].to_numpy()})
for _,r in final_cv.iterrows():oofout[r['model']]=oof_cache[(r['model'],representation,r['configuration'])]
oofout.to_csv(BASE/'evidence/development_oof_predictions.csv',index=False)
print('Selected representation:',representation,'CV-leading family:',best_family,flush=True)

