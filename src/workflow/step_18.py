FRESH_MODELS=dict(models)
FRESH_PREDICTIONS=predout.copy(deep=True)
FRESH_MEMBERSHIP=pd.DataFrame({'Customer_ID':raw.Customer_ID.to_numpy(),'partition':part})
FRESH_METRICS=evaluation.copy(deep=True)
FRESH_SELECTION=json.loads(json.dumps(frozen))
FRESH_PREFERRED=preferred
show_stage(MODEL, 'Model development and evaluation')
