"""Auditable pointwise features; no outcome or sample statistics are consulted."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin

RAW_NUMERIC=['rev_Mean','totmrc_Mean','ovrrev_Mean','ovrmou_Mean','vceovr_Mean','datovr_Mean',
 'mou_Mean','avg3mou','avg6mou','avg3qty','avg6qty','avg3rev','avg6rev','avgrev','avgmou','avgqty',
 'months','eqpdays','phones','models','hnd_price','uniqsubs','actvsubs',
 'drop_vce_Mean','blck_vce_Mean','plcd_vce_Mean','comp_vce_Mean','drop_dat_Mean','blck_dat_Mean','plcd_dat_Mean',
 'custcare_Mean','cc_mou_Mean','ccrndmou_Mean']
CATEGORICAL=['new_cell','dualband','refurb_new','hnd_webcap']
CORE=['household_gap','overage_share','voice_failure_rate','usage_3_to_6','calls_3_to_6','revenue_3_to_6']
EXTENDED=['recurring_share','usage_3_to_lifetime','revenue_3_to_lifetime','voice_completion_rate',
 'care_calls_per_100_attempts','care_minutes_per_contact','revenue_summary_deviation',
 'usage_contraction','equipment_age_x_contraction','overage_share_x_contraction']
EXCLUDED=['Customer_ID','churn','ethnic','marital','income','crclscod','asl_flag','creditcd','kid0_2','kid3_5',
 'kid6_10','kid11_15','kid16_17','adults','HHstatin','prizm_social_one','ownrent','dwlltype','dwllsize',
 'lor','truck','rv','numbcars','forgntvl','infobase','area','change_mou','change_rev','totrev','adjrev']

def numeric_columns(representation='core'):
    return RAW_NUMERIC+(CORE if representation in ['core','extended'] else [])+(EXTENDED if representation=='extended' else [])

class CommercialFeatures(BaseEstimator,TransformerMixin):
    def __init__(self,representation='core'):self.representation=representation
    def fit(self,X,y=None):
        if self.representation not in ['raw','core','extended']:raise ValueError('Unknown representation')
        missing=set(RAW_NUMERIC+CATEGORICAL)-set(X.columns)
        if missing:raise ValueError(f'Missing raw input fields: {sorted(missing)}')
        self.feature_names_in_=np.array(X.columns,dtype=object)
        self.n_features_in_=X.shape[1]
        return self
    def transform(self,X):
        d=X[RAW_NUMERIC+CATEGORICAL].copy()
        impossible=[c for c in RAW_NUMERIC if c not in ['rev_Mean','totmrc_Mean','avg3rev','avg6rev','avgrev','hnd_price']]
        # All counts, usage, tenure and ages must be nonnegative. Billing credits remain signed.
        for col in impossible:d.loc[d[col]<0,col]=np.nan
        d=d.replace([np.inf,-np.inf],np.nan)
        def ratio(a,b,minimum=0,upper=None):
            ok=a.notna()&b.notna()&(a>=0)&(b>minimum)
            v=(a/b).where(ok)
            if upper is not None:v=v.where(v<=upper)
            return v.replace([np.inf,-np.inf],np.nan)
        d['household_gap']=d.uniqsubs-d.actvsubs
        d.loc[d.household_gap<0,'household_gap']=np.nan
        d['overage_share']=ratio(d.ovrrev_Mean,d.rev_Mean,upper=1)
        d['voice_failure_rate']=ratio(d.drop_vce_Mean+d.blck_vce_Mean,d.plcd_vce_Mean,29.999999,1)
        d['usage_3_to_6']=ratio(d.avg3mou,d.avg6mou)
        d['calls_3_to_6']=ratio(d.avg3qty,d.avg6qty)
        d['revenue_3_to_6']=ratio(d.avg3rev,d.avg6rev)
        d['recurring_share']=ratio(d.totmrc_Mean,d.rev_Mean,upper=1)
        d['usage_3_to_lifetime']=ratio(d.avg3mou,d.avgmou)
        d['revenue_3_to_lifetime']=ratio(d.avg3rev,d.avgrev)
        d['voice_completion_rate']=ratio(d.comp_vce_Mean,d.plcd_vce_Mean,29.999999,1)
        d['care_calls_per_100_attempts']=100*ratio(d.custcare_Mean,d.plcd_vce_Mean,29.999999)
        d['care_minutes_per_contact']=ratio(d.cc_mou_Mean,d.custcare_Mean)
        scale=d.avg3rev.abs()+d.avg6rev.abs()
        d['revenue_summary_deviation']=(2*(d.avg3rev-d.avg6rev).abs()/scale).where(scale>0)
        d['usage_contraction']=(1-d.usage_3_to_6).clip(lower=0)
        d['equipment_age_x_contraction']=(d.eqpdays/365)*d.usage_contraction
        d['overage_share_x_contraction']=d.overage_share*d.usage_contraction
        for col in CATEGORICAL:d[col]=d[col].astype(object).where(d[col].notna(),np.nan)
        cols=numeric_columns(self.representation)+CATEGORICAL
        assert not set(cols)&set(EXCLUDED)
        return d[cols]
    def get_feature_names_out(self,input_features=None):
        return np.array(numeric_columns(self.representation)+CATEGORICAL,dtype=object)

class NumericClipper(BaseEstimator,TransformerMixin):
    """Training quantiles only; preserve binary missing-indicator columns."""
    def __init__(self,n_continuous):self.n_continuous=n_continuous
    def fit(self,X,y=None):
        self.low_=np.quantile(X,.005,axis=0);self.high_=np.quantile(X,.995,axis=0)
        self.low_[self.n_continuous:]=-np.inf;self.high_[self.n_continuous:]=np.inf
        return self
    def transform(self,X):return np.clip(X,self.low_,self.high_)

def feature_dictionary():
    rows=[
      ('household_gap','uniqsubs - actvsubs','Number of recorded unique subscriptions not currently active; no household identity or contagion inference','Counts must be nonnegative; negative gaps invalid'),
      ('overage_share','ovrrev_Mean / rev_Mean','Portion of observed charge represented by overage; not dissatisfaction or margin','Positive revenue; nonnegative overage; ratio at most 1'),
      ('voice_failure_rate','(drop_vce_Mean + blck_vce_Mean) / plcd_vce_Mean','Usage-normalized failure proxy, not an engineering network failure probability','At least 30 attempted voice calls; bounded 0–1; scopes may differ'),
      ('usage_3_to_6','avg3mou / avg6mou','Recent activity relative to overlapping six-month summary','Nonnegative numerator; positive denominator; no preceding-period reconstruction'),
      ('calls_3_to_6','avg3qty / avg6qty','Recent call frequency relative to overlapping six-month summary','Same ratio eligibility; not independent growth'),
      ('revenue_3_to_6','avg3rev / avg6rev','Recent positive-domain billing level relative to overlapping summary','Nonnegative recent revenue; positive baseline; credits remain raw but ratio ineligible'),
      ('recurring_share','totmrc_Mean / rev_Mean','Conditional recurring charge fraction; billing does not reconcile exactly','Positive revenue; nonnegative recurring charge; ratio at most 1; many otherwise valid bills ineligible'),
      ('usage_3_to_lifetime','avg3mou / avgmou','Recent activity relative to customer lifetime average','Positive lifetime baseline; different/overlapping histories'),
      ('revenue_3_to_lifetime','avg3rev / avgrev','Recent billing relative to lifetime monthly average','Nonnegative recent revenue and positive lifetime baseline'),
      ('voice_completion_rate','comp_vce_Mean / plcd_vce_Mean','Voice completion proxy normalized for call volume','At least 30 attempted calls; bounded 0–1; event scopes uncertain'),
      ('care_calls_per_100_attempts','100 * custcare_Mean / plcd_vce_Mean','Care interaction intensity relative to calling activity','At least 30 attempted voice calls; ratio can exceed 100; no dissatisfaction assumption'),
      ('care_minutes_per_contact','cc_mou_Mean / custcare_Mean','Mean care duration per recorded contact, if numerator/denominator averaging compatible','Positive contacts; nonnegative minutes; zero-contact customer is ineligible, not assigned zero duration'),
      ('revenue_summary_deviation','2 * abs(avg3rev - avg6rev) / (abs(avg3rev) + abs(avg6rev))','Scale-free symmetric discrepancy between overlapping averages; NOT measured revenue volatility','Both summaries observed; positive sum of absolute magnitudes; range 0–2; no variance claim'),
      ('usage_contraction','max(0,1 - usage_3_to_6)','Contraction relative to overlapping summary, bounded 0–1','Propagate invalid/missing ratio; not an independent-period decline rate'),
      ('equipment_age_x_contraction','(eqpdays / 365) * usage_contraction','Transparent age/contraction product to test conditional predictive value','Missing/negative age invalid; not evidence replacement works'),
      ('overage_share_x_contraction','overage_share * usage_contraction','Transparent overage/contraction product to test conditional predictive value','Propagate share/contraction eligibility; no causal bill-shock interpretation')]
    return pd.DataFrame([{'feature':n,'formula':f,'business_interpretation':b,'domain_and_limitations':d,
      'candidate_block':'core' if n in CORE else 'extended','timing':'Current/historical per documentation; source timestamps absent, not independently certifiable'} for n,f,b,d in rows])
