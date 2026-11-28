"""Purely synthetic tests: no original source table, score or outcome is accessed."""
import unittest
import numpy as np
import pandas as pd
from src.validation import merge_one_to_one,audit_frame
from src.feature_engineering import safe_ratio,failure_rate,subscription_discrepancy
from src.preprocessing import NumericClipper
from src.evaluation import prior_adjustment,fit_calibrator,apply_calibrator,choose_calibration
from src.prioritization import select_under_budget
from src.financial_analysis import primary,frontier,diagnostic_financials,portfolio_economics
from src.statistics import wilson,bh
from src.experiments import equal_arm_sample_size
from src.modeling import make_prepared_pipeline as make_pipeline,native_tree_contributions,select_representation,choose_preferred_family
from src.synthetic import make_synthetic_method_fixture


class IntegrityTests(unittest.TestCase):
    def test_merge_does_not_silently_expand_or_drop(self):
        a=pd.DataFrame({'key':[1,2],'left':[3,4]});b=pd.DataFrame({'key':[2,1],'right':[5,6]})
        self.assertEqual(len(merge_one_to_one(a,b,'key')),2)
        with self.assertRaises(ValueError):merge_one_to_one(a,b.iloc[:1],'key')
        with self.assertRaises(ValueError):merge_one_to_one(a,pd.concat([b,b]),'key')

    def test_ratio_domains(self):
        r=safe_ratio([0,-1,2,3],[0,1,4,1],upper=1)
        self.assertTrue(r.isna().iloc[[0,1,3]].all());self.assertEqual(r.iloc[2],.5)
        self.assertTrue(failure_rate([1],[0],[2],minimum_attempts=3).isna().all())
        self.assertTrue(subscription_discrepancy([1],[2]).isna().all())

    def test_binary_target_is_not_imputed(self):
        with self.assertRaises(ValueError):audit_frame(pd.DataFrame({'label':[0,None]}),'label')


class MethodTests(unittest.TestCase):
    def test_actual_schema_factory_on_fictional_inputs(self):
        from src.feature_schema import RAW_NUMERIC,CATEGORICAL
        from src.modeling import make_pipeline as actual_factory
        rng=np.random.default_rng(19);n=48
        X=pd.DataFrame({c:rng.uniform(1,5,n) for c in RAW_NUMERIC})
        for c in CATEGORICAL:X[c]=np.resize(['toy_a','toy_b'],n)
        # Purely fictional denominators prevent an all-missing engineered column.
        X['plcd_vce_Mean']=100.;X['drop_vce_Mean']=1.;X['blck_vce_Mean']=1.
        model=actual_factory('LightGBM',{'n_estimators':8,'num_leaves':3,'min_child_samples':5},'core')
        model.fit(X,np.resize([0,1],n))
        self.assertEqual(native_tree_contributions(model,X).shape[0],n)

    def test_four_families_fit_only_toy_inputs(self):
        X,y=make_synthetic_method_fixture()
        for name,params in [('Dummy',{}),('Logistic regression',{'C':1.}),
                            ('LightGBM',{'n_estimators':8,'num_leaves':3,'min_child_samples':5}),
                            ('XGBoost',{'n_estimators':8,'max_depth':2,'min_child_weight':1})]:
            p=make_pipeline(name,params,['f_a','f_b'],['nominal'])
            p.fit(X.iloc[:64],y.iloc[:64]);score=p.predict_proba(X.iloc[64:])[:,1]
            self.assertTrue(np.isfinite(score).all())
            expected=np.nanmedian(X.iloc[:64][['f_a','f_b']],axis=0)
            np.testing.assert_allclose(p.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute'].statistics_,expected)
            if name=='LightGBM':self.assertEqual(native_tree_contributions(p,X.iloc[64:]).shape[0],len(score))

    def test_clipping_uses_fit_sample(self):
        x=np.array([[0.,0.],[1.,1.],[2.,0.]])
        c=NumericClipper(1).fit(x);old=c.high_.copy();c.transform(np.array([[999.,1.]]))
        np.testing.assert_array_equal(c.high_,old);self.assertTrue(np.isinf(c.high_[1]))

    def test_calibration_and_prior_shift(self):
        p=np.linspace(.1,.9,20);y=np.resize([0,1],20)
        for name in ['raw','sigmoid','isotonic']:
            mapper=fit_calibrator(name,p,y);out=apply_calibrator(name,mapper,p)
            self.assertEqual(len(out),len(p));self.assertTrue(((out>=0)&(out<=1)).all())
        np.testing.assert_allclose(prior_adjustment(p,.4,.4),p)
        self.assertTrue(np.all(np.diff(prior_adjustment(p,.4,.2))>0))
        self.assertEqual(choose_calibration([{'calibration':'raw','brier':.2},{'calibration':'sigmoid','brier':.1999}]),'raw')

    def test_development_selection_rules(self):
        self.assertEqual(select_representation([{'representation':'raw','cv_mean_roc_auc':.6},{'representation':'core','cv_mean_roc_auc':.599}]),'core')
        candidates=pd.DataFrame([{'model':'LightGBM','cv_mean_roc_auc':.6,'brier':.2,'worst_eligible_subgroup_auc':.55},
                                 {'model':'XGBoost','cv_mean_roc_auc':.599,'brier':.2,'worst_eligible_subgroup_auc':.54}])
        self.assertEqual(choose_preferred_family(candidates),'LightGBM')

    def test_unused_capacity_and_budget(self):
        ii=select_under_budget([3,2,1],[0,1,2],[2,2,2],[3,3,3],3,cash_budget=3,reserve_budget=4)
        self.assertEqual(ii.tolist(),[0])
        self.assertEqual(len(select_under_budget([1],[0],[1],[1],0)),0)


class FinancialTests(unittest.TestCase):
    def settings(self):
        return dict(acceptance=.3,effectiveness=.1,margin=.5,horizon=4.,departure_month=1.,
            persistence=.5,contact_cost=.2,diagnostic_cost=.1,escalation_rate=.05,
            escalation_cost=.2,extra_recovery_monthly_cost=0.)

    def test_original_frontier_root(self):
        d=float(frontier(.2,.3,7.,.5,4.,.2))
        self.assertAlmostEqual(primary(.2,.3,7.,d,.5,4.,.2),0)
        self.assertTrue(np.isnan(frontier(1.,0.,7.,.5,4.,.2)))

    def test_mutually_exclusive_financial_states(self):
        s=self.settings();p=np.array([.1,.8]);R=np.array([2.,5.]);f=diagnostic_financials(p,R,**s)
        a=s['acceptance'];save=s['effectiveness'];T=s['persistence']*(s['horizon']-s['departure_month']);c=s['contact_cost'];d=s['diagnostic_cost']+s['escalation_rate']*s['escalation_cost']
        independent=(1-a)*(-c)+a*(1-p)*(-c-d)+a*p*(1-save)*(-c-d)+a*p*save*(T*s['margin']*R-c-d)
        np.testing.assert_allclose(f.incremental_contribution_before_fixed,independent)
        z=diagnostic_financials(p,R,**{**s,'effectiveness':0.})
        np.testing.assert_allclose(z.incremental_contribution_before_fixed,-c-a*d)
        no_accept=diagnostic_financials(p,R,**{**s,'acceptance':0.})
        np.testing.assert_allclose(no_accept.incremental_contribution_before_fixed,-c)
        self.assertTrue((f.diagnostic_cash_natural_stayers>0).all())
        summary=portfolio_economics(f,3.)
        self.assertEqual(summary['net_after_common_no_launch_gate'],0.)

    def test_power_and_intervals(self):
        x=equal_arm_sample_size(1.,.1,.8,family_alpha=.05,primary_contrasts=3,arms=4,
            mean_cluster_size=2,icc=.1,incomplete_fraction=.1)
        self.assertEqual(x['total_independent'],4*x['per_arm_independent'])
        self.assertGreater(x['per_arm_adjusted'],x['per_arm_independent'])
        lo,hi=wilson(2,5);self.assertLess(lo,.4);self.assertGreater(hi,.4)
        q=bh([.01,.2,.8]);self.assertTrue((q>=np.array([.01,.2,.8])).all())


if __name__=='__main__':unittest.main()
