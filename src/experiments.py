"""Submitted normal-approximation power method, parameterized without study results."""
import math
from scipy.stats import norm


def equal_arm_sample_size(profit_sd,itt_effect,power,*,family_alpha,primary_contrasts,
                          arms,mean_cluster_size,icc,incomplete_fraction):
    if profit_sd<=0 or itt_effect<=0 or not 0<power<1:raise ValueError('Invalid power assumptions')
    if not 0<family_alpha<1 or primary_contrasts<1 or arms<2:raise ValueError('Invalid design')
    if mean_cluster_size<1 or not 0<=icc<=1 or not 0<=incomplete_fraction<1:raise ValueError('Invalid dependence/outcome assumptions')
    alpha=family_alpha/primary_contrasts
    z=norm.ppf(1-alpha/2)+norm.ppf(power)
    n=math.ceil(2*z*z*profit_sd*profit_sd/(itt_effect*itt_effect))
    design_effect=1+(mean_cluster_size-1)*icc
    adjusted=math.ceil(n*design_effect/(1-incomplete_fraction))
    return {'per_arm_independent':n,'total_independent':arms*n,'per_arm_adjusted':adjusted,
            'alpha_per_contrast':alpha,'design_effect':design_effect}
