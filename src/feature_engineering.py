"""Actual submitted schema-specific features plus reusable guarded calculations."""
from .feature_schema import CommercialFeatures,NumericClipper,RAW_NUMERIC,CATEGORICAL,CORE,EXTENDED,numeric_columns,feature_dictionary
"""Schema-independent forms of the submitted stateless operational calculations.

The actual field map and allowlist are imported from feature_schema.py. These reusable ratio helpers are supplemental; the submitted workflow remains the source of empirical results.
"""
import numpy as np
import pandas as pd


def safe_ratio(numerator, denominator, minimum=0, upper=None):
    numerator=pd.Series(numerator,dtype=float)
    denominator=pd.Series(denominator,dtype=float)
    ok=numerator.notna() & denominator.notna() & (numerator>=0) & (denominator>minimum)
    values=(numerator/denominator).where(ok)
    if upper is not None:values=values.where(values<=upper)
    return values.replace([np.inf,-np.inf],np.nan)


def failure_rate(dropped, blocked, attempted, minimum_attempts):
    """Normalized proxy; event scopes must be verified before use."""
    attempted=pd.Series(attempted,dtype=float)
    values=safe_ratio(pd.Series(dropped)+pd.Series(blocked),attempted,upper=1)
    return values.where(attempted>=minimum_attempts)


def subscription_discrepancy(recorded, active):
    difference=pd.Series(recorded,dtype=float)-pd.Series(active,dtype=float)
    return difference.where(difference>=0)
