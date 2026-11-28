"""Identifier and join integrity extracted from the submitted validation logic."""
import pandas as pd


def merge_one_to_one(left, right, key):
    """Fail on missing/duplicate/unmatched keys instead of inflating observations."""
    for frame in (left, right):
        if frame[key].isna().any() or not frame[key].is_unique:
            raise ValueError('Join keys must be unique and complete')
    if set(left[key]) != set(right[key]):
        raise ValueError('Unmatched keys require an explicit analytical decision')
    return left.merge(right, on=key, validate='one_to_one')


def audit_frame(frame, target=None):
    """Return local structural diagnostics, without printing customer records."""
    result={'rows':len(frame),'columns':len(frame.columns),
            'missing_by_column':frame.isna().sum().to_dict(),
            'duplicate_rows':int(frame.duplicated().sum())}
    if target is not None:
        if frame[target].isna().any() or not set(frame[target].unique()) <= {0,1}:
            raise ValueError('Expected a complete binary target')
        result['target_counts']=frame[target].value_counts().to_dict()
    return result
