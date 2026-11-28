CURRENT_SEGMENTS=tables['commercial_segments'].copy(deep=True)
CURRENT_THRESHOLDS=dict(thresholds)
show_table(CURRENT_SEGMENTS.query('split=="test_reused"'),'Commercial segment scorecard',True)
