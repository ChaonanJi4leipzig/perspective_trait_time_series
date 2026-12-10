"""Verify SI 1 event plot rows from the frozen assignment."""
import pandas as pd
from config import ROOT, FOLD0
from src.io import read_parquet

def main():
    assignment = pd.read_parquet(ROOT / 'data/models/production/bundle/fold_assignment_v3.parquet')
    cols = ('event_id','site_id','date','new_role')
    for role, path in [('development', ROOT/'data/intermediate/SI1_development_events.parquet'),
                       ('fold0', FOLD0/'SI1_fold0_events.parquet')]:
        actual = read_parquet(path)
        expected = assignment.loc[assignment.new_role.eq(role), list(cols)]
        assert len(actual) == len(expected) == {'development':438,'fold0':80}[role]
        assert set(map(tuple, actual[list(cols)].to_numpy())) == set(map(tuple, expected.to_numpy()))
        print(role, len(actual), actual.site_id.nunique())

if __name__ == '__main__':
    main()
