"""Recompute every Supplementary Table 1 count from frozen local rows."""
import csv
import pandas as pd
from config import ROOT, TABLES
from src.io import read_parquet

assignment = pd.read_parquet(ROOT / 'data/models/production/bundle/fold_assignment_v3.parquet')
development = assignment[assignment.new_role.eq('development')]
fold0 = assignment[assignment.new_role.eq('fold0')]
complete = assignment[assignment.new_role.isin(['development','fold0'])]
count_scenes = lambda frame: int(frame.product_ids.str.count(';').add(1).sum())
assert (complete.site_id.nunique(), count_scenes(complete), len(complete)) == (41,919,518)
assert (development.site_id.nunique(), count_scenes(development), len(development)) == (41,777,438)
assert (fold0.site_id.nunique(), count_scenes(fold0), len(fold0)) == (37,142,80)
training = pd.read_parquet(ROOT / 'data/models/production/training/rows.parquet')
assert len(training) == 827091
anchors = pd.read_parquet(ROOT / 'data/models/development_bundle/anchors.parquet')
assert len(anchors) == 54712
formal_rows = pd.read_parquet(ROOT / 'data/predictions/formal_temporal_with_pixel_baselines.parquet',
                              columns=['target_event_id','site_id'])
spatial_rows = pd.read_parquet(ROOT / 'data/predictions/spatial_reference.parquet',
                               columns=['target_event_id','site_id'])
assert (len(formal_rows), formal_rows.target_event_id.nunique(),formal_rows.site_id.nunique()) == (48656,419,37)
assert (len(spatial_rows), spatial_rows.target_event_id.nunique(),spatial_rows.site_id.nunique()) == (49525,426,41)
fold_rows = read_parquet(ROOT / 'data/fold0/source_chain/per_sample_predictions.parquet')
assert len(fold_rows) == 8776

rows = [
    ['Complete dataset',complete.site_id.nunique(),count_scenes(complete),len(complete),'—'],
    ['Development set',development.site_id.nunique(),count_scenes(development),len(development),f'{len(training):,} (training); {len(anchors):,} (evaluation)'],
    ['Temporal evaluation',formal_rows.site_id.nunique(),'—',formal_rows.target_event_id.nunique(),len(formal_rows)],
    ['Spatial evaluation',spatial_rows.site_id.nunique(),'—',spatial_rows.target_event_id.nunique(),len(spatial_rows)],
    ['Held-out test set (fold 0)',fold0.site_id.nunique(),count_scenes(fold0),len(fold0),len(fold_rows)],
]
TABLES.mkdir(parents=True,exist_ok=True)
with (TABLES / 'Supplementary_Table_1.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['Data level','Sites','EnMAP scenes','Merged EnMAP timesteps','Samples']);w.writerows(rows)
