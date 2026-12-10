"""Recompute SI 1 text counts from the frozen local/PC date inventories."""
import json
import pandas as pd
from config import ROOT

def main():
    base = ROOT / 'data/intermediate'
    enmap = pd.read_parquet(base / 'SI1_development_events.parquet')
    s2 = pd.read_parquet(base / 'SI1_S2_observations.parquet')
    pc = pd.read_parquet(base / 'SI1_pc_fill_dates.parquet')
    sites = pd.read_parquet(base / 'SI1_site_classes_filled.parquet')
    valid = s2.loc[s2.valid_observation]
    counts = dict(n_enmap=len(enmap), n_local_valid=len(valid), n_pc_fill=len(pc),
                  n_s2_combined=len(valid)+len(pc))
    assert sites.site_id.nunique() == 41
    keys = pd.MultiIndex.from_product([sites.site_id, range(2022,2027)],names=['site_id','year'])
    enmap_year = enmap.assign(year=pd.to_datetime(enmap.date).dt.year).groupby(['site_id','year']).size().reindex(keys,fill_value=0)
    combined = pd.concat([valid[['site_id','date_utc']],pc[['site_id','date_utc']]],ignore_index=True)
    s2_year = combined.assign(year=pd.to_datetime(combined.date_utc,utc=True,format='mixed').dt.year).groupby(['site_id','year']).size().reindex(keys,fill_value=0)
    counts['median_enmap_per_site_year'] = float(enmap_year.median())
    counts['median_s2_per_site_year'] = float(s2_year.median())
    current = json.loads((ROOT / 'cp2/SI1_counts_receipt.json').read_text())
    earlier = json.loads((ROOT / 'text/render_receipt.json').read_text())
    for name, value in counts.items():
        source = current if name in current else earlier
        assert float(source[name]) == value, (name, value, source[name])
    print(counts)

if __name__ == '__main__':
    main()
