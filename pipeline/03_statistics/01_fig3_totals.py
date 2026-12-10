"""Recompute Fig. 3 total recovered shares from frozen temporal rows and draws.

Uses stored temporal predictions and 1,000 bootstrap draws.
"""
import numpy as np
import pandas as pd
from config import ROOT, DATA, BUILD
from src import metrics

ORDER = ['LAI','LMA','Chl','Car','EWT','N','C','NSC','Lignin','Fibre','Cellulose']
RAW = ['LMA','N','LAI','C','Chl','EWT','Car','Lignin','Cellulose','Fibre','NSC']
formal = pd.read_parquet(ROOT / 'data/predictions/formal_temporal_with_pixel_baselines.parquet')
budget = pd.read_parquet(DATA / 'Fig3b_budget.parquet')
rows = []
for trait in ORDER:
    j = RAW.index(trait)
    canonical = pd.DataFrame(dict(
        site_id=formal.site_id,
        event_id=formal.target_event_id,
        date_utc=pd.to_datetime(formal.target_event_id.str.split(':',n=1).str[1],utc=True),
        pixel_id=formal.sample_id,
        reference=formal[f'ref__{j}'],
        qc=True,
        oos=True,
        pixel_seasonal=formal[f'pixel_season__{j}'],
    ))
    canonical = canonical[np.isfinite(canonical.pixel_seasonal)]
    result = metrics.evaluate(canonical,prediction_columns={'baseline':'pixel_seasonal'},
                              data_version='published_temporal_evaluation',
                              pixel_ids_stable=False,bootstrap_draws=0)
    point = result['per_seed'].iloc[0]
    boot = pd.read_parquet(DATA / f'Fig3b_bootstrap_{trait}.parquet')
    assert len(boot) == 1000
    totals = boot[[f'recovered_share_{level}' for level in metrics.LEVELS]].sum(axis=1,min_count=3)
    lo, hi = np.nanquantile(totals,[.025,.975])
    b = budget[budget.trait.eq(trait)]
    for level in metrics.LEVELS:
        original = b[b.level.eq(level)].iloc[0]
        ci = np.nanquantile(boot[f'recovered_share_{level}'],[.025,.975])
        assert np.allclose(ci,[original.recovered_low,original.recovered_high],atol=1e-14,rtol=0)
    assert np.isclose(point.recovered_share_date,b.iloc[0].pixel_seasonal_recovered_date,atol=1e-14)
    rows.append(dict(trait=trait,total_recovered=float(b.recovered.sum()),
                     total_low=lo,total_high=hi,
                     pixel_seasonal_total=float(sum(point[f'recovered_share_{level}']
                                                    for level in metrics.LEVELS)),
                     baseline_n=len(result['prepared']['data'])))
BUILD.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_parquet(BUILD / 'Fig3b_totals.parquet',index=False)
