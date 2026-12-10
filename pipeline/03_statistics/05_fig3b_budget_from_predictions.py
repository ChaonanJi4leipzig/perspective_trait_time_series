"""Recompute Fig. 3b point budget from stored predictions and pinned draws."""
import numpy as np
import pandas as pd
from config import ROOT, DATA, BUILD
from src import metrics

ORDER = ('LAI','LMA','Chl','Car','EWT','N','C','NSC','Lignin','Fibre','Cellulose')
RAW = ('LMA','N','LAI','C','Chl','EWT','Car','Lignin','Cellulose','Fibre','NSC')
RUN = 'published_temporal_evaluation'

def main():
    formal = pd.read_parquet(ROOT / 'data/predictions/formal_temporal_with_pixel_baselines.parquet')
    original = pd.read_parquet(DATA / 'Fig3b_budget.parquet')
    rows = []
    for trait in ORDER:
        j = RAW.index(trait)
        predictions = np.array([formal[f'NN_{seed}__{j}'].to_numpy(float) for seed in range(42,47)])
        canonical = pd.DataFrame(dict(site_id=formal.site_id,
                                      event_id=formal.target_event_id,
                                      date_utc=pd.to_datetime(formal.target_event_id.str.split(':',n=1).str[1],utc=True),
                                      pixel_id=formal.sample_id,
                                      reference=formal[f'ref__{j}'], qc=True, oos=True,
                                      NN_ensemble=predictions.mean(0),
                                      baseline=formal[f'pixel_season__{j}']))
        result = metrics.evaluate(canonical, prediction_columns={'NN_ensemble':'NN_ensemble'},
                                  data_version=RUN, pixel_ids_stable=False, bootstrap_draws=0)
        point = result['per_seed'].iloc[0]
        defined = canonical[np.isfinite(canonical.baseline)]
        base = metrics.evaluate(defined, prediction_columns={'baseline':'baseline'},
                                data_version=RUN, pixel_ids_stable=False, bootstrap_draws=0)
        baseline_date = float(base['per_seed'].iloc[0].recovered_share_date)
        boot = pd.read_parquet(DATA / f'Fig3b_bootstrap_{trait}.parquet')
        assert len(boot) == 1000
        for level in metrics.LEVELS:
            low, high = np.nanquantile(boot[f'recovered_share_{level}'], [.025,.975])
            rows.append(dict(trait=trait, level=level,
                             share=float(point[f'variance_share_{level}']),
                             recovered=float(point[f'recovered_share_{level}']),
                             recovered_low=low, recovered_high=high,
                             pixel_seasonal_recovered_date=baseline_date))
    calculated = pd.DataFrame(rows)
    merged = calculated.merge(original, on=['trait','level'], suffixes=('_new','_published'),validate='one_to_one')
    assert len(merged) == len(original) == 33
    columns = ('share','recovered','recovered_low','recovered_high','pixel_seasonal_recovered_date')
    for name in columns:
        merged[name+'_difference'] = (merged[name+'_new']-merged[name+'_published']).abs()
    maximum = max(float(merged[name+'_difference'].max()) for name in columns)
    BUILD.mkdir(exist_ok=True)
    merged.to_csv(BUILD / 'fig3b_budget_from_predictions.csv', index=False)
    print('33 Fig. 3b budget rows; maximum absolute difference', maximum)
    assert maximum < 1e-12

if __name__ == '__main__':
    main()
