"""Audit Fig. 3a pooled scores directly from frozen per-pixel predictions."""
import csv
import numpy as np
import pandas as pd
from config import ROOT, BUILD

TRAITS = ('LMA', 'N', 'LAI', 'C', 'Chl', 'EWT', 'Car', 'Lignin', 'Cellulose', 'Fibre', 'NSC')
SOURCE = ('LMA (g/m²)', 'N content (mg/cm²)', 'LAI (m²/m²)', 'C content (mg/cm²)',
          'Chl content (μg/cm²)', 'EWT (mg/cm²)', 'Carotenoid content (μg/cm²)',
          'Lignin (mg/cm²)', 'Cellulose (mg/cm²)', 'Fiber (mg/cm²)', 'NSC (mg/cm²)')

def pooled(reference, prediction):
    y = np.asarray(reference, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    rmse = np.sqrt(np.mean((y-p)**2))
    return len(y), 1 - rmse**2 / np.var(y), rmse / (np.percentile(y, 95)-np.percentile(y, 5))

def main():
    temporal = pd.read_parquet(ROOT / 'data/predictions/formal_temporal_with_pixel_baselines.parquet')
    spatial = pd.read_parquet(ROOT / 'data/predictions/spatial_reference.parquet')
    predictions = pd.read_parquet(ROOT / 'data/predictions/spatial_panel_predictions.parquet')
    assert len(temporal) == 48656 and len(spatial) == 49525
    rows = []
    for j, (trait, source_name) in enumerate(zip(TRAITS, SOURCE)):
        y = temporal[f'ref__{j}']
        scores = [pooled(y, temporal[f'NN_{seed}__{j}']) for seed in range(42, 47)]
        assert all(n == 48656 for n, _, _ in scores)
        for metric, column in [('r2', 1), ('nrmse_P95_P05', 2)]:
            rows.append((trait, 'temporal', 'NN', metric, float(np.mean([score[column] for score in scores]))))
        for model, column in [('pixel_mean', f'pixel_mean__{j}'),
                              ('pixel_seasonal_mean', f'pixel_season__{j}')]:
            n, r2, nrmse = pooled(y, temporal[column])
            assert 0 < n <= 48656
            rows += [(trait, 'temporal', model, 'r2', r2),
                     (trait, 'temporal', model, 'nrmse_P95_P05', nrmse)]
        for metric, column in [('r2', 1), ('nrmse_P95_P05', 2)]:
            values = []
            for seed in range(42, 47):
                one = predictions.loc[predictions.seed.eq(seed), ['sample_id', source_name]]
                joined = spatial[['sample_id', f'reference__{trait}']].merge(one, on='sample_id', validate='one_to_one')
                n, r2, nrmse = pooled(joined[f'reference__{trait}'], joined[source_name])
                assert n == 49525
                values.append((n, r2, nrmse)[column])
            rows.append((trait, 'spatial', 'NN', metric, float(np.mean(values))))
    result = pd.DataFrame(rows, columns=['trait', 'scope', 'model', 'metric', 'mean'])
    expected = pd.read_parquet(ROOT / 'data/intermediate/Fig3a_metrics.parquet')
    joined = result.merge(expected, on=['trait','scope','model','metric'],
                          suffixes=('_recomputed','_submitted'), validate='one_to_one')
    assert len(result) == len(expected) == len(joined) == 88
    joined['absolute_difference'] = (joined.mean_recomputed-joined.mean_submitted).abs()
    BUILD.mkdir(exist_ok=True)
    joined.to_csv(BUILD / 'fig3a_from_predictions.csv', index=False)
    maximum = float(joined.absolute_difference.max())
    print(f'88 Fig. 3a plotted scores; maximum absolute difference {maximum:.3g}')
    assert maximum < 1e-12

if __name__ == '__main__':
    main()
