"""Check Fig. 4 cube faces and ensemble bands from stored production cubes."""
import hashlib
import numpy as np
import pandas as pd
from config import ROOT, BUILD

SELECT = (0, 4, 5, 1)
TRAITS = ('LMA', 'CHL', 'EWT', 'N')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    BUILD.mkdir(exist_ok=True)
    for site, site_id in [('Hesse', 45), ('Castelporziano', 32)]:
        production = ROOT / 'data/production' / site
        path = production / 'trait_cube.npz'
        expected_cube = ROOT / 'data/intermediate' / f'Fig4_cube_{site}.npz'
        with np.load(path) as cube, np.load(expected_cube) as plotted:
            dates = pd.to_datetime(cube['dates'], utc=True, format='mixed')
            regular = cube['is_fortnightly']
            summer = np.flatnonzero(regular & (dates.year == 2024))
            faces = np.transpose(cube['mean'][summer][:, SELECT], (1, 0, 2, 3))
            assert faces.shape == plotted['data'].shape == (4, 26, 50, 50)
            assert np.array_equal(faces, plotted['data'], equal_nan=True)
            assert np.array_equal(plotted['display_dates'], cube['dates'][summer])
            assert plotted['trait_names'].tolist() == list(TRAITS)
            assert str(plotted['display_dates'][int(plotted['t0'])])[:10] == '2024-07-27'
            assert regular.sum() == 113
            assert cube['seeds'].tolist() == list(range(42, 47))
            mean, per_seed = cube['mean'], cube['per_seed']
            assert np.array_equal(mean, np.mean(per_seed, axis=0, dtype='f4'), equal_nan=True)
            forest, support = cube['forest_mask'], cube['w7_support']
            rows = []
            for short, j in zip(TRAITS, SELECT):
                for i in np.flatnonzero(regular):
                    keep = forest & support[i]
                    coverage = float(keep.sum() / forest.sum())
                    good = coverage >= 0.8
                    value = float(mean[i, j][keep].mean()) if good else np.nan
                    seeds = np.array([float(per_seed[s, i, j][keep].mean()) for s in range(5)]) if good else np.full(5, np.nan)
                    rows.append(dict(site=site, site_id=site_id, date=dates[i].isoformat(),
                                     trait=short, mean=value, seed_min=float(seeds.min()),
                                     seed_max=float(seeds.max()), coverage=coverage, gate80=good,
                                     forest_pixels=int(forest.sum()), supported_forest_pixels=int(keep.sum())))
        new = BUILD / f'Fig4_ensemble_range_{site}_recomputed.csv'
        pd.DataFrame(rows).to_csv(new, index=False, float_format='%.17g')
        old = ROOT / 'data/intermediate' / f'Fig4_ensemble_range_{site}.csv'
        assert sha(new) == sha(old), f'ensemble CSV differs for {site}'
        trajectory = pd.read_parquet(ROOT / 'data/intermediate' / f'Fig4_trajectories_{site}.parquet')
        values = trajectory[trajectory.kind.eq('Production NN')][['date', 'trait', 'mean']]
        joined = pd.DataFrame(rows).merge(values, on=['date', 'trait'], suffixes=('_cube', '_plot'), validate='one_to_one')
        assert len(joined) == 452
        difference = np.abs(joined.mean_cube.to_numpy(float) - joined.mean_plot.to_numpy(float))
        assert np.nanmax(difference) < 1e-12
        print(site, 'cube arrays exact; ensemble CSV byte-identical; trajectory max difference', np.nanmax(difference))

if __name__ == '__main__':
    main()
