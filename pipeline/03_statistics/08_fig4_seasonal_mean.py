"""Recompute Fig. 4 multi-year means from stored production trajectories."""
import numpy as np
import pandas as pd
from config import ROOT, BUILD

TRAITS = ('LMA','CHL','EWT','N')
YEARS = (2022,2023,2024,2025,2026)
GRID = np.arange(1,367)

def seasonal_dates(dates):
    d = pd.DatetimeIndex(pd.to_datetime(dates, utc=True, format='mixed'))
    return pd.to_datetime(dict(year=2000, month=d.month, day=d.day))

def main():
    BUILD.mkdir(exist_ok=True)
    for site in ('Hesse','Castelporziano'):
        frame = pd.read_parquet(ROOT / 'data/intermediate' / f'Fig4_trajectories_{site}.parquet')
        frame['date'] = pd.to_datetime(frame.date, utc=True, format='mixed')
        frame['year'] = frame.date.dt.year
        frame['seasonal_date'] = seasonal_dates(frame.date).to_numpy()
        rows = []
        for trait in TRAITS:
            annual = []
            for year in YEARS:
                f = frame[frame.trait.eq(trait) & frame.kind.eq('Production NN') & frame.year.eq(year)].sort_values('date')
                days = pd.DatetimeIndex(f.seasonal_date).dayofyear.to_numpy()
                values = f['mean'].to_numpy(float)
                series = np.full(366, np.nan)
                for day, value in zip(days, values):
                    if np.isfinite(value):
                        series[int(day)-1] = value
                for i in range(len(f)-1):
                    gap = (f.date.iloc[i+1]-f.date.iloc[i]).total_seconds()/86400
                    if gap <= 16 and np.isfinite(values[i:i+2]).all():
                        use = (GRID >= days[i]) & (GRID <= days[i+1])
                        series[use] = np.interp(GRID[use], days[i:i+2], values[i:i+2])
                annual.append(series)
            a = np.asarray(annual)
            n = np.isfinite(a).sum(0)
            mean = np.divide(np.nansum(a,axis=0), n, out=np.full(366,np.nan), where=n>=2)
            for i,day in enumerate(GRID):
                rows.append(dict(trait=trait,
                                 date=str((pd.Timestamp('2000-01-01')+pd.Timedelta(days=int(day)-1)).date()),
                                 mean=mean[i]))
        calculated = pd.DataFrame(rows)
        source = pd.read_parquet(ROOT / 'data/intermediate' / f'Fig4_multi_year_mean_{site}.parquet')
        joined = calculated.merge(source, on=['trait','date'], suffixes=('_new','_published'),validate='one_to_one')
        assert len(joined) == len(source) == 1464
        delta = np.abs(joined.mean_new.to_numpy(float)-joined.mean_published.to_numpy(float))
        maximum = float(np.nanmax(delta))
        assert np.array_equal(np.isnan(joined.mean_new), np.isnan(joined.mean_published))
        assert maximum < 1e-12
        joined.to_csv(BUILD / f'Fig4_multi_year_mean_{site}_recomputed.csv',index=False)
        print(site, '1464 rows; maximum difference', maximum)

if __name__ == '__main__':
    main()
