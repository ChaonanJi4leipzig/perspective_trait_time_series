# Satellite plant trait perspective: analysis and figure code

This repository accompanies a perspective study of plant traits estimated from satellite observations across sites and seasons. It contains the analysis and figure code that turns supplied model outputs into the quantitative figures, table, and reported numbers of the submitted manuscript. Journal: [journal placeholder]. DOI: [DOI placeholder].

The repository does not contain training or inference code, model weights, or data. These are not released here. The modelling workflow is described in the paper's Methods.

## Scope and inputs

Set `PERSPECTIVE_DATA_ROOT` to a directory containing the input layout below. Files are listed by name and required fields; their values are not included. `data/intermediate` is the input directory for the plotting tables. The `text` and `cp2` directories contain supplied summary files for reported text numbers.

| Output | Script | Expected input files and schema |
| --- | --- | --- |
| Fig. 1 | `pipeline/04_figures/fig1.py` | `pipeline/04_figures/enmap_band_characteristics.csv` (`center_nm`, `fwhm_nm`); `spruce/splib07a_Blue_Spruce_DW92-5_needles_BECKa_AREF/splib07a_Blue_Spruce_DW92-5_needles_BECKa_AREF.txt` (reflectance) and `spruce/splib07a_Blue_Spruce_DW92-5_needles_BECKa_AREF/splib07a_Wavelengths_BECK_Beckman_0.2-3.0_microns.txt` (wavelength) |
| Fig. 3 | `pipeline/03_statistics/01_fig3_totals.py`, `03_fig3a_from_predictions.py`, `05_fig3b_budget_from_predictions.py`; `pipeline/04_figures/fig_fig3.py` | `data/predictions/formal_temporal_with_pixel_baselines.parquet` (`site_id`, `target_event_id`, `sample_id`, `ref__*`, `NN_*`, `pixel_mean__*`, `pixel_season__*`); `spatial_reference.parquet` (`sample_id`, `reference__*`); `spatial_panel_predictions.parquet` (`seed`, `sample_id`, trait columns); `data/intermediate/Fig3a_metrics.parquet`, `Fig3a_pixel_baselines.parquet`, `Fig3b_budget.parquet`, `Fig3b_bootstrap_*.parquet` (trait, model, metric, variance shares, draws) |
| Fig. 4 | `pipeline/03_statistics/04_fig4_from_cubes.py`, `08_fig4_seasonal_mean.py`; `pipeline/04_figures/fig_fig4.py` | `data/production/{Hesse,Castelporziano}/trait_cube.npz` (dates, mean, per_seed, masks); `data/intermediate/Fig4_cube_*.npz` (data, dates, trait names); `Fig4_trajectories_*.parquet` (date, trait, kind, mean); `Fig4_ensemble_range_*.csv` (date, trait, mean, seed_min, seed_max); `Fig4_multi_year_mean_*.parquet` (date, trait, mean) |
| Supplementary Fig. 1 | `pipeline/03_statistics/07_si1_event_rows.py`, `09_si1_inventory_counts.py`; `pipeline/04_figures/fig_si1.py` | `data/intermediate/SI1_development_events.parquet`, `SI1_S2_observations.parquet`, `SI1_pc_fill_dates.parquet`, `SI1_site_classes_filled.parquet`; `data/fold0/SI1_fold0_events.parquet` (site, date, role, class, validity); `data/models/production/bundle/fold_assignment_v3.parquet` (event_id, site_id, date, new_role) |
| Supplementary Fig. 2 | `pipeline/04_figures/fig_si2.py` | No input file; the schematic is drawn in code. |
| Supplementary Fig. 3 | `pipeline/03_statistics/02_fold0_metrics.py`; `pipeline/04_figures/fig_si3.py` | `data/fold0/source_chain/per_sample_predictions.parquet` (reference, predictions, site, event, primary); `metrics.parquet` (scores); `data/fold0/SI3_fold0_metrics.parquet` (trait, model, metric, statistic, population, estimate) |
| Supplementary Fig. 4 | `pipeline/03_statistics/06_si4_scene_maps.py`; `pipeline/04_figures/fig_si4.py` | `data/predictions/scene_maps/{Hesse,Castelporziano}.npz`, `data/intermediate/SI3_maps_*.npz` (reference, prediction, mask, event) |
| Supplementary Table 1 | `pipeline/05_tables/table_s1.py` | `fold_assignment_v3.parquet` as above; `data/models/production/training/rows.parquet`, `data/models/development_bundle/anchors.parquet` (rows); temporal and spatial prediction tables (site, event); fold-0 prediction rows |
| Reported text numbers | `pipeline/05_tables/numbers_for_text.py` | `text/{Fig3a_metrics,Fig3a_pixel_baselines,Fig3b_budget,SI3_variance_compression}.csv`, `text/render_receipt.json`; `cp2/seasonal_medians.csv`, `cp2/SI1_counts_receipt.json`; `data/fold0/source_chain/metrics.csv`, `data/fold0/numbers_for_text_additions.csv` (quantity, site/trait, value, unit, n, CI bounds, source path, note) |

The text-number inputs use these fields: `Fig3a_metrics` (trait, scope, model, metric, mean, n); `Fig3a_pixel_baselines` (trait, model, n_full, n_defined, coverage, r2, nrmse_P95_P05); `Fig3b_budget` (trait, level, recovered, recovered_low, recovered_high, n_pixels); `SI3_variance_compression` (site, trait, event_id, n_pixels, qq_slope, SD_ratio); `seasonal_medians` (site, trait, season, median, unit, n). The two JSON receipts supply named counts.

Fig. 2 has no script. Input files are stored outputs or tables; this package does not create them from satellite observations or models.

## Run

Install `requirements.txt`, supply the input layout, then run:

```bash
export PERSPECTIVE_DATA_ROOT=./supplied-inputs
export PERSPECTIVE_OUTPUT_DIR=./output
python run_all.py
```

The scripts render the figures as PDF and PNG at 600 dpi. Shared journal figures export at 183 mm width with 1 mm padding and Arial typography; Fig. 1 also exports SVG. The exact visual match depends on the available Arial font and plotting library versions. Outputs are written only under `PERSPECTIVE_OUTPUT_DIR`.
