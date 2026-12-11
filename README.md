# kpi-forecast-central-asia

Code and data for the paper

> K. Aitzhanov and Zh. Basheyeva, "Forecasting the Effect of Research KPIs on University Research Performance: Evidence From Central Asia," submitted to the 2027 IEEE 4th International Student Conference on Digital Generation (IEEE DG 2027), Astana, Kazakhstan.

The study builds an open panel of 93 universities from Kazakhstan, Uzbekistan, Kyrgyzstan, and Tajikistan (2015 to 2025) from OpenAlex, forecasts each university's share and number of articles in the world top 10% by citations one to three years ahead from its research KPIs, and compares KPI scenarios with Monte Carlo uncertainty.

## Quick start

Tested with Python 3.13. Run every script from the repository root: all paths are relative to it.

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` reproduces every number, table, and figure of the paper from the saved OpenAlex snapshot in `data/` in about three minutes. All random draws use fixed seeds, so a rerun gives identical results.

## Where each result comes from

| Paper | Script | Output |
|---|---|---|
| Table I | `02_model.py` | `results/table1_descriptives.csv` |
| Table II, Fig. 2 | `02_model.py` | `results/backtest_metrics_h{1,2,3}.csv`, `results/significance_tests.csv` |
| Fig. 3, Sec. IV-C | `02_model.py` | `results/ridge_coefficients_h2.csv`, `results/shap_importance_h2.csv`, `results/ablation_h2.csv` |
| Fig. 4(a), Sec. IV-D | `02_model.py` | `results/scenarios_kz_2023_to_2025.csv` |
| Fig. 4(b), Sec. IV-D | `03_robustness.py` | `results/robust_count_scenarios_kz.csv` (count model), `results/scenarios_kz_implied_count.csv` (share model × articles) |
| Sec. IV-E, count outcome | `03_robustness.py` | `results/robust_count_backtest_h2.csv`, `results/robust_count_tests_h2.csv`, `results/robust_count_coefficients_h2.csv` |
| Sec. IV-E, without Nazarbayev University | `03_robustness.py` | `results/robust_noNU_*.csv` |
| Sec. IV-E, QS and THE | `05_validation.py` | `results/validation_correlations.csv` |
| Fig. 1 to Fig. 4 | `04_figures.py` | `figures/fig*.png` |

## Files

| File | What it does |
|---|---|
| `01_collect_openalex.py` | Collects the panel from the OpenAlex API (not run by `run_all.py`, see below) |
| `common.py` | Sample definition, KPIs, models, rolling-origin backtest, and scenarios shared by all scripts |
| `02_model.py` | Descriptives, backtest at 1 to 3 years (including the same ridge without KPIs), KPI effects, scenarios |
| `03_robustness.py` | Count outcome, refit without Nazarbayev University, and the count implied by the share model |
| `04_figures.py` | Figures at IEEE column width |
| `05_validation.py` | Rank correlations with QS and THE indicator scores |
| `run_all.py` | Runs 02 to 05 in order (03 and 04 need the results of 02) |

## Data

`data/` holds the OpenAlex snapshot collected on December 7, 2026 (see `data/README.md` for every column). OpenAlex is updated continuously, so rerunning `01_collect_openalex.py` gives slightly different counts; the paper's results come from the saved snapshot. To collect afresh, put your e-mail address in `MAIL` at the top of `01_collect_openalex.py` (OpenAlex polite pool).

### Ranking data

The QS and THE indicator scores are not redistributed. `data/rankings/*_crosswalk.csv` maps each university name in the two rankings to its OpenAlex ID. To run `05_validation.py`, save the published scores (accessed December 8, 2026) as

- `data/rankings/qs_asia_2027_scores.csv` with columns `name, ar, irn, cpp, ppf, overall, rank_num` from [QS World University Rankings: Asia 2027, Central Asia](https://www.topuniversities.com/asia-university-rankings/central-asia). `rank_num` is the rank as a number; for a banded rank, enter the first position of the band (801 for 801-850). QS publishes `overall` only for individually ranked universities, so leave it empty for banded ones;
- `data/rankings/the_wur_2027_scores.csv` with columns `name, teaching, res_env, res_quality, industry, intl` from [THE World University Rankings 2027](https://www.timeshighereducation.com/world-university-rankings/latest/world-ranking).

Names must match the crosswalk. `run_all.py` skips this step when the files are absent.

## License

Code: MIT (see `LICENSE`). Data in `data/`: CC0, as is OpenAlex.

## Citation

See `CITATION.cff`, or use the DOI of the archived release on Zenodo.
