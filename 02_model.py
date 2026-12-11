"""Main analysis: descriptives, backtest, KPI effects and scenarios.

Input:  data/openalex_panel_2015_2025.csv
Output: results/table1_descriptives.csv              Table I
        results/backtest_metrics_h{1,2,3}.csv        Table II, Fig. 2
        results/significance_tests.csv               Table II (p rows), ridge vs best baseline and vs ridge without KPIs
        results/backtest_predictions_h2.csv
        results/ridge_coefficients_h2.csv            Fig. 3
        results/shap_importance_h2.csv               Sec. IV-C
        results/ablation_h2.csv                      Sec. IV-C
        results/scenarios_kz_2023_to_2025.csv        Fig. 4(a)
"""
import os, warnings
import numpy as np, pandas as pd, shap
from common import (load_panel, make, fit, backtest, metrics, compare, resample, scen, kz_2023,
                    KPI, FEAT, SC, BASELINES, NOKPI, MIN_ARTICLES)
warnings.filterwarnings('ignore'); os.makedirs('results', exist_ok=True)
N_BOOT = 500

d = load_panel()

# ---------- Table I: university-years with valid shares ----------
v = d[d.articles >= MIN_ARTICLES]
v[['articles', 'core_share', 'q1_share', 'intl_share', 'funded_share', 'oa_share', 'top10_share', 'top10']] \
    .describe().T[['mean', '25%', '50%', '75%']].round(3).to_csv('results/table1_descriptives.csv')
print(f'Table I: {v.inst_id.nunique()} universities, {len(v)} university-years')

# ---------- 1. backtest at horizons of 1 to 3 years (Sec. IV-B) ----------
R, tests = {}, []
for h in [1, 2, 3]:
    R[h] = make(d, h); pr = backtest(R[h], h)
    pr['ridge_noKPI'] = backtest(R[h], h, NOKPI, ('ridge',))['ridge'].values   # same rows, same order
    mt = metrics(pr, cols=BASELINES + ['ridge', 'gbm', 'ridge_noKPI'])
    mt.to_csv(f'results/backtest_metrics_h{h}.csv')
    if h == 2:
        pr.to_csv('results/backtest_predictions_h2.csv', index=False)
    best = mt.loc[BASELINES, 'MAE'].idxmin()           # compare against the strongest baseline at this horizon
    for mdl in ['ridge', 'gbm']:
        tests.append(dict(h=h, **compare(pr, best, mdl)))
    tests.append(dict(h=h, **compare(pr, 'ridge_noKPI', 'ridge')))   # what the KPIs add
    print(f'h={h}: rows={len(R[h])} test cases={len(pr)}'); print(mt.round(4))
pd.DataFrame(tests).to_csv('results/significance_tests.csv', index=False); print(pd.DataFrame(tests).round(4))

# ---------- 2. KPI effects at h = 2 (Sec. IV-C) ----------
tr = R[2]
coef = lambda df: fit('ridge', df)[-1].coef_         # standardized coefficients (per 1 SD)
rng = np.random.default_rng(42)
B = np.array([coef(resample(tr, rng)) for _ in range(N_BOOT)])
pd.DataFrame({'coef': coef(tr), 'lo': np.percentile(B, 2.5, 0), 'hi': np.percentile(B, 97.5, 0)}, index=FEAT) \
    .to_csv('results/ridge_coefficients_h2.csv')
sv = shap.TreeExplainer(fit('gbm', tr)).shap_values(tr[FEAT])
pd.Series(np.abs(sv).mean(0), index=FEAT).sort_values(ascending=False).rename('mean_abs_shap') \
    .to_csv('results/shap_importance_h2.csv')
base_mae = metrics(backtest(tr, 2, models=('ridge',)), cols=('ridge',)).loc['ridge', 'MAE']
abl = {k: metrics(backtest(tr, 2, [f for f in FEAT if f != k], ('ridge',)), cols=('ridge',)).loc['ridge', 'MAE'] - base_mae
       for k in KPI}
pd.Series(abl).sort_values(ascending=False).rename('mae_increase').to_csv('results/ablation_h2.csv')

# ---------- 3. scenarios for Kazakh universities: KPIs of 2023 -> top-10% share in 2025 (Sec. IV-D) ----------
bx = kz_2023(d, 'top10_share')
def effects(m):
    """Article-weighted mean change in the predicted share under each scenario."""
    p0 = m.predict(bx[FEAT])
    return p0, {s: np.average(m.predict(scen(bx, s)[FEAT]) - p0, weights=bx.articles) for s in SC}
rng = np.random.default_rng(7); draws = {s: [] for s in SC}
for _ in range(N_BOOT):                                # Monte Carlo over resampled universities
    _, e = effects(fit('ridge', resample(tr, rng)))
    for s in SC: draws[s].append(e[s])
p0, e = effects(fit('ridge', tr))
out = pd.DataFrame({s: dict(effect_pp=100 * e[s], lo_pp=100 * np.percentile(draws[s], 2.5),
                            hi_pp=100 * np.percentile(draws[s], 97.5)) for s in SC}).T
out['baseline_top10_pp'] = 100 * np.average(p0, weights=bx.articles)
out.to_csv('results/scenarios_kz_2023_to_2025.csv'); print(out.round(2))
