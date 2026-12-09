"""Robustness checks (Sec. IV-F).

(1) Outcome as the number of top-10% articles, log(1 + count), instead of
    their share, so that the volume scenario is not driven by the denominator.
(2) Share model refitted without Nazarbayev University, the most
    research-intensive university in the sample.

Input:  data/openalex_panel_2015_2025.csv
Output: results/robust_count_backtest_h2.csv
        results/robust_count_coefficients_h2.csv
        results/robust_count_scenarios_kz.csv        Fig. 4(b)
        results/robust_noNU_backtest_h2.csv
        results/robust_noNU_coefficients_h2.csv
"""
import warnings
import numpy as np, pandas as pd
from common import (load_panel, make, make_count, fit, backtest, metrics, compare, resample, scen, kz_2023,
                    FEAT, SC, BASELINES)
warnings.filterwarnings('ignore')
N_BOOT = 500
NU = 'I60559429'          # OpenAlex ID of Nazarbayev University

d = load_panel()

# ---------- (1) count outcome ----------
rc = make_count(d, 2)
prc = backtest(rc, 2, models=('ridge',), clip=(0, np.inf))
mc = metrics(prc, cols=BASELINES + ['ridge']); mc.to_csv('results/robust_count_backtest_h2.csv')
print('count outcome, h=2'); print(mc.round(4)); print(compare(prc, mc.loc[BASELINES, 'MAE'].idxmin(), 'ridge'))

coef = lambda df: fit('ridge', df)[-1].coef_
rng = np.random.default_rng(42)
B = np.array([coef(resample(rc, rng)) for _ in range(N_BOOT)])
cc = pd.DataFrame({'coef': coef(rc), 'lo': np.percentile(B, 2.5, 0), 'hi': np.percentile(B, 97.5, 0)}, index=FEAT)
cc.to_csv('results/robust_count_coefficients_h2.csv'); print(cc.round(4))

bxc = kz_2023(d.assign(log_top10=np.log1p(d.top10)), 'log_top10')
def eff(m):
    """Change in the total predicted number of top-10% articles, in percent."""
    n0 = np.expm1(np.maximum(m.predict(bxc[FEAT]), 0)).sum()
    return {s: 100 * (np.expm1(np.maximum(m.predict(scen(bxc, s)[FEAT]), 0)).sum() / n0 - 1) for s in SC}
rng = np.random.default_rng(7); draws = {s: [] for s in SC}
for _ in range(N_BOOT):
    e = eff(fit('ridge', resample(rc, rng)))
    for s in SC: draws[s].append(e[s])
e = eff(fit('ridge', rc))
sc_c = pd.DataFrame({s: dict(effect_pct=e[s], lo_pct=np.percentile(draws[s], 2.5), hi_pct=np.percentile(draws[s], 97.5))
                     for s in SC}).T
sc_c.to_csv('results/robust_count_scenarios_kz.csv'); print(sc_c.round(2))

# ---------- (2) share model without Nazarbayev University ----------
r2 = make(d[d.inst_id != NU], 2); pr2 = backtest(r2, 2); m2 = metrics(pr2)
m2.to_csv('results/robust_noNU_backtest_h2.csv')
print('share outcome without NU, h=2'); print(m2.round(4)); print(compare(pr2, 'b_mean', 'ridge'))
cn = pd.Series(fit('ridge', r2)[-1].coef_, index=FEAT)
cn.rename('coef').to_csv('results/robust_noNU_coefficients_h2.csv'); print(cn.round(4))
