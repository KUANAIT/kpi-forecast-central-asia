"""External validation against QS and THE indicator scores (Sec. IV-E).

Names were matched to OpenAlex by hand (data/rankings/*_crosswalk.csv).
The ranking scores are not redistributed; see README, "Ranking data".

Input:  data/openalex_panel_2015_2025.csv
        data/rankings/qs_asia_2027_scores.csv     supplied by the user
        data/rankings/the_wur_2027_scores.csv     supplied by the user
        data/rankings/qs_asia_2027_crosswalk.csv
        data/rankings/the_wur_2027_crosswalk.csv
Output: results/validation_correlations.csv
"""
import os, sys
import pandas as pd
from scipy.stats import spearmanr
from common import load_panel

RK = 'data/rankings/'
need = [RK + 'qs_asia_2027_scores.csv', RK + 'the_wur_2027_scores.csv']
if not all(os.path.exists(f) for f in need):
    sys.exit('Ranking scores not found; see the docstring of this script and README, "Ranking data".')

d = load_panel()
sample = set(d.inst_id)
p = pd.read_csv('data/openalex_panel_2015_2025.csv')
w = p[p.year.between(2021, 2024)].groupby('inst_id')[['top10', 'articles', 'core']].sum()   # pooled 2021-2024
w['top10_share'] = w.top10 / w.articles; w['core_share'] = w.core / w.articles

rows = []
def corr(src, df, col):
    x = df[[col, 'top10_share']].apply(pd.to_numeric, errors='coerce').dropna()
    r = spearmanr(x[col], x.top10_share)
    rows.append(dict(ranking=src, indicator=col, n=len(x), rho=r.statistic, p=r.pvalue))

def matched(scores, crosswalk):
    s = pd.read_csv(RK + scores).merge(pd.read_csv(RK + crosswalk), on='name')
    return s.merge(w, left_on='inst_id', right_index=True).query('inst_id in @sample')

qs = matched('qs_asia_2027_scores.csv', 'qs_asia_2027_crosswalk.csv')
for c in ['cpp', 'overall', 'rank_num', 'ar', 'irn', 'ppf']:
    corr('QS Asia 2027', qs, c)
th = matched('the_wur_2027_scores.csv', 'the_wur_2027_crosswalk.csv')
for c in ['res_env', 'res_quality', 'teaching', 'industry', 'intl']:
    corr('THE WUR 2027', th, c)
out = pd.DataFrame(rows); out.to_csv('results/validation_correlations.csv', index=False)
print(f'listed in the forecasting sample: QS {len(qs)}, THE {len(th)}')
print(out.round(3).to_string(index=False))
print(th.groupby('country')[['res_quality', 'core_share']].median())
