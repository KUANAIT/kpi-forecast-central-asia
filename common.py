"""Shared sample definition, indicators, models and scenarios.

Imported by 02_model.py, 03_robustness.py and 05_validation.py, so that every
script uses the same sample and model. Section numbers refer to the paper.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import statsmodels.api as sm
from scipy.stats import wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PANEL = 'data/openalex_panel_2015_2025.csv'
LAST_OUTCOME_YEAR = 2024      # citations to 2025 articles are still accruing (Sec. III-C)
TEST_YEARS = range(2020, 2025)
MIN_ARTICLES = 10             # shares from fewer articles are too noisy and set to NaN
SHARES = ['core_share', 'q1_share', 'intl_share', 'funded_share', 'oa_share', 'top10_share']
KPI = ['log_art', 'growth', 'core_share', 'q1_share', 'intl_share', 'funded_share', 'oa_share']
FEAT = KPI + ['top10_lag', 'cty_UZ', 'cty_KG', 'cty_TJ']   # Kazakhstan is the reference country
BASELINES = ['b_persist', 'b_mean', 'b_trend']
NOKPI = ['top10_lag', 'cty_UZ', 'cty_KG', 'cty_TJ']   # the same ridge without KPIs: tests what the KPIs add (RQ2)


def load_panel(path=PANEL):
    """Forecasting sample (Sec. III-A): universities with >= 10 core-journal articles in >= 5 of the 11 years.

    Returns one row per university and year with the KPIs of Table I.
    """
    p = pd.read_csv(path)
    ok = p.groupby('inst_id').core.apply(lambda s: (s >= 10).sum())
    d = p[p.inst_id.isin(ok[ok >= 5].index)].copy()
    d = d.assign(log_art=np.log1p(d.articles), core_share=d.core / d.articles,
                 q1_share=d.q1 / d.core.clip(lower=1),   # Q1 proxy is a share of core articles, not of all articles
                 intl_share=d.intl / d.articles, funded_share=d.funded / d.articles, oa_share=d.oa / d.articles,
                 top10_share=d.top10 / d.articles).replace([np.inf], np.nan)
    d.loc[d.articles < MIN_ARTICLES, SHARES] = np.nan
    d = d.sort_values(['inst_id', 'year']).reset_index(drop=True)
    d['growth'] = d.groupby('inst_id').log_art.diff()   # output growth: annual change in log articles
    return d


def _add_country(r):
    for c in ['UZ', 'KG', 'TJ']:
        r[f'cty_{c}'] = (r.country == c).astype(int)
    r['growth'] = r.growth.fillna(0)                     # first year of a university has no growth
    return r


def _trend(hist, t, h):
    """Linear extrapolation of the last four observed values to t + h (baseline 'linear trend')."""
    tail = hist.iloc[-4:]
    return np.polyval(np.polyfit(tail.index, tail.values, 1), t + h) if len(tail) >= 3 else tail.iloc[-1]


def make(d, h):
    """Share outcome: one row per university and origin year t, KPIs at t and top-10% share at t + h."""
    rows = []
    for iid, g in d.groupby('inst_id'):
        g = g.set_index('year')
        for t in g.index:
            if t + h not in g.index or t + h > LAST_OUTCOME_YEAR:
                continue
            x = g.loc[t]; y = g.loc[t + h, 'top10_share']
            if pd.isna(y) or x[['core_share', 'top10_share']].isna().any():
                continue
            hist = g.loc[:t, 'top10_share'].dropna()
            rows.append(dict(inst_id=iid, country=x.country, origin=t, target_year=t + h, y=y,
                             w=g.loc[t + h, 'articles'], top10_lag=x.top10_share, b_persist=x.top10_share,
                             b_mean=hist.mean(), b_trend=float(np.clip(_trend(hist, t, h), 0, 1)),
                             **{k: x[k] for k in KPI}))
    return _add_country(pd.DataFrame(rows))


def make_count(d, h):
    """Count outcome (Sec. III-F): log(1 + number of top-10% articles) at t + h."""
    d = d.assign(log_top10=np.log1p(d.top10))
    rows = []
    for iid, g in d.groupby('inst_id'):
        g = g.set_index('year')
        for t in g.index:
            if (t + h not in g.index or t + h > LAST_OUTCOME_YEAR or g.loc[t, 'articles'] < MIN_ARTICLES
                    or pd.isna(g.loc[t, 'core_share'])):
                continue
            x = g.loc[t]; hist = g.loc[:t, 'log_top10']
            rows.append(dict(inst_id=iid, country=x.country, origin=t, target_year=t + h, y=g.loc[t + h, 'log_top10'],
                             w=g.loc[t + h, 'articles'], top10_lag=x.log_top10, b_persist=x.log_top10,
                             b_mean=hist.mean(), b_trend=float(max(_trend(hist, t, h), 0)),
                             **{k: x[k] for k in KPI}))
    return _add_country(pd.DataFrame(rows))


def ridge():
    """Ridge regression on standardized predictors; penalty chosen by internal cross-validation."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def gbm():
    """LightGBM with fixed hyperparameters (not tuned), used as a non-linear alternative."""
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)


def fit(name, df, feats=FEAT):
    """Fit 'ridge' or 'gbm' with weights sqrt(articles): damps shares from small universities
    without letting the largest ones dominate (Sec. III-C)."""
    m = ridge() if name == 'ridge' else gbm()
    w = np.sqrt(df.w)
    m.fit(df[feats], df.y, **({'ridgecv__sample_weight': w} if name == 'ridge' else {'sample_weight': w}))
    return m


def backtest(r, h, feats=FEAT, models=('ridge', 'gbm'), clip=(0, 1)):
    """Rolling-origin backtest (Sec. III-D): for outcome year T, train only on rows whose outcome
    was known at the forecast origin T - h, then predict all universities for T."""
    out = []
    for T in TEST_YEARS:
        tr = r[r.target_year <= T - h]; te = r[r.target_year == T].copy()
        if len(tr) < 50 or te.empty:
            continue
        for name in models:
            te[name] = np.clip(fit(name, tr, feats).predict(te[feats]), *clip)
        out.append(te)
    return pd.concat(out)


def metrics(pr, cols=('b_persist', 'b_mean', 'b_trend', 'ridge', 'gbm')):
    """MAE, RMSE, R² and article-weighted MAE over all test cases."""
    res = {}
    for c in cols:
        e = pr[c] - pr.y
        res[c] = dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
                      R2=1 - np.sum(e ** 2) / np.sum((pr.y - pr.y.mean()) ** 2), wMAE=np.average(np.abs(e), weights=pr.w))
    return pd.DataFrame(res).T


def compare(pr, base, model):
    """Model vs baseline on the absolute-error differential: Wilcoxon signed-rank test, and the mean
    differential with standard errors clustered by university (forecasts for one university are not independent)."""
    dl = np.abs(pr[base] - pr.y) - np.abs(pr[model] - pr.y)          # > 0: model more accurate
    o = sm.OLS(dl.values, np.ones(len(dl))).fit(cov_type='cluster',
                                                cov_kwds={'groups': pr.inst_id.astype('category').cat.codes})
    return dict(baseline=base, model=model, gain=dl.mean(), t=o.tvalues[0], p_cluster=o.pvalues[0],
                p_wilcoxon=wilcoxon(dl).pvalue)


def resample(r, rng):
    """Universities drawn with replacement (cluster bootstrap): keeps each university's years together."""
    ids = r.inst_id.unique()
    return pd.concat([r[r.inst_id == i] for i in rng.choice(ids, len(ids))])


# ---------- scenarios (Sec. III-E) ----------
SC = ['S1 core +10 pp', 'S2 Q1 +10 pp', 'S3 funded +10 pp', 'S4 intl +10 pp', 'S5 volume +50% in local journals',
      'S6 core +10 pp & funded +10 pp']


def scen(x, s):
    """Apply scenario s to KPI rows x; all other KPIs stay at their observed values."""
    x = x.copy(); add = lambda c: x[c].add(.10).clip(0, 1)
    if s == 'S1 core +10 pp': x.core_share = add('core_share')
    if s == 'S2 Q1 +10 pp': x.q1_share = add('q1_share')
    if s == 'S3 funded +10 pp': x.funded_share = add('funded_share')
    if s == 'S4 intl +10 pp': x.intl_share = add('intl_share')
    if s == 'S5 volume +50% in local journals':
        # New articles are non-core, domestic and unfunded, so these shares are diluted.
        # The Q1 share is a share of core articles and therefore unchanged.
        for c in ['core_share', 'intl_share', 'funded_share']:
            x[c] = x[c] / 1.5
        x.log_art = np.log1p(x.articles * 1.5); x.growth = x.growth + np.log(1.5)
    if s == 'S6 core +10 pp & funded +10 pp': x.core_share = add('core_share'); x.funded_share = add('funded_share')
    return x


def kz_2023(d, lag_col):
    """Kazakh universities in 2023, the starting point of the scenarios (outcome year 2025)."""
    bx = d[(d.year == 2023) & (d.country == 'KZ') & d.core_share.notna()].copy()
    return bx.assign(top10_lag=bx[lag_col], growth=bx.growth.fillna(0), cty_UZ=0, cty_KG=0, cty_TJ=0)
