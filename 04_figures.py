"""Figures 1 to 4 of the paper.

Drawn at the IEEE column width (3.2 in) with a Times-compatible font and no
titles inside the figures; captions are in the paper.

Input:  data/openalex_panel_2015_2025.csv
        results/backtest_metrics_h{1,2,3}.csv
        results/ridge_coefficients_h2.csv
        results/scenarios_kz_2023_to_2025.csv
        results/robust_count_scenarios_kz.csv
        results/scenarios_kz_implied_count.csv
Output: figures/fig1_output_core.png
        figures/fig2_backtest.png
        figures/fig3_kpi_effects.png
        figures/fig4_scenarios.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'legend.frameon': False, 'mathtext.fontset': 'stix'})
W = 3.2
C = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'verm': '#D55E00', 'sky': '#56B4E9', 'grey': '#7F7F7F'}
R = 'results/'

def fig1_output_core():
    p = pd.read_csv('data/openalex_panel_2015_2025.csv'); p = p[p.country != 'TM']
    g = p.groupby(['country', 'year'])[['articles', 'core']].sum(); g['cs'] = 100 * g.core / g.articles
    sty = {'KZ': ('Kazakhstan', C['blue'], '-', 'o'), 'UZ': ('Uzbekistan', C['verm'], '--', 's'),
           'KG': ('Kyrgyzstan', C['green'], '-.', '^'), 'TJ': ('Tajikistan', C['orange'], ':', 'D')}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.1), layout='constrained')
    for c, (lab, col, ls, mk) in sty.items():
        s = g.loc[c]
        a1.plot(s.index, s.articles, color=col, ls=ls, marker=mk, ms=2.5, lw=1, label=lab)
        a2.plot(s.index, s.cs, color=col, ls=ls, marker=mk, ms=2.5, lw=1)
    a1.set_yscale('log'); a1.set_ylabel('Articles per year'); a2.set_ylabel('Share in core journals (%)'); a2.set_ylim(0, 55)
    for a, t in ((a1, '(a)'), (a2, '(b)')):
        a.set_xticks([2015, 2020, 2025]); a.set_xlabel('Year'); a.set_title(t, loc='left', fontsize=8)
    fig.legend(*a1.get_legend_handles_labels(), loc='outside lower center', ncol=2, handlelength=2.2, columnspacing=1.2)
    return fig

def fig2_backtest():
    m = {h: pd.read_csv(R + f'backtest_metrics_h{h}.csv', index_col=0) for h in (1, 2, 3)}
    sty = {'b_trend': ('Linear trend', C['grey'], '--', 'v', 0), 'b_persist': ('Persistence', C['sky'], '--', 's', 0),
           'b_mean': ('Past mean', C['orange'], '--', 'D', 0), 'ridge_noKPI': ('Ridge without KPIs', C['verm'], '--', 'x', 0),
           'gbm': ('LightGBM', C['green'], '-', '^', 0), 'ridge': ('Ridge (KPIs)', C['blue'], '-', 'o', 0)}
    fig, ax = plt.subplots(figsize=(W, 2.1), layout='constrained')
    ends = {}
    for k, (lab, col, ls, mk, _) in sty.items():
        y = [100 * m[h].loc[k, 'MAE'] for h in (1, 2, 3)]
        ax.plot([1, 2, 3], y, color=col, ls=ls, marker=mk, ms=3.5, lw=1.6 if k == 'ridge' else 1)
        ends[k] = y[-1]
    pos, gap = {}, 0.27                                  # spread the end labels so that none overlap
    for k in sorted(ends, key=ends.get):
        pos[k] = max(ends[k], max(pos.values(), default=-9) + gap)
    for k, (lab, col, *_ ) in sty.items():
        ax.text(3.08, pos[k], lab, va='center', fontsize=8, color=col)
    ax.set_xticks([1, 2, 3]); ax.set_xlim(0.85, 4.0)
    ax.set_xlabel('Forecast horizon (years)'); ax.set_ylabel('Mean absolute error\n(percentage points)')
    return fig

def fig3_kpi_effects():
    co = pd.read_csv(R + 'ridge_coefficients_h2.csv', index_col=0)
    names = {'top10_lag': 'Current top-10% share', 'core_share': 'Core-journal share', 'funded_share': 'Funded share',
             'q1_share': 'Q1 share (proxy)', 'growth': 'Output growth', 'intl_share': 'International coauthorship',
             'oa_share': 'Open-access share', 'log_art': 'Output volume (log)'}
    co = co.loc[list(names)][::-1]; yy = np.arange(len(co)); sig = (co.lo > 0) | (co.hi < 0)
    fig, ax = plt.subplots(figsize=(W, 2.2), layout='constrained')
    ax.axvline(0, color='#555555', lw=0.7)
    ax.errorbar(100 * co.coef, yy, xerr=[100 * (co.coef - co.lo), 100 * (co.hi - co.coef)], fmt='none', ecolor='#777777', elinewidth=1, capsize=2)
    ax.scatter(100 * co.coef, yy, c=[C['blue'] if s else 'white' for s in sig], edgecolors=C['blue'], s=20, zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels([names[i] for i in co.index])
    ax.set_xlabel('Effect on top-10% share two years later\n(percentage points per standard deviation)')
    return fig

def fig4_scenarios():
    a = pd.read_csv(R + 'scenarios_kz_2023_to_2025.csv', index_col=0)
    b = pd.read_csv(R + 'robust_count_scenarios_kz.csv', index_col=0)
    c = pd.read_csv(R + 'scenarios_kz_implied_count.csv', index_col=0)
    sl = {'S1 core +10 pp': 'S1 Core-journal share', 'S2 Q1 +10 pp': 'S2 Q1 share', 'S3 funded +10 pp': 'S3 Funded share',
          'S4 intl +10 pp': 'S4 International\ncoauthorship', 'S5 volume +50% in local journals': 'S5 Output +50%,\ndomestic journals',
          'S6 core +10 pp & funded +10 pp': 'S6 S1 + S3'}
    order = list(sl)[::-1]; a, b, c = a.loc[order], b.loc[order], c.loc[order]; yy = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True, layout='constrained')
    def bars(ax, e, lo, hi, y, hgt, col_pos, col_neg, label=None):
        ax.barh(y, e, color=[col_neg if v < 0 else col_pos for v in e], hatch=['////' if v < 0 else None for v in e],
                edgecolor='white', lw=0, height=hgt, alpha=0.9, label=label)
        ax.errorbar(e, y, xerr=[e - lo, hi - e], fmt='none', ecolor='#333333', elinewidth=0.8, capsize=1.5)
    # (a) share model; (b) count model and the count implied by the share model (share x articles);
    # the share model is light blue in both panels, the count model dark blue
    bars(ax1, a.effect_pp, a.lo_pp, a.hi_pp, yy, 0.55, C['sky'], C['verm'])          # one colour per model
    bars(ax2, b.effect_pct, b.lo_pct, b.hi_pct, yy + 0.19, 0.36, C['blue'], C['verm'], 'Count model')
    bars(ax2, c.effect_pct, c.lo_pct, c.hi_pct, yy - 0.19, 0.36, C['sky'], C['verm'], 'Share model')
    for ax, xl, t in [(ax1, 'Top-10% share\n(percentage points)', '(a)'), (ax2, 'Top-10% count\n(%)', '(b)')]:
        ax.axvline(0, color='#555555', lw=0.7); ax.set_xlabel(xl); ax.set_title(t, loc='left', fontsize=8)
    ax1.set_yticks(yy); ax1.set_yticklabels([sl[i] for i in order])
    fig.legend(*ax2.get_legend_handles_labels(), loc='outside lower center', ncol=2, handlelength=1.5, columnspacing=1.2)
    return fig

FIGS = {'fig1_output_core.png': fig1_output_core, 'fig2_backtest.png': fig2_backtest,
        'fig3_kpi_effects.png': fig3_kpi_effects, 'fig4_scenarios.png': fig4_scenarios}

if __name__ == '__main__':
    import os; os.makedirs('figures', exist_ok=True)
    for fn, f in FIGS.items():
        fig = f()
        for _ in range(4):                               # shrink until the saved (tight) width fits the 3.2 in column
            fig.canvas.draw(); bw = fig.get_tightbbox().width / 1 + 0.2    # + pad_inches on both sides (0.1 each)
            if bw <= W + 0.005: break
            w, h = fig.get_size_inches(); fig.set_size_inches(w - (bw - W) - 0.01, h)
        fig.savefig('figures/' + fn); plt.close(fig)
