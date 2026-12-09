"""Collect the OpenAlex panel of Central Asian universities, 2015-2025.

Input:  OpenAlex API (api.openalex.org); answers are cached in .cache/oa/
Output: data/openalex_institutions_central_asia.csv
        data/q1_thresholds_by_field.csv
        data/openalex_panel_2015_2025.csv
OpenAlex changes over time: a rerun overwrites the snapshot of December 7, 2026
used in the paper and gives slightly different counts.
"""
import json, os, time
import numpy as np, pandas as pd, requests

MAIL = 'kpi-study@example.org'          # OpenAlex polite pool; put your own e-mail here
CACHE = '.cache/oa/'; os.makedirs(CACHE, exist_ok=True); os.makedirs('data', exist_ok=True)
S = requests.Session()

def get(endpoint, **params):
    params['mailto'] = MAIL
    for i in range(5):
        r = S.get('https://api.openalex.org/' + endpoint, params=params, timeout=90)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 * (i + 1))
    r.raise_for_status()

# 1. Universities (type = education) in Kazakhstan, Uzbekistan, Kyrgyzstan, Tajikistan, Turkmenistan
rows = []
for cc in ['KZ', 'UZ', 'KG', 'TJ', 'TM']:
    cur = '*'
    while cur:
        j = get('institutions', filter=f'country_code:{cc},type:education', per_page=200, cursor=cur,
                select='id,display_name,country_code,works_count,cited_by_count,ror')
        if not j['results']:
            break
        rows += j['results']; cur = j['meta'].get('next_cursor')
inst = pd.DataFrame(rows)
inst.to_csv('data/openalex_institutions_central_asia.csv', index=False)
sel = inst[inst.works_count >= 300]

# 2. Q1 proxy thresholds: 75th percentile of 2-year mean citedness of active core sources, per field.
#    Page-based paging is limited to 10,000 results, so sources are fetched in citedness slices.
def page_all(flt):
    out, page = [], 1
    while page <= 50:
        j = get('sources', filter=flt, per_page=200, page=page, select='id,summary_stats,topics')
        if not j['results']:
            break
        out += j['results']; page += 1; time.sleep(0.1)
    return out
edges = [0, 0.2, 0.35, 0.5, 1, 1.5, 2, 3, 5, None]
src = []
for lo, hi in zip(edges[:-1], edges[1:]):
    f = f'is_core:true,summary_stats.2yr_mean_citedness:>{lo}'
    if hi is not None:
        f += f',summary_stats.2yr_mean_citedness:<{hi + 1e-9}'
    src += page_all(f)
src = pd.DataFrame([dict(id=s['id'].split('/')[-1], cit=(s.get('summary_stats') or {}).get('2yr_mean_citedness'),
                         field=(s['topics'][0]['field']['id'].split('/')[-1] if s.get('topics') else None)) for s in src])
src = src.drop_duplicates('id').dropna()
src = src[src.cit > 0]                       # active sources only
thr = src.groupby('field').cit.quantile(0.75)
thr.rename('q1_threshold').to_csv('data/q1_thresholds_by_field.csv')

# 3. Yearly indicators per university (articles only, institution incl. sub-units)
METRICS = {'articles': '', 'intl': ',countries_distinct_count:>1',
           'top10': ',citation_normalized_percentile.is_in_top_10_percent:true',
           'oa': ',is_oa:true', 'core': ',primary_location.source.is_core:true', 'funded': ',funders.id:!null'}
out = []
for _, r in sel.iterrows():
    iid = r.id.split('/')[-1]; fn = CACHE + f'{iid}_all.json'
    if os.path.exists(fn):
        rec = json.load(open(fn))
    else:
        b = f'authorships.institutions.lineage:{iid},type:article,publication_year:2015-2025'
        rec = {m: {g['key']: g['count'] for g in get('works', filter=b + x, group_by='publication_year')['group_by']}
               for m, x in METRICS.items()}
        fields = [g['key'].split('/')[-1] for g in
                  get('works', filter=b + ',primary_location.source.is_core:true', group_by='primary_topic.field.id')['group_by']
                  if g['count'] > 0]
        q1 = {}
        for f in fields:
            if f not in thr.index:
                continue
            j = get('works', filter=b + f',primary_topic.field.id:fields/{f},primary_location.source.is_core:true,'
                                        f'primary_location.source.summary_stats.2yr_mean_citedness:>{thr[f]:.3f}',
                    group_by='publication_year')
            for g in j['group_by']:
                q1[g['key']] = q1.get(g['key'], 0) + g['count']
        rec['q1'] = q1
        json.dump(rec, open(fn, 'w'))
    for y in range(2015, 2026):
        out.append(dict(inst_id=iid, name=r.display_name, country=r.country_code, year=y,
                        **{m: rec[m].get(str(y), 0) for m in list(METRICS) + ['q1']}))
pd.DataFrame(out).to_csv('data/openalex_panel_2015_2025.csv', index=False)
