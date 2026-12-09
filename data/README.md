OpenAlex panel of Central Asian universities, collected 7 December 2026 via api.openalex.org
Institutions: type=education, country KZ/UZ/KG/TJ/TM (openalex_institutions_central_asia.csv, 320 rows);
panel covers the 223 with at least 300 works in OpenAlex.
Panel (openalex_panel_2015_2025.csv): one row per university and publication year 2015-2025, works of type 'article'
with an author affiliated to the institution or its sub-units (authorships.institutions.lineage).
Columns: articles = all articles; intl = articles with authors from 2+ countries; top10 = articles in the top 10% of
citation-normalized percentile; oa = open-access articles; core = articles in OpenAlex core sources.
Added columns: funded = articles listing at least one funder (funders.id not null);
q1 = articles in core sources whose 2-year mean citedness exceeds the 75th percentile of active core sources
(2yr mean citedness > 0) in the article's primary field (q1_thresholds_by_field.csv, 28,822 sources). A Q1 proxy, not Scopus/JCR quartiles.

License of the data: OpenAlex data are released under CC0; the derived panel here is released under CC0 as well.

rankings/: hand-made crosswalks from university names in QS World University Rankings: Asia 2027 and
THE World University Rankings 2027 to OpenAlex institution IDs. The ranking scores themselves are not included
(see the main README, "Ranking data").
