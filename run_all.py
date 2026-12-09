"""Reproduce all results of the paper from the saved OpenAlex snapshot.

Runs 02 to 05 in order. 01_collect_openalex.py is not run: it queries the live
OpenAlex API, which changes over time. 05_validation.py is skipped when the
ranking scores are absent (README, "Ranking data").
"""
import os, subprocess, sys, time
env = {**os.environ, 'PYTHONPATH': os.path.dirname(os.path.abspath(__file__))}   # so scripts find common.py
for s in ['02_model.py', '03_robustness.py', '04_figures.py', '05_validation.py']:
    t = time.time(); print(f'==> {s}', flush=True)
    r = subprocess.run([sys.executable, s], env=env)
    if r.returncode and s != '05_validation.py':
        sys.exit(f'{s} failed')
    print(f'    {time.time() - t:.0f} s', flush=True)
