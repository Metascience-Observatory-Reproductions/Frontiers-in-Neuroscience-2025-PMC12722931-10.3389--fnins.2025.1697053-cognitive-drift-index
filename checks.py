"""Consistency checks on the data sheet that need no random-number generator."""
import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(next(HERE.glob('*-cognitive-drift-index.csv')), encoding='utf-8')))
COLS = ['CDI', 'EB', 'TC', 'SS']
A = {c: np.array([float(r[c]) for r in rows]) for c in COLS}
path = np.array([r['path'] for r in rows])
content = np.array([r['content'] for r in rows])
PATHS = [('Pure_Recommendation', 'Pure recommendation'), ('Semi_Recommendation', 'Semi-recommendation'),
         ('Active_Search', 'Active search')]

print('1. Structure of the sheet')
print(f'   rows = {len(rows)}; columns = {list(rows[0])}; no round, iteration, user or video column')
for p, _ in PATHS:
    ids = [int(r['id']) for r in rows if r['path'] == p]
    print(f'   {p}: ids {min(ids)}-{max(ids)} (n = {len(ids)}), contents ' +
          ', '.join(f'{c}={int(((path == p) & (content == c)).sum())}' for c in 'ABCD'))

print('\n2. CDI versus its components')
dev = np.abs(A['CDI'] - (A['EB'] + A['TC'] + A['SS']))
dev3 = np.abs(A['CDI'] - (A['EB'] + A['TC'] + A['SS']) / 3)
print(f'   max |CDI - (EB+TC+SS)|   = {dev.max():.1e}  (CDI is the SUM in every row)')
print(f'   max |CDI - (EB+TC+SS)/3| = {dev3.max():.3f}  (the paper: "CDI is the equal-weight average of EB, TC, and SS")')
print(f'   CDI / 3 would have mean {A["CDI"].mean() / 3:.3f}')

print('\n3. Table 1 (CDI by exposure path, "N = 200") against the sheet')
print('   path | Table 1 mean, SD, 95% CI | sheet n, mean, SD, 95% CI (t) | n implied by the Table 1 CI')
T1 = {'Pure_Recommendation': (0.72, 0.10, 0.70, 0.74), 'Semi_Recommendation': (0.63, 0.11, 0.61, 0.65),
      'Active_Search': (0.58, 0.12, 0.57, 0.59)}
from statistics import NormalDist
z = NormalDist().inv_cdf(0.975)
tot_implied = 0
for p, label in PATHS:
    x = A['CDI'][path == p]
    n, m, sd = len(x), x.mean(), x.std(ddof=1)
    hw = 1.96 * sd / math.sqrt(n)
    t_m, t_sd, lo, hi = T1[p]
    n_imp = (z * t_sd / ((hi - lo) / 2)) ** 2
    tot_implied += n_imp
    print(f'   {label}: {t_m:.2f}, {t_sd:.2f}, {lo:.2f}-{hi:.2f} | {n}, {m:.3f}, {sd:.3f}, {m - hw:.3f}-{m + hw:.3f} | ~{n_imp:.0f}')
print(f'   n implied by the three Table 1 intervals sums to ~{tot_implied:.0f}, not 200 (rounded CIs, so only approximate)')
print(f'   Table 1 means differ from the sheet by {", ".join(f"{T1[p][0] - A["CDI"][path == p].mean():+.3f}" for p, _ in PATHS)}')
print(f'   ordering in the sheet: ' + ' > '.join(f'{l} ({A["CDI"][path == p].mean():.3f})' for p, l in
      sorted(PATHS, key=lambda t: -A['CDI'][path == t[0]].mean())))

print('\n4. Text values for EB, TC, SS ("In our data, EB rises from about 0.104 in round 1 to about 0.111 in round 300 ... TC 0.131 -> 0.133, SS 0.178 -> 0.181")')
print('   sheet means over all 200 rows: ' + ', '.join(f'{c} = {A[c].mean():.3f}' for c in COLS[1:]))
print('   no round column exists, so the round-1 and round-300 values cannot be recomputed from the sheet')

print('\n5. Component shares (EB, TC, SS as a fraction of CDI) by path and content group')
for p, _ in PATHS:
    for c in 'ABCD':
        m = (path == p) & (content == c)
        sh = [float((A[k][m] / A['CDI'][m]).mean()) for k in COLS[1:]]
        print(f'   {p} {c}: n = {int(m.sum()):2d}, mean CDI = {A["CDI"][m].mean():.3f}, SD = {A["CDI"][m].std(ddof=1):.3f}, '
              f'mean shares EB/TC/SS = {sh[0]:.3f}/{sh[1]:.3f}/{sh[2]:.3f}')
sd_all = [A['CDI'][(path == p) & (content == c)].std(ddof=1) for p, _ in PATHS for c in 'ABCD']
print(f'   within-group SD of CDI ranges {min(sd_all):.3f}-{max(sd_all):.3f} (the replay uses 0.06 in every group)')

print('\n6. Digits in the sheet')
txt = {c: [r[c] for r in rows] for c in COLS}
dec = [len(t.split('.')[1]) for c in COLS for t in txt[c]]
print(f'   decimals per value: min {min(dec)}, max {max(dec)}; 16 decimals is the cap, shorter strings are trailing zeros dropped')
print(f'   values with exactly 16 decimals: {sum(d == 16 for d in dec)} of {len(dec)}')
print(f'   CDI range {A["CDI"].min():.4f}-{A["CDI"].max():.4f}; every EB, TC, SS positive: {all((A[c] > 0).all() for c in COLS[1:])}')
