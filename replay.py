"""Regenerate the supplementary data sheet of Li & Zhu (2025), Front. Neurosci. 19:1697053.

One NumPy program, seeded once with 42 and run in the order the sheet is stored, regenerates
the CDI, EB, TC and SS columns of Data_Sheet_1.csv (copied here as the repo's CSV file).
Writes compare.csv and exits non-zero unless every cell is reproduced.

A cell counts as reproduced when the published text equals the generated double, written with
its shortest round-trip representation (repr) and cut (not rounded) after 16 decimals, with
trailing zeros dropped.
"""
import csv
import sys
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = next(HERE.glob('*-cognitive-drift-index.csv'))

# (path, content group, mean of the CDI normal, Dirichlet weights for the (EB, TC, SS) split)
GROUPS = [
    ('Active_Search', 'A', 0.12, (0.35, 0.35, 0.30)),
    ('Active_Search', 'B', 0.18, (0.33, 0.35, 0.32)),
    ('Active_Search', 'C', 0.24, (0.32, 0.33, 0.35)),
    ('Active_Search', 'D', 0.34, (0.25, 0.30, 0.45)),
    ('Semi_Recommendation', 'A', 0.35, (0.30, 0.35, 0.35)),
    ('Semi_Recommendation', 'B', 0.46, (0.28, 0.32, 0.40)),
    ('Semi_Recommendation', 'C', 0.49, (0.27, 0.33, 0.40)),
    ('Semi_Recommendation', 'D', 0.55, (0.22, 0.28, 0.50)),
    ('Pure_Recommendation', 'A', 0.41, (0.28, 0.35, 0.37)),
    ('Pure_Recommendation', 'B', 0.52, (0.25, 0.33, 0.42)),
    ('Pure_Recommendation', 'C', 0.61, (0.22, 0.30, 0.48)),
    ('Pure_Recommendation', 'D', 0.78, (0.18, 0.22, 0.60)),
]
SD = 0.06
CONC = 50          # Dirichlet concentration: alpha = 50 * weights
COLS = ['CDI', 'EB', 'TC', 'SS']


def printed(x):
    """Shortest repr of x, cut after 16 decimals, trailing zeros dropped (the sheet's format)."""
    d = Decimal(repr(float(x))).quantize(Decimal('1e-16'), ROUND_DOWN)
    s = format(d, 'f').rstrip('0')
    return s + '0' if s.endswith('.') else s


rows = list(csv.DictReader(open(DATA, encoding='utf-8')))
rs = np.random.RandomState(42)          # seeded once; the groups are drawn one after another
pos = 0
out = []
per_col = {c: [0, 0] for c in COLS}
per_group = []
for path, content, mean, w in GROUPS:
    grp = rows[pos:pos + sum(1 for r in rows[pos:] if (r['path'], r['content']) == (path, content))]
    assert grp and all((r['path'], r['content']) == (path, content) for r in grp), (path, content)
    n = len(grp)
    cdi = rs.normal(mean, SD, n)                          # composite index
    share = rs.dirichlet(np.array(w) * CONC, n)           # split into three shares per item
    gen = {'CDI': cdi, 'EB': cdi * share[:, 0], 'TC': cdi * share[:, 1], 'SS': cdi * share[:, 2]}
    g_ok = 0
    for i, r in enumerate(grp):
        rec = {'id': r['id'], 'path': path, 'content': content}
        for c in COLS:
            g = float(gen[c][i])
            p = float(r[c])
            d = p - g
            rec[f'{c}_published'] = r[c]
            rec[f'{c}_generated'] = repr(g)
            rec[f'{c}_diff'] = '0' if d == 0 else f'{d:.2e}'
            ok = printed(g) == r[c]
            per_col[c][0] += ok
            per_col[c][1] += 1
            g_ok += ok
        out.append(rec)
    per_group.append((path, content, n, g_ok))
    print(f'{path} {content}: {g_ok} of {4 * n} cells reproduced (CDI normal({mean}, {SD}), Dirichlet {tuple(round(float(a), 1) for a in np.array(w) * CONC)})')
    pos += n
assert pos == len(rows), 'rows left over'

with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    wr = csv.DictWriter(f, list(out[0]))
    wr.writeheader()
    wr.writerows(out)

print()
for c in COLS:
    print(f'{c}: {per_col[c][0]} of {per_col[c][1]} cells reproduced')
ok = sum(v[0] for v in per_col.values())
n = sum(v[1] for v in per_col.values())
print(f'\n{ok} of {n} cells reproduced (max |published - generated| = '
      f'{max(abs(float(r[c + "_published"]) - float(r[c + "_generated"])) for r in out for c in COLS):.1e}).')
sys.exit(0 if ok == n else 1)
