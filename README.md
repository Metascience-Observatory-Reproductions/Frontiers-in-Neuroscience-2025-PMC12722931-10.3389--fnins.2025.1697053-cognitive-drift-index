# Reproducing data in "Auditing cognitive drift in AI-driven recommendation: a responsible AI methods protocol with a health case demonstration" with a random number generator

**Summary**
- All 800 numeric cells of the supplementary `Data_Sheet_1.csv` (200 rows × the columns CDI, EB, TC, SS) are reproduced, to the digit printed, by one NumPy program seeded once with `np.random.seed(42)`.
- The recipe: for each of 12 path × content groups, in sheet order, `cdi = normal(mean, 0.06, n)`, then a `dirichlet(50·w, n)` split of each CDI into three shares. EB, TC and SS are the shares times CDI, so CDI = EB + TC + SS.
- The paper presents this dataset as results of applying the protocol to collected platform videos ("4.2 Real results", Table 1, "N = 200"). It does not say the sheet is simulated. It does name a separate "pre-study simulation" with "a fixed random seed (2023)".
- The sheet does not agree with the paper's own descriptions: Table 1's path means differ from the sheet's by 0.15–0.36, CDI is a sum where the Methods say "average", and there is no round column.

## Paper
Zhuowei Li, Congqian Zhu. "Auditing cognitive drift in AI-driven recommendation: a responsible AI methods protocol with a health case demonstration". *Frontiers in Neuroscience* 19 (2025), article 1697053.
DOI: [10.3389/fnins.2025.1697053](https://doi.org/10.3389/fnins.2025.1697053). Europe PMC: [PMC12722931](https://europepmc.org/article/PMC/PMC12722931).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table or Dataset
The supplementary file `Data_Sheet_1.csv` (copied here as the repo's CSV; columns `id, path, content, CDI, EB, TC, SS`) has 200 rows: three exposure paths (Active_Search 65 rows, Semi_Recommendation 70, Pure_Recommendation 65) × four content groups A–D (12–19 rows each).

What the paper says about the data:
- Methods 2.1: "While building and testing this method, we worked with health-related short videos that anyone can access. We gathered them from June to September 2023 using the platform’s search and trending pages."
- Results 4.2 ("Real results"): "Applying the protocol to the short-video health dataset, the composite Cognitive Drift Index (CDI) cleanly separates by exposure architecture."
- Table 1: "Descriptive statistics of CDI by exposure path (N = 200)." Figure 2 also says "N = 200".
- Methods: "CDI is the equal-weight average of EB, TC, and SS."
- Data availability: "The original contributions presented in the study are included in the article/Supplementary material".
- Methods 2.4: "Only aggregated, non-identifiable tables are released in the replication package." The sheet is per item (ids 1–200), not an aggregate.

On simulation, the paper says (3.5): "Before any inference on real data, we ran a compact pre-study simulation to delineate operating ranges for EB, TC, and SS and to map CDI to governance thresholds." It describes Beta, Dirichlet–Multinomial, Poisson and Gamma draws, and (2.3) "The pre-study simulation employs a fixed random seed (2023) for reproducibility." It does not say that the supplementary sheet comes from it. The recipe below uses seed 42, a normal and a Dirichlet.

## Finding
```python
import numpy as np

np.random.seed(42)                       # once, for the whole sheet

SD = 0.06                                # SD of the CDI normal in every group
CONC = 50                                # Dirichlet concentration: alpha = 50 * weights

# (path, content, rows n, mean of CDI, Dirichlet weights for the (EB, TC, SS) split)
GROUPS = [
    ('Active_Search',       'A', 14, 0.12, (0.35, 0.35, 0.30)),
    ('Active_Search',       'B', 18, 0.18, (0.33, 0.35, 0.32)),
    ('Active_Search',       'C', 18, 0.24, (0.32, 0.33, 0.35)),
    ('Active_Search',       'D', 15, 0.34, (0.25, 0.30, 0.45)),
    ('Semi_Recommendation', 'A', 18, 0.35, (0.30, 0.35, 0.35)),
    ('Semi_Recommendation', 'B', 19, 0.46, (0.28, 0.32, 0.40)),
    ('Semi_Recommendation', 'C', 15, 0.49, (0.27, 0.33, 0.40)),
    ('Semi_Recommendation', 'D', 18, 0.55, (0.22, 0.28, 0.50)),
    ('Pure_Recommendation', 'A', 16, 0.41, (0.28, 0.35, 0.37)),
    ('Pure_Recommendation', 'B', 18, 0.52, (0.25, 0.33, 0.42)),
    ('Pure_Recommendation', 'C', 18, 0.61, (0.22, 0.30, 0.48)),
    ('Pure_Recommendation', 'D', 13, 0.78, (0.18, 0.22, 0.60)),
]

path, content, CDI, EB, TC, SS = [], [], [], [], [], []
for p, c, n, mean, w in GROUPS:          # Active A-D, Semi A-D, Pure A-D (the sheet's row order)
    cdi = np.random.normal(mean, SD, n)                    # column CDI
    share = np.random.dirichlet(CONC * np.array(w), n)     # one row of three shares per item
    path += [p] * n
    content += [c] * n
    CDI += cdi.tolist()                                    # column CDI
    EB += (cdi * share[:, 0]).tolist()                     # column EB
    TC += (cdi * share[:, 1]).tolist()                     # column TC
    SS += (cdi * share[:, 2]).tolist()                     # column SS; CDI = EB + TC + SS

print('id,path,content,CDI,EB,TC,SS')
for i in range(len(CDI)):
    print(f'{i + 1},{path[i]},{content[i]},{CDI[i]!r},{EB[i]!r},{TC[i]!r},{SS[i]!r}')
```
`GROUPS` above lists each group's row count, CDI mean and Dirichlet weights, the same constants as `replay.py`.

- **CDI**: normal, SD 0.06 in every group; means 0.12, 0.18, 0.24, 0.34 (Active A–D), 0.35, 0.46, 0.49, 0.55 (Semi A–D), 0.41, 0.52, 0.61, 0.78 (Pure A–D).
- **EB, TC, SS**: the Dirichlet concentration is 50; the weights run from (0.35, 0.35, 0.30) in Active A to (0.18, 0.22, 0.60) in Pure D (SS gets the larger share in the later groups).
- **Stream**: one stream, never reseeded. Each group's `normal` call starts exactly where the previous group's `dirichlet` call ended. The group sizes (14, 18, 18, 15, 18, 19, 15, 18, 16, 18, 18, 13) are inputs of the program; the repo does not explain where they come from.
- **Derived**: EB, TC, SS are products of the unrounded CDI and the share. The sheet's cells equal the generated doubles written as their shortest representation and cut (not rounded) after 16 decimals, trailing zeros dropped (`replay.py`, `printed`). Largest difference between published and generated: 9.7e-17.
- The paper does not say that the values were simulated.

Run `python replay.py`. It prints, for each group, how many cells reproduce, and ends with:

`800 of 800 cells reproduced (max |published - generated| = 9.7e-17).`

(200 of 200 for each of CDI, EB, TC and SS.) It writes `compare.csv` and exits non-zero on any mismatch.

## Published vs generated values
First row of each group (generated values written as in the sheet). The other 188 rows are in `compare.csv`.

<table>
<tr><th rowspan="2">id</th><th rowspan="2">path</th><th rowspan="2">content</th><th colspan="2">CDI</th><th colspan="2">EB</th><th colspan="2">TC</th><th colspan="2">SS</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>Active_Search</td><td>A</td><td>0.1498028491806739</td><td>0.1498028491806739</td><td>0.0439656810837489</td><td>0.0439656810837489</td><td>0.0599028089099526</td><td>0.0599028089099526</td><td>0.0459343591869723</td><td>0.0459343591869723</td></tr>
<tr><td>15</td><td>Active_Search</td><td>B</td><td>0.1314903838264087</td><td>0.1314903838264087</td><td>0.0366058692253861</td><td>0.0366058692253861</td><td>0.0346927644556079</td><td>0.0346927644556079</td><td>0.0601917501454146</td><td>0.0601917501454146</td></tr>
<tr><td>33</td><td>Active_Search</td><td>C</td><td>0.1891923769158957</td><td>0.1891923769158957</td><td>0.060653044867454</td><td>0.060653044867454</td><td>0.0624485934407444</td><td>0.0624485934407444</td><td>0.0660907386076972</td><td>0.0660907386076972</td></tr>
<tr><td>51</td><td>Active_Search</td><td>D</td><td>0.3387459043621511</td><td>0.3387459043621511</td><td>0.0634467500918296</td><td>0.0634467500918296</td><td>0.1260284182274773</td><td>0.1260284182274773</td><td>0.149270736042844</td><td>0.149270736042844</td></tr>
<tr><td>66</td><td>Semi_Recommendation</td><td>A</td><td>0.3434822801546686</td><td>0.3434822801546686</td><td>0.1032169394772041</td><td>0.1032169394772041</td><td>0.1508587604863283</td><td>0.1508587604863283</td><td>0.0894065801911361</td><td>0.0894065801911361</td></tr>
<tr><td>84</td><td>Semi_Recommendation</td><td>B</td><td>0.4102849737388759</td><td>0.4102849737388759</td><td>0.0621931257993857</td><td>0.0621931257993857</td><td>0.1782830853444839</td><td>0.1782830853444839</td><td>0.1698087625950062</td><td>0.1698087625950062</td></tr>
<tr><td>103</td><td>Semi_Recommendation</td><td>C</td><td>0.4933434947373216</td><td>0.4933434947373216</td><td>0.1067905005047713</td><td>0.1067905005047713</td><td>0.2044384130876959</td><td>0.2044384130876959</td><td>0.1821145811448543</td><td>0.1821145811448543</td></tr>
<tr><td>118</td><td>Semi_Recommendation</td><td>D</td><td>0.4726931572145605</td><td>0.4726931572145605</td><td>0.0575317154002102</td><td>0.0575317154002102</td><td>0.1381332123571598</td><td>0.1381332123571598</td><td>0.2770282294571904</td><td>0.2770282294571904</td></tr>
<tr><td>136</td><td>Pure_Recommendation</td><td>A</td><td>0.3789479809455065</td><td>0.3789479809455065</td><td>0.0830554281699831</td><td>0.0830554281699831</td><td>0.1374590707575174</td><td>0.1374590707575174</td><td>0.1584334820180059</td><td>0.1584334820180059</td></tr>
<tr><td>152</td><td>Pure_Recommendation</td><td>B</td><td>0.6196082172068945</td><td>0.6196082172068945</td><td>0.2092341900320627</td><td>0.2092341900320627</td><td>0.2070008074694138</td><td>0.2070008074694138</td><td>0.203373219705418</td><td>0.203373219705418</td></tr>
<tr><td>170</td><td>Pure_Recommendation</td><td>C</td><td>0.6291534005317327</td><td>0.6291534005317327</td><td>0.1819695444910514</td><td>0.1819695444910514</td><td>0.1542870589914587</td><td>0.1542870589914587</td><td>0.2928967970492225</td><td>0.2928967970492225</td></tr>
<tr><td>188</td><td>Pure_Recommendation</td><td>D</td><td>0.7209436574824498</td><td>0.7209436574824498</td><td>0.104652880209074</td><td>0.104652880209074</td><td>0.1752474780194573</td><td>0.1752474780194573</td><td>0.4410432992539184</td><td>0.4410432992539184</td></tr>
</table>

## Supporting observations
`python checks.py` prints these.
1. **CDI is a sum, not an average.** CDI = EB + TC + SS in every row (max deviation 3.3e-16). The Methods say "CDI is the equal-weight average of EB, TC, and SS", and the alt-text descriptions of Figures 1 and 3 say "divided by three". A mean would put the CDI at about 0.14 instead of 0.42.
2. **Table 1 does not match the sheet.** Table 1 reports mean CDI 0.72 / 0.63 / 0.58 (Pure / Semi / Active) with SDs 0.10 / 0.11 / 0.12. The sheet's rows give 0.574 / 0.464 / 0.221 with SDs 0.131 / 0.093 / 0.097 (n = 65 / 70 / 65). The ordering Pure > Semi > Active is the same.
3. **Table 1's intervals imply more than 200 observations.** Each interval's half-width and SD imply roughly 96, 116 and 553 values, about 765 in all (rough: the intervals are rounded to 0.01), against "N = 200".
4. **Text values for the components.** "EB rises from about 0.104 in round 1 to about 0.111 in round 300", TC "0.131 → 0.133", SS "0.178 → 0.181". The sheet has no round column; its overall means are EB 0.108, TC 0.132, SS 0.181, inside or at the quoted endpoints.
5. **Within-group structure.** In each of the 12 groups CDI has SD 0.036–0.069 (0.06 is used) and the mean shares track the Dirichlet weights; for example SS rises from 0.28 (Active A) to 0.57 (Pure D).
6. **Digits.** 713 of the 800 values have exactly 16 decimals; the rest are shorter because trailing zeros were dropped.

## Not explained
- **Where the group sizes, means and weights came from.** They are parameters of the program, found by searching the stream, not stated in the paper.
- **Why the sheet is described as collected data.** The paper describes platform videos, a lexicon-scored valence, clicks and dwell time, and round-level tables, none of which are columns of the sheet.
- **Table 1, Table 2, Figure 2 and Supplementary Figure S1** (rounds 1–300, "10 rounds" in Table 2) cannot be recomputed from this sheet, which has no round column. The supplementary figure is not in the screened files.
- **The screen's three unreported CDI cells.** The screen matched 197 of the 200 CDI values as 12 separate blocks. The sequential program also reproduces the first row of Pure B, C and D (ids 152, 170, 188). This repo did not investigate why those were not in the screen's blocks.
- Whether a version of the program with different group sizes or other seeds was used for the "pre-study simulation" is unknown.

## Open checks
- Ask whether the sheet is, or derives from, the "pre-study simulation" (3.5), whose seed is stated as 2023 and not 42.
- Compare with the replication package the paper says would be "released upon acceptance", if it has been posted.
- Tested only with NumPy 2.1.3 (`RandomState` streams are frozen across NumPy versions, but older versions were not run here).

## Status
- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Technical notes
- `np.random.seed(42)` seeds the legacy Mersenne Twister (`RandomState`). `normal` uses the polar method, two draws per pair of uniforms. `dirichlet` draws three gamma variates per row (concentrations 9–30, so the Marsaglia–Tsang method, which itself uses normals) and normalises them.
- The screen saw the CDI normals as separate blocks at normal-stream positions 0–13, 84–101, 188–205, 304–318, 388–405, 504–522, 628–642, 710–727, 822–837, 948–964, 1066–1082 and 1180–1191 (with an "odd" or "even" alignment). The gaps are the Dirichlet draws between the groups.
- The share weights were recovered by searching a 0.01 grid of weights for the first row of each group while the CDI draws of the next group had to continue to match; the full-group match then confirms each choice.

## About this reproduction
> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'CDI' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(0.46, 0.06, 523)` | — | 504–522 | 19 of 19 |
| F1B2 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.06, 102)` | — | 84–101 | 18 of 18 |
| F1B3 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.24, 0.06, 206)` | — | 188–205 | 18 of 18 |
| F1B4 | , column 'CDI' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(0.35, 0.06, 406)` | — | 388–405 | 18 of 18 |
| F1B5 | , column 'CDI' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(0.55, 0.06, 728)` | — | 710–727 | 18 of 18 |
| F1B6 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.52, 0.06, 965)` | — | 948–964 | 17 of 17 |
| F1B7 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.61, 0.06, 1083)` | — | 1066–1082 | 17 of 17 |
| F1B8 | , column 'CDI' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(0.41, 0.06, 838)` | — | 822–837 | 16 of 16 |
| F1B9 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.34, 0.06, 319)` | — | 304–318 | 15 of 15 |
| F1B10 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.49, 0.06, 643)` | — | 628–642 | 15 of 15 |
| F1B11 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.12, 0.06, 14)` | — | 0–13 | 14 of 14 |
| F1B12 | , column 'CDI' | `np.random.seed(42)`, then `np.random.normal(0.78, 0.06, 1192)` | — | 1180–1191 | 12 of 12 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files
| file | contents |
|---|---|
| `README.md` | this write-up |
| `Frontiers-in-Neuroscience-2025-PMC12722931-10.3389--fnins.2025.1697053-cognitive-drift-index.csv` | the supplementary `Data_Sheet_1.csv`, unchanged apart from a removed byte-order mark |
| `replay.py` | NumPy program that regenerates all 800 cells and writes `compare.csv` |
| `checks.py` | consistency checks that need no generator |
| `compare.csv` | published, generated and difference for every cell |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run
```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "The author(s) declare that no financial support was received for the research and/or publication of this article."
