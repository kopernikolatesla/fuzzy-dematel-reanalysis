# Fuzzy DEMATEL reanalysis

Code and derived tables for a reanalysis of thirteen openly published fuzzy DEMATEL datasets. The study asks how often the computation route changes the cause/effect group of a criterion, whether those criteria are also sensitive to removing a single expert, and how common detectable problems are in published expert matrices.

Main results (all reproduced by `src/analysis.py`):

- The route changed the cause/effect group of 12 of 171 criteria, all with a relation score near zero (median 1.5% of the largest in the dataset).
- In the nine datasets with expert-level data, all 9 route-flagged criteria were also sensitive to leave-one-expert-out.
- Diagnostics found a mirror (reversed-orientation) pair, low engagement, straight-lining, near-duplicate and chained responses. Correcting one expert changed up to 11 criteria, against at most 4 for any route.
- (v1.1.0) Moving each diagnostic threshold one step up or down left the mirror pair, the low-engagement and the straight-lining expert flagged in every variant. In dataset D1 the scaled relation scores move within a band of 0.11 on average across routes, against 0.58 when expert E7 is transposed (`src/robustness.py`).

## Run

```
pip install -r requirements.txt
python src/analysis.py
python src/robustness.py
```

The run takes under a minute and writes to `results/`:

| File | Content |
| --- | --- |
| `criteria.csv` | one row per criterion: relation score under P0, route flags P1–P5, leave-one-expert-out rate |
| `datasets_summary.csv` | per dataset: flags, LOO-sensitive criteria, minimum rank correlation across routes |
| `expert_diagnostics.csv` | per expert: mean and SD of codes, correlation with the rest of the panel (as given and transposed), flags |
| `pair_diagnostics.csv` | per expert pair: share of differing cells, correlations, near-duplicate and mirror flags |
| `expert_effects.csv` | effect of correcting or removing diagnosed experts |
| `summary.json` | all pooled statistics quoted in the paper, plus the validation against the authors' own results for D10 |
| `Figure1.png` | Figure 1 of the paper |
| `threshold_sensitivity.csv` | (v1.1.0) diagnostics with each threshold moved one step down and up |
| `figure2_data.csv`, `Figure2.png` | (v1.1.0) dataset D1: scaled relation scores over routes P0–P5, with E7 transposed and with E4 and E7 removed |

## Code

| File | Purpose |
| --- | --- |
| `src/routes.py` | the six computation routes P0–P5 |
| `src/load.py` | reads the thirteen datasets from `data/` |
| `src/analysis.py` | pooled analysis, diagnostics, expert effects, validation, figure |
| `src/robustness.py` | (v1.1.0) threshold sensitivity of the diagnostics and Figure 2 |

## Data

`data/` holds the input matrices extracted from the original records, one CSV per dataset, and `data/datasets.json` with labels, scale and notes. Expert-level files use `expert,from,to,code` with codes 0–4 and the convention that `from` influences `to`; aggregate files use `from,to,l,m,u`. All credit for the data belongs to the original authors; please cite the original records.

| Ref | File | Dataset | K | n | Licence | Source |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | `D01_fmcg.csv` | FMCG geopolitical risk | 7 | 20 | CC BY 4.0 | https://doi.org/10.5281/zenodo.23434355 |
| D2 | `D02_textile.csv` | Textile waste pathways | 12 | 15 | CC BY 4.0 | https://doi.org/10.17632/mb5tpwb4yx |
| D3 | `D03_strategy_map.csv` | Strategy map | 4 | 11 | CC BY 4.0 | https://doi.org/10.5281/zenodo.24541356 |
| D4 | `D04_unicamp.csv` | Unicamp dissertation | — | 8 | CC BY-NC 4.0 | https://doi.org/10.25824/redu/PZV6GY |
| D5 | `D05_bsc.csv` | BSC continuous improvement | 3 | 19 | CC BY 4.0 | https://doi.org/10.5281/zenodo.19123626 |
| D6 | `D06_emergency.csv` | Emergency information carriers | 10 | 15 | CC BY 4.0 | https://doi.org/10.5281/zenodo.22784295 |
| D7 | `D07_lowcarbon.csv` | Low-carbon manufacturing | 14 | 8 | CC BY 4.0 | https://doi.org/10.5281/zenodo.15401683 |
| D8 | `D08_service_quality.csv` | Service quality (11 experts) | 11 | 6 | CC BY 4.0 | https://doi.org/10.17632/76bkksd6sf |
| D9 | `D09_ecotourism.csv` | Ecotourism dimensions | 20 | 6 | CC BY 4.0 | https://doi.org/10.17632/6n3xn4wpsj |
| D10 | `D10_tyre.csv` | Tyre waste barriers | 12 | 22 | CC BY 4.0 | https://doi.org/10.6084/m9.figshare.35145640 |
| D11 | `D11_boiler.csv` | Boiler operation barriers | — | 13 | CC BY 4.0 | https://doi.org/10.1371/journal.pone.0284423 |
| D12 | `D12_anchors.csv` | Cognitive anchors | — | 12 | CC BY 4.0 | https://doi.org/10.1371/journal.pone.0293841 |
| D13 | `D13_ai_human.csv` | AI-human collaboration barriers | — | 16 | CC BY 4.0 | https://doi.org/10.3389/fpubh.2026.1856284 |

Notes on extraction: D1 was transposed to the row-influences-column convention, as its README specifies the opposite; D5 and D7 codes were shifted from 1–5 to 0–4; in D3, code −1 marks cells not rated by design and is treated as crisp zero. D11–D13 are the averaged fuzzy matrices printed in the journal supplements. D4 is licensed CC BY-NC 4.0: its file may be reused for non-commercial purposes only.

## Licence

Code: MIT (see `LICENSE`). Derived tables in `results/`: CC BY 4.0. Input data: the licence of each original record, listed above.

## Author

Mehmet Çakır, ORCID [0000-0003-0533-7860](https://orcid.org/0000-0003-0533-7860)
