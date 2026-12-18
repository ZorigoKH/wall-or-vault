# Wall or Vault

**Predicting which works in the Museum of Modern Art's collection will be on view a year from now, using only MoMA's public collection file.**

Data Bootcamp final project, Fall 2026 · Zorigtbaatar Khasbaatar

The full write-up is in [`notebooks/03_final_report.ipynb`](notebooks/03_final_report.ipynb).

## Summary

- **Data:** five dated versions ("snapshots") of MoMA's public `Artworks.csv`, from February 2024 to December 2026, about 150,000 to 160,000 works each. Fewer than 1% of works are on view on any day, and the walls change a lot: only about a quarter of the works on view in February 2024 were still on view a year later.
- **Target:** whether a work is on view about one year after the snapshot. **Inputs:** 19 facts from the earlier snapshot about the work, its artist and its online record, including whether it is on view today.
- **Design:** pairs of snapshots split by time. Models are tuned by 5-fold cross-validation on the training pair (February 2024 to February 2025), with each artist's works kept in one fold, refitted with the second pair added (December 2024 to December 2025), and tested on December 2025 to December 2026. A first run that tuned on an overlapping year is reported in the notebooks.
- **Result:** the final model, **XGBoost**, beats four simple references on log loss, ROC AUC and average precision. On a shortlist of the top 5% of works in storage (7,946 works), it catches 265 of the 1,006 works that came out of storage (26.3%), against 194 (19.3%) for a rule based on today's wall and the department, about 233 (23.1%) for a rule that also knows which works MoMA acquired in the last two years, and about 5% for random picking.
- **Limits:** the 95% intervals for the gain over both rules include zero, other random seeds move the shortlist between 24.2% and 27.7%, and a list as long as the wall is a little worse than keeping today's wall. One show of 200 works by one artist moves the results: with it, a logistic regression does as well on the test and works by never-shown artists are ranked worse than by the simple rule; without it, neither is true. The target is the wall on one day, not everything shown during the year.
- **Check pair:** on one more pair from another year (February to December 2025), not used for any choice in this run, the shortlist catches 35.3%, against 25.9% and 29.2% for the two rules, and the 95% intervals for both gaps are above zero. That pair would have picked the random forest, not XGBoost, and its outcome day is also the second pair's, so it is not untouched data.

| Model (test pair, 160,113 works) | Log loss | ROC AUC | Average precision | Top 5% of all works: share of next year's wall found | Hits in a 1,183-work list (of 1,470 on view) |
|---|---|---|---|---|---|
| Baseline | 0.0523 | 0.500 | 0.009 | 5.0% | 11 |
| Same as today | 0.0433 | 0.656 | 0.130 | 34.5% | 464 |
| Same as today + department | 0.0413 | 0.779 | 0.206 | 42.6% | 455 |
| Same as today + department + new arrival | 0.0416 | 0.786 | 0.199 | 45.2% | 379 |
| Logistic regression | 0.0396 | 0.857 | 0.222 | 44.4% | 413 |
| Decision tree | 0.0428 | 0.702 | 0.191 | 43.9% | 397 |
| Random forest | 0.0406 | 0.823 | 0.248 | 46.0% | 432 |
| **XGBoost (final)** | 0.0397 | 0.839 | 0.246 | 47.3% | 450 |

![Gain and precision-recall](figures/gain_and_precision_recall.png)

![Which inputs matter](figures/permutation_importance.png)

## Repository

```text
data/snapshots/                   five MoMA collection snapshots, only the columns used (25 MB)
src/get_data.py                   downloads the snapshots from MoMA's GitHub repository by commit ID
src/features.py                   builds the model table for each pair of snapshots
src/modeling.py                   preprocessing, model pipelines, references, artist folds
src/evaluate.py                   scoring, gain and lift, bootstrap by artist
src/report_tables.py              shows the saved tables with plain-English names
notebooks/01_eda.ipynb            exploratory data analysis, including the leakage checks
notebooks/02_modeling.ipynb       tuning, choice, test, interpretation, robustness checks
notebooks/03_final_report.ipynb   full write-up
figures/                          charts saved by the notebooks
models/                           final model, its settings, and result tables
```

## Data

The Museum of Modern Art, [MuseumofModernArt/collection](https://github.com/MuseumofModernArt/collection) (`Artworks.csv`, released by MoMA under a CC0 public domain dedication). The five versions used are pinned by commit ID in `src/get_data.py`: 2024-02-20, 2024-12-31, 2025-02-11, 2025-12-30 and 2026-12-15.

## How to run

Tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt
python src/get_data.py          # only if data/snapshots/ is empty
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_final_report.ipynb
```

The modeling notebook takes about 30 minutes on a laptop, the largest part of it tuning the random forest.
