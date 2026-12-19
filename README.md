# Wall or Vault

**Which works in the Museum of Modern Art's collection will leave storage for the wall next year?**

Zorigtbaatar Khasbaatar · Data Bootcamp final project, Fall 2026

[Final report](notebooks/03_final_report.ipynb) · [Exploration](notebooks/01_eda.ipynb) · [Modeling](notebooks/02_modeling.ipynb)

## The short version

MoMA owns about 160,000 works and shows about 1% of them at a time. It publishes its whole collection as a public file. I used dated copies of that file to predict which works in storage would be on view about one year later.

I ranked the works that were in storage in December 2025 and kept the top 5% as a shortlist (7,946 works). A year later, 1,006 works had come out of storage. This is how many of them each shortlist caught:

| Shortlist made by | Works caught, of 1,006 |
|---|---|
| Random picking | about 50 (5%) |
| Department rule: today's wall and the department | 194 (19.3%) |
| New-arrival rule: the same, plus whether MoMA acquired the work in the last two years | about 233 (23.1%) |
| **My model (XGBoost)** | **265 (26.3%)** |

![The model's shortlist catches more than both rules, but the intervals overlap.](figures/shortlist.png)

The model is ahead of both rules, but not by much. The 95% intervals for both leads include zero, so one test year cannot show that the lead is more than chance.

## How I tested it

- **Data:** five dated versions ("snapshots") of MoMA's public `Artworks.csv`, from February 2024 to December 2026, about 150,000 to 160,000 works each.
- **Target:** is the work on view about one year after the snapshot? **Inputs:** 19 facts from the snapshot day about the work, its artist and its online record, including whether it is on view that day.
- **Split by time:** the models are tuned on February 2024 to February 2025 (5-fold cross-validation, with each artist's works kept in one fold), refitted with December 2024 to December 2025 added, and tested on December 2025 to December 2026.
- **Compared:** four simple rules and four models (logistic regression, decision tree, random forest, XGBoost). XGBoost had the lowest log loss in cross-validation, so it is the final model.

The next table scores all 160,113 works, on view today or not, so its top 5% is a different list from the shortlist above. "Baseline" gives every work the same chance. "Same as today" gives one chance to works on view and one to works in storage.

| Test year, all works | Log loss (lower is better) | ROC AUC | Top 5% of all works: share of next year's wall found |
|---|---|---|---|
| Baseline | 0.0523 | 0.500 | 5.0% |
| Same as today | 0.0433 | 0.656 | 34.5% |
| Department rule | 0.0413 | 0.779 | 42.6% |
| New-arrival rule | 0.0416 | 0.786 | 45.2% |
| Logistic regression | 0.0396 | 0.857 | 44.4% |
| Decision tree | 0.0428 | 0.702 | 43.9% |
| Random forest | 0.0406 | 0.823 | 46.0% |
| **XGBoost (final)** | 0.0397 | 0.839 | 47.3% |

![Between the top 2% and the top 10% of works, the range shown, the model finds more of next year's wall than both rules.](figures/gain_and_precision_recall.png)

## What moved the result

One show. The largest gallery of the December 2026 wall holds 200 works that are in my test data, all by Sophie Calle and all in storage a year earlier. My model ranked none of them in its top 10% of works in storage. Without those 200 works, its shortlist catches 32.9% instead of 26.3%. The file shows no sign of a show before it opens. That is the main limit of this approach.

## What to keep in mind

- **One test year.** The intervals for the lead over both rules include zero, and other random seeds move the model's shortlist between 24.2% and 27.7%.
- **A check year agrees, with cautions.** On February to December 2025 (322 days), which no choice in this run used, the shortlist catches 35.3%, against 25.9% for the department rule and 29.2% for the new-arrival rule. But that year would have picked the random forest, and its outcome day was used by my first run, so it is not untouched data.
- **The test year was scored twice.** My first run tuned on a year that overlaps the training outcome. I found the flaw, fixed the design and scored the test again. Both runs are in the modeling notebook.
- **The target is the wall on one day,** not everything shown during the year.
- **For a list as short as the wall itself, keeping today's wall does a little better than the model** (464 works on view a year later against 450).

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
