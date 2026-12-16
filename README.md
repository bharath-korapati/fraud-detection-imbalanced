# Credit-Card Fraud Detection on Imbalanced Data

[![tests](https://github.com/bharath-korapati/fraud-detection-imbalanced/actions/workflows/ci.yml/badge.svg)](https://github.com/bharath-korapati/fraud-detection-imbalanced/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Catching rare fraud in 284,807 card transactions with XGBoost, LightGBM,
anomaly detection, money-based thresholds and SHAP reason codes, plus a
demonstration of how SMOTE leakage fakes great scores.

## Results (real data, newest 20% of transactions as the test set)

Full report: [`reports/results.md`](reports/results.md). Test set: 56,962
transactions, **75 of them fraud**.

| What | Result |
|---|---|
| "Everything is legit" baseline | **99.87% accuracy, 0 fraud caught** |
| LightGBM (best on validation) | PR-AUC **0.805** (95% CI 0.72–0.89), catches 77% of fraud, 82% of alarms are real fraud |
| XGBoost / logistic regression | PR-AUC 0.794 / 0.752, with CIs that overlap LightGBM's: **statistically a tie** |
| SMOTE done wrong vs right (5-fold CV) | **1.000** vs **0.864** PR-AUC: the "perfect" score is leakage |
| Autoencoder / Isolation Forest (no labels) | PR-AUC 0.107 / 0.039: ~80× / ~30× better than random (0.0013), far below supervised |
| Cost-tuned threshold | **Did not beat the default 0.5 on test** ($4,255 vs $3,347). See below |

![precision-recall curves](reports/figures/pr_curves.png)

### What surprised me
1. **The cost-tuned threshold went up, not down.** I expected that "missed fraud
   is expensive" would push the alarm line lower. But in this data **44–60% of
   frauds are smaller than the $10 review cost** (median test fraud: $4.69),
   so checking them costs more than it saves.
2. **The tuned threshold failed on test.** The cost curve is almost flat from
   0.3 to 0.9, and the validation optimum (0.910) sat right at a cliff. A single
   ~$1,000 fraud scored just below 0.91 on test, and missing it is the whole
   gap. With only 57 frauds in validation, the "best" threshold was mostly noise.
   I kept the method as planned rather than re-tuning after seeing the test
   result, because that would be leakage too. A better approach would choose the
   threshold from out-of-fold predictions over more data, or pick the middle of
   the flat region.
3. **Model rankings are within noise.** With 75 test frauds, the bootstrap CIs
   for all three supervised models overlap.
4. **Unsupervised models found something but not much.** They beat random by a
   wide margin, but they're a safety net for new patterns, not a replacement.

Data notes: 284,807 rows, 492 fraud (0.173%), no missing values, file MD5
`e90efcb83d69faf99fcab8b0255024de`. 1,081 rows are exact duplicates. They were
kept. I checked: none of the 773 duplicate groups crosses the
train/val/test boundary, so they don't leak between splits.

---

New to fraud detection? Read the [plain-language walkthrough](docs/EXPLAINED.md).

## How it works

| Step | What it does | File |
|---|---|---|
| Data & split | Loads `creditcard.csv`, adds hour-of-day, drops raw `Time` as a feature, splits 60/20/20 **by time** | `fraud/data.py` |
| Accuracy trap | "Always legit" baseline: accuracy vs recall vs PR-AUC | `fraud/models.py` |
| Supervised | Logistic regression, XGBoost (`scale_pos_weight`), LightGBM (`class_weight`), model picked on **validation** PR-AUC | `fraud/models.py` |
| Threshold | Minimise `missed fraud $ + alarms × review cost` on validation, freeze, report on test | `fraud/threshold.py` |
| Unsupervised | Isolation Forest + PyTorch autoencoder trained on legit rows only | `fraud/anomaly.py` |
| Leakage demo | 5-fold CV PR-AUC with SMOTE before split vs inside an `imblearn` Pipeline | `fraud/leakage.py` |
| Explainability | SHAP TreeExplainer → top-3 reason codes per flagged transaction | `fraud/explain.py` |

### Design choices
- **Why PR-AUC, not ROC-AUC?** ROC-AUC counts true negatives, and with ~580
  legit rows per fraud it looks great even when most alarms are false.
  PR-AUC only looks at the fraud class.
- **Why a time split?** A random split lets the model learn from the future,
  and fraud patterns drift. A time split is closer to how the model will be used.
- **Why drop raw `Time`?** Test rows have later `Time` values than anything in
  training, so tree splits on it can't transfer. Hour-of-day can.
- **Why pick the threshold on validation?** Picking it on test would be
  another leak.
- **Limitation:** V1–V28 are anonymised PCA components, so reason codes say
  "V14 was very low," not "new country." The dataset covers only two days in
  2013, so it can't show real concept drift.

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Get the data (needs a free Kaggle account):
#   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# and put creditcard.csv in data/

python run_all.py          # full run, writes reports/results.md + figures
pytest -q                  # unit tests
```

Exact package versions behind the published results: `requirements-lock.txt`.

Without `data/creditcard.csv`, the code falls back to **synthetic** data so the
tests and CI can run. Those numbers mean nothing and are labeled as such.

## License
Code: MIT (see `LICENSE`). The dataset is not included and keeps its own
Kaggle terms.

## Dataset credit
*Credit Card Fraud Detection*, collected during a research collaboration
between Worldline and the Machine Learning Group of Université Libre de
Bruxelles (ULB), published on Kaggle (mlg-ulb/creditcardfraud). See the
Kaggle page for the license terms. The CSV is not committed to this repo.
