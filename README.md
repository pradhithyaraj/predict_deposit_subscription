# Predicting Bank Term Deposit Subscription

Classification project on the **UCI Bank Marketing dataset** (45,211 customers). It predicts whether a customer will subscribe to a term deposit after a phone marketing campaign, so a bank can target its calls better.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)

---

## Problem

Only about **11.7%** of customers subscribe, so the data is heavily imbalanced. A model that always says "no" gets about 88% accuracy and is useless. The real goal is to **find the subscribers** (recall on the "yes" class) without wasting too many calls.

## Approach

1. **Leakage-free split:** stratified 80/20 train/test split of the full 45,211-row file. The test rows are never seen during training.
2. **No "future" features:** `duration` (call length, only known after the call) and `day` are dropped, so the model can be used *before* calling a customer.
3. **Pre-processing pipeline:** missing-value imputation, scaling and one-hot encoding
4. **Class balancing:** **SMOTE** inside an `imblearn` pipeline, so it is applied to the training folds only
5. **Models compared:** Logistic Regression · Random Forest · LightGBM, with 5-fold cross-validation on the training set and a final check on the test set

## Results (held-out test set, 9,043 customers)

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision (yes) | Recall (yes) | F1 (yes) | Subscribers in top 20% |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.741 | 0.746 | 0.395 | 0.26 | **0.60** | 0.36 | 52.7% |
| **Random Forest** | 0.748 | **0.762** | 0.412 | 0.48 | 0.40 | **0.44** | **56.1%** |
| LightGBM | 0.744 | 0.761 | **0.414** | **0.58** | 0.28 | 0.38 | 55.8% |

![ROC curves](results/roc_curves.png)

**What this means**

- **The cross-validation and test scores agree** (≈ 0.75 ROC-AUC), so the results are trustworthy and there is no leakage.
- **For a call centre:** if the bank calls only the 20% of customers the model ranks highest, it reaches **56% of all subscribers**, compared with 20% from random calling. That is about **2.8× more efficient**.
- **PR-AUC of about 0.41 against a 0.117 baseline:** the model is about 3.5× better than random at ranking likely subscribers.
- **The choice of model depends on the goal:** Logistic Regression finds the most subscribers (high recall), and LightGBM wastes the fewest calls (high precision). Tuning the decision threshold lets the bank pick its own trade-off.

> An earlier version scored the models on the UCI `test.csv`, which is a sample of the training file. That gave a misleading 100% accuracy for the tree models. The numbers above come from the corrected setup in `src/train_clean.py`.

## Project structure

```
datasets/   Bank User Directory.csv (train), test.csv
notebook/   full analysis and model development
src/        original workflow script + train_clean.py (corrected, leakage-free)
results/    model_comparison.csv / .md, roc_curves.png
```

## How to run

```bash
pip install -r requirements.txt
python src/train_clean.py        # reproduces the results table and ROC plot (~1 min)
```

---

**Author:** Adhithyaraj P R · [Portfolio](https://pradhithyaraj.github.io) · [LinkedIn](https://www.linkedin.com/in/adhithyarajpr)
