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

1. **Pre-processing pipeline:** one-hot encoding of categorical features and scaling of numeric ones, giving 45 features
2. **Class balancing:** **SMOTE** oversamples the minority class so the training set is 50/50
3. **Models compared:** Logistic Regression · Random Forest · LightGBM
4. **Evaluation:** precision, recall, F1 per class and ROC-AUC curves

## Results

Logistic Regression baseline on the test file:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| No | 0.93 | 0.78 | 0.85 |
| **Yes** | 0.24 | **0.54** | 0.33 |

It finds **over half of all subscribers**, compared with 0% for the always-"no" baseline, at the cost of more false positives.

> **Note on evaluation:** in the UCI release, `test.csv` (4,521 rows) is a random 10% sample of the full training file. The tree models therefore show near-perfect scores on it because they have already seen those rows. A clean stratified hold-out split is the next fix before comparing models fairly.

## Project structure

```
datasets/   Bank User Directory.csv (train), test.csv
notebook/   full analysis and model development
src/        same workflow as a Python script
```

## How to run

```bash
pip install pandas numpy scikit-learn lightgbm imbalanced-learn matplotlib
jupyter notebook "notebook/Predicting Deposit Subscription...ipynb"
```

---

**Author:** Adhithyaraj P R · [Portfolio](https://pradhithyaraj.github.io) · [LinkedIn](https://www.linkedin.com/in/adhithyarajpr)
