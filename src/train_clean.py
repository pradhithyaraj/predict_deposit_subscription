"""
Leakage-free training & evaluation for the bank term-deposit project.

Fixes compared with the original notebook:
  * The UCI `test.csv` is a 10% sample of the full file, so it overlaps the
    training data. Here we use ONLY the full file and make a stratified
    80/20 train/test split, so the test rows are never seen during training.
  * SMOTE runs inside an imblearn Pipeline, so it is applied to the
    training folds only, never to validation or test data.
  * `duration` (only known after the call has happened) and `day` are dropped.

Run from the repo root:
    python src/train_clean.py
Outputs go to results/.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA = os.path.join("datasets", "Bank User Directory.csv")
OUT = "results"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- data
df = pd.read_csv(DATA)
y = df["y"].map({"yes": 1, "no": 0})
X = df.drop(columns=["y", "duration", "day"]).replace("unknown", np.nan)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train: {X_train.shape}, Test: {X_test.shape}, "
      f"positive rate train/test: {y_train.mean():.3f} / {y_test.mean():.3f}")

num = X.select_dtypes(include="number").columns.tolist()
cat = X.select_dtypes(exclude="number").columns.tolist()
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
    "LightGBM": LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        random_state=SEED, verbose=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, curves = [], {}
for name, clf in models.items():
    pipe = ImbPipeline([("pre", pre), ("smote", SMOTE(random_state=SEED)), ("clf", clf)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    pred = (p >= 0.5).astype(int)

    # business view: share of all subscribers found when calling the top 20 %
    k = int(0.2 * len(p))
    top = np.argsort(-p)[:k]
    capture = y_test.iloc[top].sum() / y_test.sum()

    rows.append({
        "Model": name,
        "CV ROC-AUC (train, 5-fold)": f"{cv_auc.mean():.3f} ± {cv_auc.std():.3f}",
        "Test ROC-AUC": round(roc_auc_score(y_test, p), 3),
        "Test PR-AUC": round(average_precision_score(y_test, p), 3),
        "Precision (yes)": round(precision_score(y_test, pred), 3),
        "Recall (yes)": round(recall_score(y_test, pred), 3),
        "F1 (yes)": round(f1_score(y_test, pred), 3),
        "Subscribers found in top 20%": f"{capture:.1%}",
    })
    curves[name] = roc_curve(y_test, p)
    print(rows[-1])

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
with open(os.path.join(OUT, "model_comparison.md"), "w") as f:
    f.write(res.to_markdown(index=False))

plt.figure(figsize=(6, 5))
for name, (fpr, tpr, _) in curves.items():
    auc = res.loc[res.Model == name, "Test ROC-AUC"].item()
    plt.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves on held-out test set (20%)")
plt.legend(loc="lower right"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "roc_curves.png"), dpi=150)
print("\n" + res.to_markdown(index=False))
