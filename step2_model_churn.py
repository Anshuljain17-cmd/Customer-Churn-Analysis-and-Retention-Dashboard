"""Project 3, Step 2: build models that predict churn, and test them HONESTLY.

Plan:
1. Clean the data and split it: 80% for training, 20% locked away as the final exam.
2. Compare 3 models using cross-validation on the training part only.
3. Take the winner, take the final exam ONCE, and look at the results from a business view.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- 1. LOAD AND CLEAN ----------
df = pd.read_csv("data/Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
# The blank TotalCharges rows are customers with tenure 0: they have never been billed.
# So filling with 0 is logical. (A decision worth writing in your README.)
df["TotalCharges"] = df["TotalCharges"].fillna(0)

y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["customerID", "Churn"])  # the ID is just a label, not a pattern

numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
category_cols = [c for c in X.columns if c not in numeric_cols]

# ---------- 2. SPLIT: the test set is a final exam we do not peek at ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)  # stratify keeps the churn share equal
print(f"Training customers: {len(X_train)}   Test customers (locked away): {len(X_test)}")
print(f"Churn rate: train {y_train.mean()*100:.1f}%   test {y_test.mean()*100:.1f}%")

# Models need numbers. Scale the numeric columns, and turn text categories into 0/1 columns.
preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), category_cols),
])

models = {
    "Baseline (always predict 'stays')": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
        random_state=42, n_jobs=-1),
}
pipelines = {name: Pipeline([("prep", preprocess), ("model", m)]) for name, m in models.items()}

# ---------- 3. COMPARE MODELS WITH CROSS-VALIDATION (training data only) ----------
# Cross-validation: split the training data into 5 parts, train on 4, test on the 1 left out,
# repeat 5 times. It gives a fairer score than a single lucky or unlucky split.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\nCross-validated ROC AUC on the training data (0.5 = guessing, 1.0 = perfect):")
scores = {}
for name, pipe in pipelines.items():
    s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    scores[name] = s.mean()
    print(f"  {name:<36} {s.mean():.3f}  (+/- {s.std():.3f})")

best_name = max(scores, key=scores.get)
print(f"\nBest model by cross-validation: {best_name}")

# ---------- 4. THE FINAL EXAM: take the test set ONCE ----------
best = pipelines[best_name].fit(X_train, y_train)
proba = best.predict_proba(X_test)[:, 1]  # each customer's estimated chance of leaving
print(f"\nTEST ROC AUC: {roc_auc_score(y_test, proba):.3f}")

# The accuracy trap: a model that says "nobody leaves" is right about this often.
baseline_acc = 1 - y_test.mean()
print(f"Accuracy of the do-nothing baseline: {baseline_acc*100:.1f}%  <- why accuracy alone misleads")

pred = (proba >= 0.5).astype(int)
print("\nAt the default 50% cut-off:")
print(classification_report(y_test, pred, target_names=["stays", "churns"], digits=3))
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print(f"Confusion matrix: caught {tp} churners, missed {fn} churners, "
      f"flagged {fp} customers who would have stayed, correctly ignored {tn}.")

# ---------- 5. THE BUSINESS VIEW: choose how many customers to contact ----------
print("\nWhat if the retention team contacts everyone above a risk cut-off?")
print(f"{'cut-off':>8} {'contacted':>10} {'real churners reached':>22} {'% of all churners caught':>26} {'hit rate':>9}")
total_churners = int(y_test.sum())
for cutoff in [0.3, 0.4, 0.5, 0.6, 0.7]:
    flagged = proba >= cutoff
    hits = int((flagged & (y_test.values == 1)).sum())
    n = int(flagged.sum())
    print(f"{cutoff:>8.1f} {n:>10} {hits:>22} {hits/total_churners*100:>25.1f}% {hits/max(n,1)*100:>8.1f}%")

# ---------- 6. CHART AND SAVED MODEL ----------
fig, ax = plt.subplots(figsize=(6, 5))
for name, pipe in pipelines.items():
    p = pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, p):.2f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False alarm rate (stayers wrongly flagged)")
ax.set_ylabel("Churners caught")
ax.set_title("ROC curves on the held-out test set")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("charts/04_roc_curves.png", dpi=150)
plt.close()

joblib.dump(pipelines[best_name].fit(X_train, y_train), "model.joblib")
print("\nSaved: charts/04_roc_curves.png and model.joblib")
