"""Project 3, Step 3: turn the model into something a retention team can use.

1. Honest risk scores for every customer (each score comes from a model that never saw that customer).
2. Do higher scores really mean higher churn? (segments and deciles)
3. What drives churn? (logistic regression odds ratios)
4. A cost-benefit estimate to choose a cut-off. The money numbers are ASSUMPTIONS: change them below.
5. A call list of current customers, with plain-English reasons.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- ASSUMPTIONS (illustrative, not real company numbers: change them and re-run) ----------
CONTACT_COST = 10     # cost of one retention contact (call time + offer admin), in currency units
SAVE_RATE = 0.30      # share of would-be leavers who stay after being contacted
MARGIN = 0.30         # share of revenue that is profit
MONTHS = 12           # value of a saved customer = monthly charge x 12 months x margin

# ---------- LOAD AND CLEAN (same choices as Step 2) ----------
df = pd.read_csv("data/Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["customerID", "Churn"])
numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
category_cols = [c for c in X.columns if c not in numeric_cols]

preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), category_cols),
])
pipe = Pipeline([("prep", preprocess),
                 ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])

# ---------- 1. HONEST RISK SCORES (out-of-fold) ----------
# Each customer is scored by a model trained on the OTHER 80% of customers.
# Scoring customers with a model that already saw them would flatter the results.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
risk = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
df["risk"] = risk
df["churned"] = y

# class_weight="balanced" pushes scores upward, so treat them as a RANKING, not a true probability.
# The honest check is: how many customers in each risk group really churned?
df["segment"] = pd.cut(df["risk"], bins=[-0.01, 0.3, 0.6, 1.01], labels=["Low", "Medium", "High"])
print("PART 1: do higher risk scores really mean more churn?\n")
seg = df.groupby("segment", observed=True).agg(
    customers=("churned", "size"), actual_churn_pct=("churned", lambda s: round(s.mean() * 100, 1)))
print(seg.to_string())

df["decile"] = pd.qcut(df["risk"].rank(method="first"), 10, labels=False) + 1  # 10 = highest risk
dec = (df.groupby("decile")["churned"].mean() * 100).round(1)
overall = y.mean() * 100
print(f"\nChurn rate (%) by risk decile (10 = riskiest 10% of customers), overall {overall:.1f}%:")
print(dec.to_string())
print(f"Top decile is {dec.loc[10] / overall:.1f}x the average churn rate.")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(dec.index, dec.values, color="#d9534f")
ax.axhline(overall, color="black", linestyle="--", label=f"Average churn {overall:.1f}%")
ax.set_xlabel("Risk decile (10 = highest predicted risk)")
ax.set_ylabel("Actual churn rate (%)")
ax.set_title("Actual churn rate by predicted-risk decile")
ax.legend()
plt.tight_layout()
plt.savefig("charts/05_churn_by_risk_decile.png", dpi=150)
plt.close()

# ---------- 2. WHAT DRIVES CHURN? ----------
fitted = pipe.fit(X, y)
names = [n.split("__", 1)[1] for n in fitted.named_steps["prep"].get_feature_names_out()]
coefs = fitted.named_steps["model"].coef_[0]
drivers = pd.DataFrame({"feature": names, "coefficient": coefs, "odds_ratio": np.exp(coefs)})
drivers = drivers.sort_values("coefficient")
print("\nPART 2: what pushes churn up or down (odds ratio above 1 = more churn, below 1 = less)")
print("Numeric columns are scaled: 'per 1 standard deviation'. Treat as direction, not exact size.\n")
print("Top 8 factors associated with MORE churn:")
print(drivers.tail(8).iloc[::-1][["feature", "odds_ratio"]].round(2).to_string(index=False))
print("\nTop 8 factors associated with LESS churn:")
print(drivers.head(8)[["feature", "odds_ratio"]].round(2).to_string(index=False))

show = pd.concat([drivers.head(8), drivers.tail(8)])
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(show["feature"], show["coefficient"],
        color=["#5bc0de" if c < 0 else "#d9534f" for c in show["coefficient"]])
ax.set_xlabel("Effect on churn (log-odds): right = more churn, left = less churn")
ax.set_title("Strongest churn drivers (logistic regression)")
plt.tight_layout()
plt.savefig("charts/06_top_drivers.png", dpi=150)
plt.close()

# ---------- 3. COST-BENEFIT: how many customers should we contact? ----------
df["value_if_saved"] = df["MonthlyCharges"] * MONTHS * MARGIN


def net_benefit(cutoff, save_rate=SAVE_RATE):
    contacted = df[df["risk"] >= cutoff]
    saved_value = save_rate * contacted.loc[contacted["churned"] == 1, "value_if_saved"].sum()
    return saved_value - CONTACT_COST * len(contacted), len(contacted)


cutoffs = np.round(np.arange(0.1, 0.91, 0.05), 2)
rows = []
for c in cutoffs:
    nb, n = net_benefit(c)
    rows.append({"cutoff": c, "contacted": n, "net_benefit": round(nb)})
cb = pd.DataFrame(rows)
cb.to_csv("cutoff_analysis.csv", index=False)
best = cb.loc[cb["net_benefit"].idxmax()]
contact_all, n_all = net_benefit(0.0)

print("\nPART 3: cost-benefit (ILLUSTRATIVE: assumptions are "
      f"contact cost {CONTACT_COST}, save rate {SAVE_RATE:.0%}, margin {MARGIN:.0%}, {MONTHS} months)\n")
print(cb[cb["cutoff"].isin([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])].to_string(index=False))
print(f"\nBest cut-off under these assumptions: {best['cutoff']:.2f} "
      f"(contact {int(best['contacted'])} customers, net benefit {best['net_benefit']:,.0f})")
print(f"Contacting EVERY customer instead: net benefit {contact_all:,.0f}")

print("\nHow the best cut-off changes if the offer works better or worse (sensitivity):")
for sr in [0.1, 0.2, 0.3, 0.5]:
    results = [(c, *net_benefit(c, sr)) for c in cutoffs]
    c_best, nb_best, n_best = max(results, key=lambda r: r[1])
    print(f"  save rate {sr:.0%}: best cut-off {c_best:.2f}, contact {n_best}, net benefit {nb_best:,.0f}")

# ---------- 4. CALL LIST: CURRENT customers, riskiest first, with reasons ----------
def reasons(r):
    why = []
    if r["Contract"] == "Month-to-month":
        why.append("month-to-month contract")
    if r["tenure"] <= 12:
        why.append(f"new customer ({int(r['tenure'])} months)")
    if r["InternetService"] == "Fiber optic":
        why.append("fibre optic plan")
    if r["PaymentMethod"] == "Electronic check":
        why.append("pays by electronic check")
    if r["TechSupport"] == "No" and r["InternetService"] != "No":
        why.append("no tech support")
    if r["MonthlyCharges"] >= 70:
        why.append(f"high monthly charge ({r['MonthlyCharges']:.0f})")
    return "; ".join(why)


current = df[df["churned"] == 0].copy()  # customers who have NOT left yet
current["reasons"] = current.apply(reasons, axis=1)
call_cols = ["customerID", "risk", "segment", "tenure", "Contract", "MonthlyCharges", "reasons"]
call_list = current.sort_values("risk", ascending=False)[call_cols].head(1000)
call_list["risk"] = call_list["risk"].round(3)
call_list.to_csv("call_list.csv", index=False)

df[["customerID", "risk", "segment", "decile", "churned", "Contract", "tenure",
    "MonthlyCharges", "InternetService", "PaymentMethod", "TechSupport"]].to_csv(
    "customer_risk_scores.csv", index=False)

print(f"\nPART 4: call list (current customers only). Top 5 of {len(call_list)}:")
print(call_list.head(5)[["customerID", "risk", "reasons"]].to_string(index=False))
print("\nSaved: customer_risk_scores.csv, call_list.csv, cutoff_analysis.csv, "
      "charts/05_churn_by_risk_decile.png, charts/06_top_drivers.png")
