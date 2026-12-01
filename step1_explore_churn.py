"""Project 3, Step 1: get the data, check its quality, and look for the first patterns.

Data: IBM's public sample dataset about customers of a FICTIONAL telecom company.
Each row is one customer. The column 'Churn' says whether they left (Yes) or stayed (No).
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw charts into files, no pop-up windows
import matplotlib.pyplot as plt
import pandas as pd

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
LOCAL = os.path.join("data", "Telco-Customer-Churn.csv")
os.makedirs("data", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# ---------- 1. LOAD (download once, then reuse the local copy) ----------
if os.path.exists(LOCAL):
    df = pd.read_csv(LOCAL)
    print(f"Loaded local file: {LOCAL}")
else:
    df = pd.read_csv(URL)
    df.to_csv(LOCAL, index=False)
    print(f"Downloaded the dataset and saved it to {LOCAL}")

print(f"\nRows: {len(df)}   Columns: {df.shape[1]}")
print("\nColumns:", ", ".join(df.columns))

# ---------- 2. DATA QUALITY ----------
# TotalCharges arrives as text. Blank cells hide inside it, so convert and count the blanks.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nMissing values per column (only columns with a problem):")
missing = df.isna().sum()
print(missing[missing > 0].to_string() if (missing > 0).any() else "  none")
print(f"Duplicate customer IDs: {df['customerID'].duplicated().sum()}")

blank_rows = df[df["TotalCharges"].isna()]
if len(blank_rows):
    print(f"\nRows with a blank TotalCharges: {len(blank_rows)}. Their tenure values: "
          f"{sorted(blank_rows['tenure'].unique().tolist())}")

# ---------- 3. THE BIG NUMBER: what share of customers left? ----------
df["churned"] = (df["Churn"] == "Yes").astype(int)
rate = df["churned"].mean() * 100
print(f"\nOverall churn rate: {rate:.1f}%  ({df['churned'].sum()} of {len(df)} customers)")

# ---------- 4. FIRST PATTERNS: churn rate inside each group ----------
def churn_by(column):
    return (df.groupby(column)["churned"].mean() * 100).round(1).sort_values(ascending=False)

for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport"]:
    print(f"\nChurn rate (%) by {col}:")
    print(churn_by(col).to_string())

df["tenure_group"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                            labels=["0-12 months", "13-24", "25-48", "49-72"])
print("\nChurn rate (%) by how long the customer has been with us:")
print((df.groupby("tenure_group", observed=True)["churned"].mean() * 100).round(1).to_string())

print("\nAverage monthly charge (stayed vs left):")
print(df.groupby("Churn")["MonthlyCharges"].mean().round(2).to_string())

# ---------- 5. CHARTS ----------
fig, ax = plt.subplots(figsize=(6, 4))
churn_by("Contract").plot(kind="bar", ax=ax, color="#d9534f")
ax.set_ylabel("Churn rate (%)")
ax.set_title("Churn rate by contract type")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/01_churn_by_contract.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
for label, color in [("No", "#5bc0de"), ("Yes", "#d9534f")]:
    ax.hist(df[df["Churn"] == label]["tenure"], bins=24, alpha=0.6, label=f"Churn = {label}", color=color)
ax.set_xlabel("Months with the company")
ax.set_ylabel("Number of customers")
ax.set_title("Months with the company: stayed vs left")
ax.legend()
plt.tight_layout()
plt.savefig("charts/02_tenure_by_churn.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
df.boxplot(column="MonthlyCharges", by="Churn", ax=ax)
ax.set_title("Monthly charges: stayed vs left")
plt.suptitle("")
ax.set_ylabel("Monthly charge")
plt.tight_layout()
plt.savefig("charts/03_monthly_charges_by_churn.png", dpi=150)
plt.close()

print("\nSaved 3 charts in the 'charts' folder.")
