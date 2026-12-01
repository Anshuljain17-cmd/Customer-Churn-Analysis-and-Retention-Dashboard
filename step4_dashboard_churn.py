"""Project 3, Step 4: an interactive churn dashboard for a retention team.

Reads the files made in Step 3:  customer_risk_scores.csv  and  call_list.csv
Run with:  streamlit run step4_dashboard.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

SEGMENTS = ["Low", "Medium", "High"]
RED, BLUE = "#d9534f", "#5bc0de"


@st.cache_data
def load_scores():
    df = pd.read_csv("customer_risk_scores.csv")
    df["tenure_group"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                                labels=["0-12 months", "13-24", "25-48", "49-72"])
    return df


@st.cache_data
def load_call_list():
    return pd.read_csv("call_list.csv")


def churn_by(df, column, sort_values=True):
    """Churn rate (%) inside each group of a column."""
    s = (df.groupby(column, observed=True)["churned"].mean() * 100).round(1)
    return s.sort_values(ascending=False) if sort_values else s


def campaign_curve(df, contact_cost, save_rate, margin):
    """Net benefit if we contact the riskiest 1, 2, 3 ... N customers (looking back at real outcomes)."""
    ranked = df.sort_values("risk", ascending=False).reset_index(drop=True)
    value_if_saved = ranked["MonthlyCharges"] * 12 * margin
    saved = (ranked["churned"] * value_if_saved).cumsum() * save_rate
    n = np.arange(1, len(ranked) + 1)
    return n, (saved - contact_cost * n).to_numpy(), ranked["churned"].cumsum().to_numpy()


def campaign_summary(df, n_contacted, contact_cost, save_rate, margin):
    n, net, reached = campaign_curve(df, contact_cost, save_rate, margin)
    overall = df["churned"].mean()
    hit = reached[n_contacted - 1] / n_contacted
    return {
        "churners_reached": int(reached[n_contacted - 1]),
        "share_of_churners": reached[n_contacted - 1] / df["churned"].sum(),
        "hit_rate": hit,
        "lift": hit / overall,
        "net_benefit": float(net[n_contacted - 1]),
        "best_n": int(n[int(np.argmax(net))]),
        "best_net": float(net.max()),
    }


def bar_chart(series, title, color=RED, horizontal=False, average=None):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = [str(i) for i in series.index]
    if horizontal:
        ax.barh(labels, series.values, color=color)
        ax.invert_yaxis()
        ax.set_xlabel("Churn rate (%)")
        if average is not None:
            ax.axvline(average, color="black", linestyle="--", linewidth=1)
    else:
        ax.bar(labels, series.values, color=color)
        ax.set_ylabel("Churn rate (%)")
        if average is not None:
            ax.axhline(average, color="black", linestyle="--", linewidth=1)
    ax.set_title(title)
    plt.tight_layout()
    return fig


def show(fig):
    """Show a matplotlib figure in Streamlit, then close it so memory does not build up."""
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📉", layout="wide")
    st.title("📉 Customer Churn Dashboard")
    st.caption("Public IBM sample data about a FICTIONAL telecom company. Risk scores come from a logistic "
               "regression, scored out-of-fold so no customer is scored by a model that saw them. "
               "Money figures are illustrative assumptions you can change.")

    df, call_list = load_scores(), load_call_list()
    overall = df["churned"].mean() * 100

    overview, who, planner, calls = st.tabs(
        ["Overview", "Who churns", "Campaign planner", "Call list"])

    # ---------------- OVERVIEW ----------------
    with overview:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers", f"{len(df):,}")
        c2.metric("Churn rate", f"{overall:.1f}%")
        c3.metric("High-risk, still active", f"{((df['segment'] == 'High') & (df['churned'] == 0)).sum():,}")
        c4.metric("Model ROC AUC (out-of-fold)", f"{roc_auc_score(df['churned'], df['risk']):.3f}")

        left, right = st.columns(2)
        with left:
            seg = churn_by(df, "segment", sort_values=False).reindex(SEGMENTS)
            show(bar_chart(seg, "Actual churn rate by risk segment", average=overall))
        with right:
            dec = churn_by(df, "decile", sort_values=False)
            show(bar_chart(dec, "Actual churn rate by risk decile (10 = riskiest)", average=overall))
        top = dec.loc[dec.index.max()]
        st.info(f"The riskiest 10% of customers churn at {top:.1f}%, about {top / overall:.1f}x the "
                f"{overall:.1f}% average. Segments: Low is below 0.3, Medium is 0.3 to 0.6, High is above 0.6 "
                f"on the risk score. Treat the score as a ranking, not a probability.")

    # ---------------- WHO CHURNS ----------------
    with who:
        column = st.selectbox("Break churn down by:", ["Contract", "tenure_group", "InternetService",
                                                       "PaymentMethod", "TechSupport"])
        s = churn_by(df, column, sort_values=(column != "tenure_group"))
        a, b = st.columns([2, 1])
        with a:
            show(bar_chart(s, f"Churn rate by {column}", horizontal=True, average=overall))
        with b:
            counts = df.groupby(column, observed=True).size().rename("customers")
            st.dataframe(pd.concat([s.rename("churn %"), counts], axis=1), width="stretch")
        st.caption("These are associations in this dataset, not proven causes.")

    # ---------------- CAMPAIGN PLANNER ----------------
    with planner:
        st.write("How many of the riskiest customers should the team contact? "
                 "This looks back at what really happened to those customers.")
        a, b, c = st.columns(3)
        contact_cost = a.number_input("Cost per contact (assumption)", 0.0, 500.0, 10.0, 1.0)
        save_rate = b.slider("Share of would-be leavers saved (assumption)", 0.05, 0.9, 0.30, 0.05)
        margin = c.slider("Profit margin on revenue (assumption)", 0.05, 0.9, 0.30, 0.05)
        n_contact = st.slider("Customers the team can contact", 50, len(df), 1000, 50)

        r = campaign_summary(df, n_contact, contact_cost, save_rate, margin)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Real leavers reached", f"{r['churners_reached']:,}")
        m2.metric("Share of all leavers", f"{r['share_of_churners'] * 100:.0f}%")
        m3.metric("Hit rate", f"{r['hit_rate'] * 100:.0f}%", f"{r['lift']:.1f}x random calling", delta_color="off")
        m4.metric("Net benefit (illustrative)", f"{r['net_benefit']:,.0f}")

        n, net, _ = campaign_curve(df, contact_cost, save_rate, margin)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(n, net, color=RED)
        ax.axvline(n_contact, color="black", linestyle="--", label=f"Selected: {n_contact:,}")
        ax.axvline(r["best_n"], color="green", linestyle=":", label=f"Best under these assumptions: {r['best_n']:,}")
        ax.set_xlabel("Customers contacted (riskiest first)")
        ax.set_ylabel("Net benefit")
        ax.legend()
        plt.tight_layout()
        show(fig)
        st.warning("The money figures depend entirely on the assumptions above. A real company would measure "
                   "the save rate with a small pilot (an A/B test) before trusting them.")

    # ---------------- CALL LIST ----------------
    with calls:
        st.write("Current customers (who have not left), riskiest first, with plain-English reasons.")
        a, b = st.columns(2)
        contracts = a.multiselect("Contract", sorted(call_list["Contract"].unique()),
                                  default=sorted(call_list["Contract"].unique()))
        min_risk = b.slider("Minimum risk score", 0.0, 1.0, 0.7, 0.05)
        view = call_list[call_list["Contract"].isin(contracts) & (call_list["risk"] >= min_risk)]
        st.write(f"{len(view)} customers match.")
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("Download this list (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="call_list.csv", mime="text/csv")

    with st.expander("About this project and its limits"):
        st.markdown(
            "- Data: IBM's public sample dataset about a fictional telecom company (7,043 customers).\n"
            "- Model: logistic regression, chosen over a random forest because they scored the same and it is easier to explain.\n"
            "- Risk scores are out-of-fold, so they are honest, but they are a ranking and not exact probabilities.\n"
            "- Cost-benefit figures are illustrative assumptions, not real company numbers.\n"
            "- A real deployment would need a pilot to measure the save rate, a fairness review of the features used, "
            "and regular re-training.")


if __name__ == "__main__":
    main()
