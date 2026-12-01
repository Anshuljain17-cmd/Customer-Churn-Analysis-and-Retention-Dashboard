# Customer Churn Analysis and Retention Dashboard

Find out which telecom customers are most likely to leave, why, and how many to contact first. Includes honest model testing, a risk ranking, a campaign planner and a call list.

> Built on IBM's public sample dataset about a **fictional** telecom company (7,043 customers).The raw dataset is downloaded by the script. Small output files (risk scores, call list, cut-off analysis) are included so the dashboard runs without re-running every step. All money figures in the planner are illustrative assumptions.

## The business problem
A telecom company loses customers every month. Winning a new customer usually costs more than keeping an existing one, so a retention team wants a short list of customers who are likely to leave, the reasons, and an idea of how many calls are worth making.

## Demo
![Overview](screenshots/01-overview.png)
![Who churns](screenshots/02-who-churns.png)
![Campaign planner](screenshots/03-campaign-planner.png)
![Call list](screenshots/04-call-list.png)

## What I found
- Overall churn is **26.5%** (1,869 of 7,043 customers).
- Month-to-month contracts churn at **42.7%**, one-year contracts at 11.3% and two-year contracts at 2.8%.
- Customers in their first 12 months churn at **47.4%**, falling to 9.5% after 48 months.
- Fibre optic customers (41.9%), electronic check payers (45.3%) and customers without tech support (41.6%) also churn more.
- These are associations in this dataset, not proven causes.

## How the model was built and tested
1. **Cleaning:** 11 blank `TotalCharges` values all belong to customers with tenure 0 (never billed), so they were filled with 0. No duplicate customer IDs.
2. **Honest split:** 80% for training and 20% locked away as a final exam (stratified, so the churn share is equal in both).
3. **Three models compared by 5-fold cross-validation on training data only:**
   - A do-nothing baseline: ROC AUC 0.500
   - Logistic regression: **0.846**
   - Random forest: 0.845
4. **Chosen model:** logistic regression, because the two tied and it is easier to explain.
5. **Final exam, taken once:** test ROC AUC **0.842**, very close to the cross-validated score, so there is no sign of overfitting.

### Why accuracy alone is misleading
A model that says "nobody leaves" is right 73.5% of the time. The chosen model's accuracy is 73.8%, so accuracy says little. What matters is who it catches. At the default 50% cut-off:
- **Recall 78.3%:** it flagged 293 of the 374 customers who really left.
- **Precision 50.4%:** about half of the customers flagged would have left anyway.

### Does the risk ranking work?
Every customer was scored by a model that never saw them (out-of-fold scoring). Actual churn then rises steadily with predicted risk:
- Low risk segment: 4.8% churn. Medium: 23.3%. High: 56.1%.
- From the lowest to the highest decile: 1.1% up to **76.3%**, about **2.9 times** the average.
- Compared with contacting customers at random, contacting the riskiest customers reaches about **1.9 to 2.3 times** more real leavers, depending on the cut-off.
- Scores use class weighting, so treat them as a ranking, not as exact probabilities.

## The dashboard
Four tabs:
- **Overview:** customers, churn rate, high-risk customers who are still active (1,037), out-of-fold AUC, and segment and decile charts
- **Who churns:** churn rate by contract, tenure group, internet service, payment method or tech support
- **Campaign planner:** choose how many customers the team can contact and change the cost, save-rate and margin assumptions. Example from a look-back on historical outcomes: contacting the top 1,000 reaches 711 real leavers (38% of all leavers, a 71% hit rate, 2.7 times random calling).
- **Call list:** active customers ranked by risk, filterable and downloadable as CSV. The "reasons" are plain rules describing each customer's profile (for example, month-to-month contract, no tech support). They are not model explanations.

## Cost-benefit and why the money figures are only illustrative
The planner uses invented assumptions: a contact cost of 10, a 30% save rate, a 30% margin and 12 months of value. The best number of customers to contact depends heavily on them. In the sensitivity check, the best cut-off moved from about 0.65 (10% save rate) to about 0.15 (50% save rate). A real company would measure the save rate with a small pilot (an A/B test) before trusting any money figure. The ranking is the reliable result. The money figures are not.

## Limitations
- The data is a public sample snapshot of a fictional company, with no dates, so the model could not be tested forward in time.
- Several features overlap (for example, tenure, monthly charges and total charges), so individual driver coefficients should be read as direction, not exact effects.
- The campaign planner is a look-back on historical outcomes. It assumes the model would have found the same customers in advance.
- The dataset includes demographic fields (gender, senior citizen, partner, dependents). A real deployment would need a fairness review of whether such features should be used for targeting.
- The call list shows who is likely to leave, not who would respond to an offer. Those are different questions.

## Next steps
- Run a pilot to measure the real save rate
- Test whether removing demographic features changes performance
- Add uplift modelling (who responds to a retention offer, not just who leaves)
- Check probability calibration, and validate on later time periods
- Deploy the dashboard online

## Tech stack
Python, pandas, scikit-learn (logistic regression, random forest, cross-validation), Matplotlib, Streamlit.

## Run it yourself
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python step1_explore_churn.py
python step2_model_churn.py
python step3_insights_churn.py
streamlit run step4_dashboard_churn.py
```
Step 1 downloads the public dataset into a `data` folder. No API key is needed.

## Files
- `step1_explore_churn.py`: loads the data, checks quality, first patterns and charts
- `step2_model_churn.py`: compares models and tests them on held-out data
- `step3_insights_churn.py`: out-of-fold risk scores, drivers, cost-benefit and the call list
- `step4_dashboard_churn.py`: the Streamlit dashboard
- `charts/`: charts produced by the scripts
- `screenshots/`: dashboard screenshots

## Data credit
IBM's public Telco customer churn sample dataset (fictional company).


## Project links
- GitHub repository: https://github.com/Anshuljain17-cmd/Customer-Churn-Analysis-and-Retention-Dashboard
- Portfolio: https://anshuljain17-cmd.github.io/Anshuljain.github.io/
- LinkedIn: https://www.linkedin.com/in/anshul-jain-4a3505329/
