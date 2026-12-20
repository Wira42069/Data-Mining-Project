# Demo Video Script (under 5 minutes)

Narrated walkthrough for the demo video (the guideline asks for **less than 5 minutes**): about
1 minute 45 seconds on the architecture, then about 3 minutes in the app. Every number comes from
`reports/test_results.json` and `reports/tables/`. Record at 1080p.

**Before recording**

1. Open the deployed app (or `streamlit run app/streamlit_app.py`) and score one customer once so
   the model is cached.
2. Close notifications; zoom the browser to 110–125% so text is readable.
3. Fill in the group number below and decide who speaks each part.

---

## 0:00 – 0:25 · Problem

> "Hi, we are Group ___. Our case is a fictional telecom company: last quarter 1,869 of 7,043
> customers left, 26.5%. We built a data mining system that predicts which customers will churn,
> gives a calibrated probability, and explains each prediction."

## 0:25 – 1:05 · Data and pipeline (KDD)

> "We followed the KDD process. We removed IDs, location fields and four columns that leak the
> answer, like the churn score. We also dropped the monthly bill, because the services explain it
> almost perfectly, R-squared 0.999, and we kept gender and senior status out of the model and used
> them only for a fairness check. We engineered two features inside the pipeline: the number of
> add-ons and whether the customer is new. Then we split the data 60, 20, 20: training for model
> comparison, validation for calibration and the threshold, and a test set we scored only once."

## 1:05 – 1:45 · Models and results

> "Because only a quarter of customers churn, accuracy is misleading, so we froze PR-AUC as our
> metric before tuning. We compared 11 variants: six models, each with and without class weights,
> on the same five folds. XGBoost scored 0.699 and Random Forest with class weights 0.694. That is
> within our frozen tie margin, so the rule chose the more interpretable Random Forest.
> On the 1,409 unseen test customers it reached PR-AUC 0.67 and ROC-AUC 0.85, with F1 0.62.
> Its probabilities are well calibrated: the calibration error is just 1.4 points. An honest
> finding: plain Logistic Regression reaches PR-AUC 0.66 on test, so on this data the signal is
> mostly simple."

## 1:45 – 4:30 · Live demo

1. **Score one customer.** Choose *Profile A – new fibre customer*.
   > "This customer is three months in, month-to-month, on fibre, paying by electronic check. The
   > model gives a 73% churn probability, High risk, above our decision threshold of 38%, which
   > maximises F1 on the validation set. The chart shows the risk drivers from SHAP: orange bars push
   > the score up, blue bars pull it down. Contract, services and tenure matter most. These are the
   > model's associations, not proven causes."
2. Change **Contract** to *Two year* and **Payment Method** to *Credit card (automatic)*.
   > "With a two-year contract and automatic payment, the probability drops to 19%, Low risk."
   > *(Switch the two fields back.)*
3. Switch to *Profile B – loyal DSL customer*.
   > "A five-year customer on a two-year DSL contract scores under 1%. There is no gender or age
   > field: the model does not use them, and the precision and recall did not differ significantly
   > between men and women or by senior status."
4. **Score a customer list.** Click *Load the example list (25 hypothetical customers)*.
   > "We can also upload a CSV or Excel file. The app validates every column and value and names the
   > rows to fix. Here 6 customers are High risk, and because the probabilities are calibrated,
   > their sum, 5.6, is the expected number of churners in this list."
5. **Model evaluation.** Show the test metrics and the cross-validation table.
   > "The last tab shows the test results with 95% confidence intervals, the baselines, and all 11
   > variants from cross-validation, so anyone can check our work."

## 4:30 – 4:55 · Limitations and close

> "Limits: the data is fictional, from one quarter, with no time dimension, and ranking quality is
> lower for senior citizens. Thank you."

---

**Checklist after recording:** under 5 minutes, audio clear, app text readable, no personal data on
screen, video uploaded with public (no-login) access, and the link added to the final slide.
