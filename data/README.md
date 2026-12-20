# Dataset

**IBM Telco Customer Churn** (IBM Cognos Analytics 11.1.3+ base samples), as published on Kaggle.

| Item | Value |
|---|---|
| Public link | https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset |
| Original publisher | IBM — https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113 |
| File used | `Telco_customer_churn.xlsx` (one sheet), downloaded 12 October 2026 |
| SHA-256 | `1bcbc0ccc9b352175216979102628e579cfbde2c3ff57b005de168a433122640` |
| Size | 7,043 rows × 33 columns, one row per customer |
| Target | `Churn Label` (Yes = left this quarter, No = stayed); 1,869 Yes (26.5%), 5,174 No (73.5%) |
| Nature | Sample data describing a **fictional** telecom company in California, one quarter |

## Why the file is not in this repository

Neither IBM's page nor the Kaggle page states a licence that clearly allows
redistribution, so we link to the source instead of re-hosting the file.

## How to get it

Either run

```bash
python scripts/00_download_data.py
```

or download it by hand from the Kaggle link above and save it as

```
data/raw/Telco_customer_churn.xlsx
```

To check that you have the same file as we used:

```bash
# Windows
certutil -hashfile data\raw\Telco_customer_churn.xlsx SHA256
# Linux (on macOS: shasum -a 256)
sha256sum data/raw/Telco_customer_churn.xlsx
```

`scripts/00_download_data.py` makes the same check, for a new download and for a file that is already there.

## Columns

| Group | Columns | Used as predictor? |
|---|---|---|
| Identifiers and location | CustomerID, Count, Country, State, City, Zip Code, Lat Long, Latitude, Longitude | No (no behavioural meaning) |
| Demographics | Partner, Dependents | Yes |
| Demographics | Gender, Senior Citizen | No: left out of the model (no measurable gain); used for the EDA and the fairness check |
| Services | Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies | Yes |
| Account and billing | Tenure Months, Contract, Paperless Billing, Payment Method, Total Charges | Yes |
| Account and billing | Monthly Charges | No: almost exactly the sum of the service prices (R² 0.999); used for the EDA only |
| Churn outcome | Churn Label (target), Churn Value, Churn Score, CLTV, Churn Reason | No (target or leakage) |

## Known data-quality issues

* `Total Charges` is stored as text and is blank for 11 customers whose tenure is 0.
  They have not been billed yet, so the pipeline sets their total to 0.
* `Churn Reason` is empty for every customer who stayed (by design).
* No duplicate customer IDs. 40 rows share identical values on all 19 candidate attributes with
  another row, and 75 on the 16 attributes the model uses (plausible for simple plans); they are kept.
