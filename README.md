# Task 1 – Customer Churn Analysis & Exploration

Exploratory data analysis of the public **IBM Telco Customer Churn** dataset (7,043 customers, 21 columns) to find the drivers of attrition.

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebook

## Features
- Dataset ingestion, shape/dtypes, missing-value and duplicate checks, descriptive statistics
- Distribution plots, churn distribution, contract-wise churn, tenure/charges vs churn, service & payment analysis
- Correlation heatmaps (numeric and one-hot encoded features)
- Business takeaway written under every chart (`Customer_Churn_EDA.ipynb`, fully executed)
- All charts exported at 200 dpi to [`images/`](images)

## Data quality
Only `TotalCharges` had issues: 11 blank values, all for customers with `tenure = 0` (not yet billed) → filled with 0.

## Key insights (all computed in the notebook)
| Driver | Evidence |
|---|---|
| Overall churn | 26.5 % (1,869 / 7,043) – imbalanced ≈ 3:1 |
| Contract type | Month-to-month **42.7 %**, 1-year 11.3 %, 2-year 2.8 % |
| Tenure | Churners' median tenure 10 months vs 38; churn 47.4 % in months 0-12 → 9.5 % after month 48 |
| Monthly charges | Median $79.65 (churned) vs $64.43 (retained) |
| Payment method | Electronic check **45.3 %** vs 15-19 % for other methods |
| Internet service | Fiber optic 41.9 % vs DSL 19.0 % |
| Tech support | No support 41.6 % vs 15.2 % with support |
| Correlation with churn | tenure −0.35, MonthlyCharges +0.19, SeniorCitizen +0.15 |

**Recommendations:** move month-to-month users to annual plans, build a first-year onboarding programme, promote auto-pay, bundle tech support for fiber customers.

## Run
```bash
cd task1_churn_eda
jupyter notebook Customer_Churn_EDA.ipynb      # Run All
```
(`build_nb.py` is the generator script used to create the notebook.)

## Charts
![Contract](images/03_contract_vs_churn.png)
![Tenure](images/04_tenure_charges_vs_churn.png)
![Heatmap](images/08_correlation_heatmap_top_features.png)
