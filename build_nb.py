import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s)); code=lambda s:C.append(nbf.v4.new_code_cell(s))
md("""# Task 1 — Customer Churn Analysis & Exploration
**CodeNova AI/ML Internship – Batch 02**

**Dataset:** IBM Telco Customer Churn (public, 7,043 customers, 21 columns).
**Goal:** find the main statistical drivers of customer attrition and turn them into retention actions.""")
code("""import os, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams.update({'figure.dpi':110,'axes.titlesize':14,'axes.labelsize':12})
os.makedirs('images', exist_ok=True)
URL = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
PATH = 'data/Telco-Customer-Churn.csv'
df = pd.read_csv(PATH if os.path.exists(PATH) else URL)
def save(name): plt.savefig(f'images/{name}.png', dpi=200, bbox_inches='tight')""")
md("## 1. Dataset ingestion & statistical profiling")
code("""print('Shape:', df.shape)
df.head()""")
code("""df.info()""")
code("""# TotalCharges is stored as text because 11 rows contain a blank string
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].str.strip(), errors='coerce')
print('Missing values per column:'); print(df.isna().sum()[df.isna().sum()>0])
print('\\nRows with missing TotalCharges (all have tenure = 0, i.e. brand-new customers):')
print(df.loc[df.TotalCharges.isna(), ['customerID','tenure','MonthlyCharges','Churn']])
print('\\nDuplicate customerIDs:', df.customerID.duplicated().sum())""")
md("""**Data-quality findings:** only `TotalCharges` has missing values (11 rows, 0.16 %). All of them have `tenure = 0`, so the customer has not been billed yet – the correct fix is to set them to **0**, not to drop or mean-impute. There are no duplicate customers.""")
code("""df['TotalCharges'] = df['TotalCharges'].fillna(0)
df['ChurnFlag'] = (df['Churn']=='Yes').astype(int)
df.describe().T""")
code("""df.describe(include='object').T""")
md("## 2. Distributions of numeric features")
code("""fig, ax = plt.subplots(1,3, figsize=(16,4.5))
for a,c in zip(ax,['tenure','MonthlyCharges','TotalCharges']):
    sns.histplot(df[c], bins=30, kde=True, ax=a, color='steelblue')
    a.set_title(f'Distribution of {c}'); a.set_xlabel(c); a.set_ylabel('Number of customers')
plt.tight_layout(); save('01_numeric_distributions'); plt.show()""")
md("""**Takeaway:** `tenure` is bimodal – a large group of customers is brand new (0-5 months) and another large group is loyal (≈70 months). `TotalCharges` is heavily right-skewed because it grows with tenure. The first months are where the customer base is most volatile.""")
md("## 3. Churn distribution")
code("""counts = df['Churn'].value_counts()
print(counts, '\\nChurn rate: %.2f%%' % (df.ChurnFlag.mean()*100))
fig, ax = plt.subplots(1,2, figsize=(11,4.5))
sns.countplot(x='Churn', data=df, ax=ax[0], palette=['#4c9f70','#d9534f'])
ax[0].set_title('Churn Distribution (count)'); ax[0].set_xlabel('Churned?'); ax[0].set_ylabel('Number of customers')
for p in ax[0].patches: ax[0].annotate(int(p.get_height()), (p.get_x()+p.get_width()/2, p.get_height()), ha='center', va='bottom')
ax[1].pie(counts, labels=counts.index, autopct='%1.1f%%', colors=['#4c9f70','#d9534f'], startangle=90)
ax[1].set_title('Churn Share')
plt.tight_layout(); save('02_churn_distribution'); plt.show()""")
md("""**Takeaway:** **26.5 %** of customers (1,869 of 7,043) churned. The classes are imbalanced (≈ 3 : 1), so *accuracy alone* would be misleading in any later predictive model – use recall/F1/ROC-AUC. Roughly 1 in 4 customers is lost, which is a serious revenue leak.""")
md("## 4. Contract type vs churn")
code("""ct = df.groupby('Contract')['ChurnFlag'].agg(['mean','count']).rename(columns={'mean':'churn_rate'})
print(ct)
fig, ax = plt.subplots(1,2, figsize=(13,4.8))
order=['Month-to-month','One year','Two year']
sns.barplot(x='Contract', y='ChurnFlag', data=df, order=order, ax=ax[0], palette='viridis', errorbar=None)
ax[0].set_title('Churn Rate by Contract Type'); ax[0].set_ylabel('Churn rate'); ax[0].set_xlabel('Contract type'); ax[0].set_ylim(0,0.55)
for p in ax[0].patches: ax[0].annotate(f'{p.get_height():.1%}', (p.get_x()+p.get_width()/2, p.get_height()), ha='center', va='bottom')
sns.countplot(x='Contract', hue='Churn', data=df, order=order, ax=ax[1], palette=['#4c9f70','#d9534f'])
ax[1].set_title('Customers by Contract and Churn'); ax[1].set_ylabel('Number of customers'); ax[1].set_xlabel('Contract type'); ax[1].legend(title='Churned')
plt.tight_layout(); save('03_contract_vs_churn'); plt.show()""")
md("""**Takeaway:** Contract type is the strongest categorical driver. Month-to-month customers churn at **42.7 %**, one-year at **11.3 %**, two-year at only **2.8 %** – a ~15× difference. Month-to-month also holds the most customers (3,875), so it is where most churners come from.
**Action:** offer discounts / free upgrades for moving month-to-month customers to a 1-year plan, especially after month 3-6.""")
md("## 5. Tenure & monthly charges vs churn")
code("""print(df.groupby('Churn')[['tenure','MonthlyCharges','TotalCharges']].median())
fig, ax = plt.subplots(1,3, figsize=(17,4.8))
sns.boxplot(x='Churn', y='tenure', data=df, ax=ax[0], palette=['#4c9f70','#d9534f']); ax[0].set_title('Tenure vs Churn'); ax[0].set_ylabel('Tenure (months)')
sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=ax[1], palette=['#4c9f70','#d9534f']); ax[1].set_title('Monthly Charges vs Churn'); ax[1].set_ylabel('Monthly charges ($)')
df['TenureBand']=pd.cut(df.tenure,[-1,12,24,48,72],labels=['0-12','13-24','25-48','49-72'])
sns.barplot(x='TenureBand', y='ChurnFlag', data=df, ax=ax[2], palette='rocket', errorbar=None)
ax[2].set_title('Churn Rate by Tenure Band (months)'); ax[2].set_ylabel('Churn rate'); ax[2].set_xlabel('Tenure band (months)')
for p in ax[2].patches: ax[2].annotate(f'{p.get_height():.1%}', (p.get_x()+p.get_width()/2, p.get_height()), ha='center', va='bottom')
plt.tight_layout(); save('04_tenure_charges_vs_churn'); plt.show()""")
md("""**Takeaway:** Churners have a median tenure of only **10 months** versus **38 months** for retained customers, and churn falls from **47.4 %** (0-12 months) to **9.5 %** (49-72 months). Churners also pay more: median monthly charge **$79.65 vs $64.43**.
**Action:** build an onboarding / first-year retention programme; review pricing for high-bill customers.""")
md("## 6. Service & payment features")
code("""cols = ['InternetService','PaymentMethod','TechSupport','OnlineSecurity','PaperlessBilling','SeniorCitizen']
fig, ax = plt.subplots(2,3, figsize=(18,9))
for a,c in zip(ax.ravel(), cols):
    r = df.groupby(c)['ChurnFlag'].mean().sort_values(ascending=False)
    sns.barplot(x=r.index.astype(str), y=r.values, ax=a, palette='mako')
    a.set_title(f'Churn Rate by {c}'); a.set_ylabel('Churn rate'); a.set_xlabel(c); a.tick_params(axis='x', rotation=20)
    for p in a.patches: a.annotate(f'{p.get_height():.1%}', (p.get_x()+p.get_width()/2, p.get_height()), ha='center', va='bottom')
plt.tight_layout(); save('05_service_features_vs_churn'); plt.show()""")
md("""**Takeaway:**
- **Fiber-optic** customers churn at **41.9 %** vs 19.0 % for DSL – likely a price/quality issue worth investigating.
- **Electronic check** payers churn at **45.3 %**, versus ~15-17 % for automatic bank/credit-card payment.
- Customers **without tech support** churn at **41.6 %** vs **15.2 %** with it.
- Senior citizens churn at **41.7 %** vs 23.6 % for others; paperless billing customers 33.6 % vs 16.3 %.
**Action:** push auto-pay enrolment, bundle tech support/security for fiber users, and create a senior-friendly support offer.""")
md("## 7. Correlation analysis")
code("""num = df[['tenure','MonthlyCharges','TotalCharges','SeniorCitizen','ChurnFlag']]
corr = num.corr()
plt.figure(figsize=(7,5.5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, vmin=-1, vmax=1, linewidths=.5, cbar_kws={'label':'Pearson correlation'})
plt.title('Correlation Heatmap – Numeric Features & Churn'); plt.tight_layout(); save('06_correlation_heatmap_numeric'); plt.show()
print(corr['ChurnFlag'].sort_values())""")
code("""# Full heatmap incl. one-hot encoded categoricals: top correlates with churn
enc = pd.get_dummies(df.drop(columns=['customerID','Churn','TenureBand']), drop_first=True).astype(float)
cc = enc.corr()['ChurnFlag'].drop('ChurnFlag').sort_values()
top = pd.concat([cc.head(8), cc.tail(8)])
plt.figure(figsize=(8,7))
sns.barplot(x=top.values, y=top.index, palette=['#4c9f70' if v<0 else '#d9534f' for v in top.values])
plt.title('Top Positive / Negative Correlations with Churn'); plt.xlabel('Pearson correlation with churn'); plt.ylabel('Feature (one-hot encoded)')
plt.tight_layout(); save('07_top_churn_correlations'); plt.show()
top_feats = list(top.index)+['ChurnFlag']
plt.figure(figsize=(11,9))
sns.heatmap(enc[top_feats].corr(), cmap='coolwarm', center=0, annot=True, fmt='.1f', annot_kws={'size':7})
plt.title('Correlation Heatmap – Features Most Related to Churn'); plt.tight_layout(); save('08_correlation_heatmap_top_features'); plt.show()""")
md("""**Takeaway:** `tenure` has the strongest linear relationship with churn (**r = −0.35**): longer-tenured customers rarely leave. `MonthlyCharges` is mildly positive (**+0.19**) and `SeniorCitizen` +0.15. `TotalCharges` is negative (−0.20) only because it is mostly a proxy for tenure (tenure–TotalCharges r ≈ 0.83), so avoid using both in a linear model. Among categoricals, *month-to-month contract*, *fiber optic* and *electronic check* are the strongest positive correlates; *two-year contract*, *no internet service* and *long tenure* the strongest protective ones.""")
md("## 8. Combined view – contract × tenure")
code("""pt = df.pivot_table(index='Contract', columns='TenureBand', values='ChurnFlag', aggfunc='mean')
plt.figure(figsize=(8,4)); sns.heatmap(pt.loc[order], annot=True, fmt='.1%', cmap='Reds', cbar_kws={'label':'Churn rate'})
plt.title('Churn Rate: Contract Type × Tenure Band'); plt.xlabel('Tenure band (months)'); plt.ylabel('Contract type')
plt.tight_layout(); save('09_contract_tenure_heatmap'); plt.show()""")
md("""**Takeaway:** the riskiest segment is *month-to-month customers in their first year* – see the darkest cell. Long-term contracts stay low-risk across all tenures.

## 9. Final business summary
| # | Driver | Evidence | Recommended action |
|---|--------|----------|--------------------|
| 1 | Month-to-month contract | 42.7 % churn vs 2.8 % (2-yr) | Incentivise 1-/2-year plans |
| 2 | Short tenure | 47.4 % churn in first 12 months | Onboarding & early-life engagement |
| 3 | Electronic-check payment | 45.3 % churn | Promote auto-pay discounts |
| 4 | Fiber optic internet | 41.9 % churn | Investigate quality / price |
| 5 | No tech support / security add-ons | 41.6 % churn vs 15.2 % | Bundle support services |
| 6 | High monthly charges | median $79.65 vs $64.43 | Targeted price reviews |

*All numbers above are computed from the data in the cells of this notebook.*""")
nb['cells']=C; nbf.write(nb,'Customer_Churn_EDA.ipynb')
