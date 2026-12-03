# Telco Customer Churn — Summary Report

## 1. Business problem and dataset
A Jio/Airtel-like telecom operator is losing subscribers monthly and cannot predict who will leave. Using the IBM Telco dataset (7,043 customers, 21 columns), I compared four supervised classifiers to flag likely churners (26.54% of customers, a 2.77 : 1 imbalance) and recommend one for production.

## 2. Preprocessing and class-imbalance strategy
- **Cleaning:** `TotalCharges` had 11 blanks (all tenure-0 customers); converted to float64, median-filled. `customerID` dropped.
- **Feature engineering:** `tenure_group` (New / Mid / Senior / Loyal), `num_services` (count of 6 add-ons) and `AutoPay`.
- **Encoding:** binary columns to 1/0, One-Hot for InternetService, Contract and PaymentMethod, ordered label encoding for `tenure_group`.
- **Leak-free order:** stratified 80/20 split first, then StandardScaler fitted on the training set only, then **SMOTE on the training set only** (1,495 → 4,139 churners). The 1,409-row test set stayed untouched.

## 3. Results (test set, churn class)

| Model | Recall | Precision | F1 | AUC-ROC |
|---|---|---|---|---|
| **Decision Tree (depth 4)** | **0.8102** | **0.5153** | **0.6299** | **0.8317** |
| Naive Bayes | 0.8102 | 0.4871 | 0.6084 | 0.8173 |
| KNN (k = 15) | 0.7914 | 0.4876 | 0.6035 | 0.8182 |
| SVM (RBF, C = 0.1) | 0.7647 | 0.5135 | 0.6144 | 0.8258 |

## 4. Recommended model
I recommend the **Decision Tree**. It ties Naive Bayes for the highest churn recall (303 of 374 churners caught) but wins on precision, F1 and AUC, with fewer false alarms (285 vs 319). Its rules are readable, so the retention team can explain why a customer is flagged, and it scores instantly. SVM was the slowest model (several seconds to train) and had the lowest recall. SMOTE beat `class_weight='balanced'` on recall for the tree (0.8102 vs 0.7781). Precision is only about 0.52, so with limited call capacity the team should contact the highest-scoring customers first.

## 5. Top 3 churn signals and recommended actions
1. **Contract type:** month-to-month customers churn at 42.7%, versus 11.3% (one-year) and 2.8% (two-year). *Action:* offer incentives to move month-to-month customers to annual plans.
2. **Early tenure:** 47.4% of customers churn within their first 12 months, versus 9.5% after four years. *Action:* build a structured 90-day onboarding and early-life offer programme.
3. **Fibre-optic internet:** 41.9% churn, versus 19.0% for DSL. *Action:* review fibre pricing and service quality. The riskiest segment (month-to-month, above-median bill, tenure ≤ 12 months) is 11.5% of customers but churns at 70%.

**Blind spot:** the 71 missed churners had longer tenure (37 vs 16 months) and 63% held one- or two-year contracts, so they look loyal; renewal timing may explain them but the data cannot confirm it.

## 6. Next steps
- **More data:** usage trends, complaints, care-call logs and contract-renewal dates.
- **Better models:** tuned gradient boosting with calibrated probabilities and a threshold set from the real cost of a false negative vs a false positive.
- **Real-time scoring API** (e.g. FastAPI) with drift monitoring, plus an A/B test of retention offers. Deep learning is unlikely to help on 7k tabular rows.
