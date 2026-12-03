# Telco Customer Churn Prediction — Multi-Algorithm Classification Showdown

Supervised-learning practical exam (Set B): predict whether a telecom customer will churn and decide which model to deploy.
Compares **KNN, Gaussian Naive Bayes, SVM (RBF) and Decision Tree** on the IBM Telco Customer Churn dataset using SMOTE on the training split.

## Dataset
- IBM Telco Customer Churn — 7,043 customers, 21 columns, target `Churn` (26.54% churned)
- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- File included: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Headline results (test set, churn class)
| Model | Recall | Precision | F1 | AUC-ROC |
|---|---|---|---|---|
| **Decision Tree (depth 4)** | **0.8102** | **0.5153** | **0.6299** | **0.8317** |
| Naive Bayes | 0.8102 | 0.4871 | 0.6084 | 0.8173 |
| KNN (k = 15) | 0.7914 | 0.4876 | 0.6035 | 0.8182 |
| SVM (RBF, C = 0.1) | 0.7647 | 0.5135 | 0.6144 | 0.8258 |

Recommended model: **Decision Tree** (ties for highest recall, best precision / F1 / AUC, fully explainable). Full reasoning in `summary_report.md`.

## What is inside the notebook
1. Problem framing and theory notes
2. Loading, EDA (univariate and bivariate), TotalCharges fix
3. Cleaning, feature engineering (`tenure_group`, `num_services`, `AutoPay`), encoding, stratified split, scaling, SMOTE (train only)
4. KNN (k tuning on validation set) and Gaussian Naive Bayes
5. SVM (C tuning, 3-fold CV), Decision Tree (depth tuning, importances), SMOTE vs `class_weight`
6. Comparison table sorted by Recall, 4 ROC curves on one figure, Precision vs Recall bars, recommendation
7. False-negative error analysis and feature importance (tree + permutation)
8. Pipeline saved to `churn_model.pkl` and tested on 5 sample customers

Every topic is laid out as: **Topic title → Code → Intuition, Purpose, Result, Result in Numbers**.

## Repository files
| File | Description |
|---|---|
| `CustomerChurn_SupervisedLearning.ipynb` | Fully executed notebook |
| `churn_model.pkl` | Saved bundle: sklearn Pipeline (scaler + model), expected feature columns, model name |
| `summary_report.md` | ~450-word business summary |
| `requirements.txt` | Python dependencies |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset |

## How to run
```bash
git clone https://github.com/<your-username>/telco-churn-supervised-learning.git
cd telco-churn-supervised-learning
pip install -r requirements.txt
jupyter notebook CustomerChurn_SupervisedLearning.ipynb      # Run All
```

### Use the saved model
```python
import joblib
bundle = joblib.load("churn_model.pkl")
pipe, cols = bundle["pipeline"], bundle["feature_columns"]
# new_customers: DataFrame with the encoded (unscaled) columns listed in `cols`
proba = pipe.predict_proba(new_customers[cols])[:, 1]
```
The pickle was created with scikit-learn 1.9.1; load it with the same version. It expects the **encoded** feature columns (binary maps, One-Hot, `tenure_group`, `num_services`, `AutoPay`), not raw text columns.

## Video
Paste the recorded face + screen walkthrough link here: `<VIDEO LINK>`

## Screenshots
Add screenshots of the comparison table and the ROC figure here.
