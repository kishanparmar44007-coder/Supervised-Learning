# 🚨 Risk Alert Classifier
Early-warning classification system that flags **high-risk banking customers** from a **highly imbalanced** dataset, using Logistic Regression, Decision Tree and Random Forest, imbalance handling (Under/Over-sampling, SMOTE, ADASYN), hyper-parameter tuning and ROC analysis.

## Contents
| File | Purpose |
|---|---|
| `Risk_Alert_Classifier.ipynb` | Full notebook (Parts A-H): theory, KNN imputer, baseline, imbalance handling, trees, tuning, ROC, final report |
| `app.py` | Streamlit app: predict a customer's risk, compare models, ROC curves |
| `data_utils.py` | Loads `data/risk_data.csv` if present, else generates a synthetic imbalanced dataset |
| `requirements.txt` | Dependencies |

## Dataset
Place the assignment CSV at `data/risk_data.csv` with the target column `Risk_Status` (0 = Low Risk, 1 = High Risk), or change `TARGET` in `data_utils.py`. Without it, a synthetic dataset (6000 customers, ~7% high-risk, with missing values) is used.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Risk_Alert_Classifier.ipynb     # Kernel > Restart & Run All
streamlit run app.py
```

## Key definitions
- **Type-I error (FP):** safe customer flagged as risky. **Type-II error (FN):** risky customer missed (costlier).
- **Precision** = TP/(TP+FP), **Recall/TPR** = TP/(TP+FN), **FPR** = FP/(FP+TN), **F1** = harmonic mean of precision & recall.
- **AUC-ROC:** area under the TPR-vs-FPR curve (0.5 = random, 1 = perfect).
- **SMOTE / ADASYN:** synthetic minority over-sampling; ADASYN focuses on harder regions.

## Pipeline
Stratified 80/20 split → scaling + KNN imputation (train only) → resampling on training data only → models → Randomized + Grid Search (stratified CV, resampling inside each fold) → ROC/AUC → final model chosen by business cost (10×FN + FP) with threshold tuning.

## Links
- Live Streamlit app: _add URL after deploying_
- Demo video: _add Drive/YouTube link_
