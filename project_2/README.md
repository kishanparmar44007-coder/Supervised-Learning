# Robust Regression Engine 🏠
House price prediction pipeline that uses **regularization, cross-validation, tree-based models and SVR**, and picks the best model on validation performance.

## Contents
| File | Purpose |
|---|---|
| `Robust_Regression_Engine.ipynb` | Full notebook: Parts A-H (theory, preprocessing, Ridge/Lasso, CV strategies, trees, SVR, comparison, report) |
| `app.py` | Streamlit app (price prediction + model comparison) |
| `data_utils.py` | Loads `data/house_price.csv` if present, else a synthetic real-estate dataset |
| `requirements.txt` | Dependencies |

## Dataset
Put the assignment CSV at `data/house_price.csv` with target column named `House_Price` (change `TARGET` in `data_utils.py` if different). Without it, a synthetic dataset (size, bedrooms, location score, age, renovation, sale year) is used.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Robust_Regression_Engine.ipynb   # Kernel > Restart & Run All
streamlit run app.py
```

## Definitions
- **Regularization:** penalty on coefficient size to reduce overfitting. **Ridge (L2)** shrinks, **Lasso (L1)** can zero out features.
- **Cross-validation:** repeated train/validation splits for reliable model selection.
- **RMSE / MAE / R²:** typical error size / average absolute error / variance explained.

## Pipeline
Median imputation → StandardScaler (linear & SVR only) → model; hyperparameters tuned by 5-fold CV on train; final report on an untouched 20% test set.

## Links
- Live Streamlit app: _add URL after deploying_
- Demo video: _add Drive/YouTube link_
