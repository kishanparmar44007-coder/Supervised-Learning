"""Loads data/risk_data.csv if present, else generates a synthetic, highly imbalanced banking dataset."""
import os
import numpy as np
import pandas as pd

TARGET = "Risk_Status"   # 0 = Low Risk, 1 = High Risk

def make_synthetic(n=6000, seed=7, pos_rate=0.07):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    income = rng.lognormal(10.8, .45, n).clip(15000, 400000)
    credit = rng.normal(680, 70, n).clip(300, 850)
    loan = rng.lognormal(9.5, .7, n).clip(1000, 200000)
    late = rng.poisson(1.0, n)
    util = rng.beta(2, 4, n)
    acct_age = rng.integers(3, 240, n)
    avg_txn = rng.lognormal(6.5, .6, n)
    txn_cnt = rng.poisson(35, n)
    night = rng.beta(1.5, 8, n)
    intl = rng.beta(1, 12, n)
    cards = rng.integers(0, 6, n)
    dti = loan / income
    z = (0.45 * late + 3.0 * util - 0.012 * (credit - 680) + 2.2 * dti + 4.0 * night + 5.0 * intl
         - 0.004 * acct_age + 0.9 * ((util > .6) & (late >= 2)) + 1.5 * ((night > .2) & (intl > .12)) + 1.2 * (credit < 580) + 1.0 * (dti > 1.2) + rng.normal(0, .6, n))
    lo, hi = -30, 10                                  # calibrate intercept -> desired positive rate
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() > pos_rate: hi = mid
        else: lo = mid
    y = (rng.random(n) < 1 / (1 + np.exp(-(z + mid)))).astype(int)
    df = pd.DataFrame(dict(Age=age, Annual_Income=income, Credit_Score=credit, Loan_Amount=loan,
                           Debt_to_Income=dti, Num_Late_Payments=late, Credit_Utilization=util,
                           Account_Age_Months=acct_age, Avg_Monthly_Txn_Amount=avg_txn, Monthly_Txn_Count=txn_cnt,
                           Night_Txn_Ratio=night, Intl_Txn_Ratio=intl, Num_Credit_Cards=cards, **{TARGET: y}))
    for c, p in [("Annual_Income", .06), ("Credit_Score", .05), ("Credit_Utilization", .04), ("Avg_Monthly_Txn_Amount", .03)]:
        df.loc[rng.random(n) < p, c] = np.nan
    return df

def load_data():
    path = os.path.join(os.path.dirname(__file__), "data", "risk_data.csv")
    if os.path.exists(path):
        return pd.read_csv(path), "custom CSV"
    return make_synthetic(), "synthetic"
