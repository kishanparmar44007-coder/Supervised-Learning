import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data_utils import load_data, TARGET

st.set_page_config(page_title="Robust Regression Engine", layout="wide")
st.title("🏠 Robust Regression Engine - House Price Prediction")

df, source = load_data()
X, y = df.drop(columns=[TARGET]), df[TARGET]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

def pipe(m, scale=True):
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else []) + [("m", m)]
    return Pipeline(steps)

@st.cache_resource(show_spinner="Training & tuning models with cross-validation...")
def train_all():
    kf = KFold(5, shuffle=True, random_state=42)
    al = np.logspace(-2, 4, 25)
    g = lambda p, grid: GridSearchCV(p, grid, cv=kf, scoring="neg_mean_squared_error", n_jobs=-1).fit(Xtr, ytr).best_estimator_
    return {
        "Linear Regression": pipe(LinearRegression()).fit(Xtr, ytr),
        "Ridge (L2)": g(pipe(Ridge()), {"m__alpha": al}),
        "Lasso (L1)": g(pipe(Lasso(max_iter=20000)), {"m__alpha": al}),
        "Decision Tree": g(pipe(DecisionTreeRegressor(random_state=42), False),
                           {"m__max_depth": [3, 5, 8, None], "m__min_samples_leaf": [1, 10, 30]}),
        "Random Forest": g(pipe(RandomForestRegressor(random_state=42, n_jobs=-1), False),
                           {"m__n_estimators": [100], "m__max_depth": [8, None], "m__min_samples_leaf": [1, 3]}),
        "SVR (linear)": g(pipe(SVR(kernel="linear")), {"m__C": [1e4, 1e5], "m__epsilon": [10]}),
        "SVR (RBF)": g(pipe(SVR(kernel="rbf")), {"m__C": [1e5, 1e6], "m__gamma": ["scale", 0.1], "m__epsilon": [10]}),
    }

models = train_all()
rows = []
for n, m in models.items():
    tr, te = m.predict(Xtr), m.predict(Xte)
    rows.append(dict(Model=n, Train_R2=r2_score(ytr, tr), Test_R2=r2_score(yte, te),
                     MSE=mean_squared_error(yte, te), MAE=mean_absolute_error(yte, te),
                     RMSE=np.sqrt(mean_squared_error(yte, te))))
res = pd.DataFrame(rows).set_index("Model")
res["Fit"] = np.where(res.Train_R2 - res.Test_R2 > 0.1, "Overfitting", "Good fit")
best_name = res.RMSE.idxmin()

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📊 Model Comparison", "🗂 Data", "ℹ️ About"])

with tab1:
    st.success(f"Best model (lowest test RMSE): **{best_name}**")
    choice = st.selectbox("Model to use", list(models), index=list(models).index(best_name))
    cols = st.columns(3)
    inp = {}
    for i, c in enumerate(X.columns):
        lo, hi, med = float(X[c].min()), float(X[c].max()), float(X[c].median())
        inp[c] = cols[i % 3].number_input(c, lo, hi, med)
    if st.button("Predict price", type="primary"):
        st.metric("Predicted House Price", f"{models[choice].predict(pd.DataFrame([inp]))[0]:,.0f}")

with tab2:
    st.subheader("Evaluation table")
    st.dataframe(res.style.format({c: "{:,.3f}" if "R2" in c else "{:,.0f}" for c in res.columns if c != "Fit"}))
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(); res.RMSE.sort_values().plot.barh(ax=ax, title="Test RMSE (lower is better)"); c1.pyplot(fig)
    fig, ax = plt.subplots(); res[["Train_R2", "Test_R2"]].plot.barh(ax=ax, title="R² train vs test"); ax.set_xlim(0.4, 1.02); c2.pyplot(fig)
    m = st.selectbox("Actual vs predicted for", list(models), key="avp")
    p = models[m].predict(Xte)
    fig, ax = plt.subplots(); ax.scatter(yte, p, alpha=.5); ax.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); st.pyplot(fig)
    st.caption("Large Train-Test R² gap = overfitting (seen in single decision tree).")

with tab3:
    st.caption(f"Data source: {source}")
    st.dataframe(df.head(50)); st.write(df.describe().T)
    fig, ax = plt.subplots(figsize=(7, 5)); im = ax.imshow(df.corr(), cmap="coolwarm"); ax.set_xticks(range(df.shape[1])); ax.set_yticks(range(df.shape[1]))
    ax.set_xticklabels(df.columns, rotation=90); ax.set_yticklabels(df.columns); fig.colorbar(im); st.pyplot(fig)

with tab4:
    st.markdown("""**Pipeline:** median imputation → scaling → model; hyperparameters tuned with 5-fold CV on the training set; final scores on an untouched 20% test set.
- **Ridge/Lasso:** regularization to control overfitting (Lasso = feature selection)
- **Decision Tree / Random Forest:** non-linear, tree-based
- **SVR:** linear and RBF kernels""")
