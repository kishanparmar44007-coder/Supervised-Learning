import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve)
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
from data_utils import load_data, TARGET

st.set_page_config(page_title="Risk Alert Classifier", page_icon="🚨", layout="wide")
st.markdown("<h1 style='color:#be123c'>🚨 Risk Alert Classifier</h1><p>Early-warning system for high-risk banking customers</p>", unsafe_allow_html=True)

df, source = load_data()
X, y = df.drop(columns=[TARGET]), df[TARGET]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def pipe(model, sampler=None):
    steps = [("scaler", StandardScaler()), ("imputer", KNNImputer(n_neighbors=5))]
    if sampler is not None: steps.append(("sampler", sampler))
    return ImbPipeline(steps + [("model", model)])

@st.cache_resource(show_spinner="Training models...")
def train():
    return {
        "Logistic Regression (no balancing)": pipe(LogisticRegression(max_iter=2000)).fit(Xtr, ytr),
        "Logistic Regression + SMOTE": pipe(LogisticRegression(max_iter=2000), SMOTE(random_state=42)).fit(Xtr, ytr),
        "Logistic Regression + ADASYN": pipe(LogisticRegression(max_iter=2000), ADASYN(random_state=42)).fit(Xtr, ytr),
        "Decision Tree + SMOTE (tuned)": pipe(DecisionTreeClassifier(max_depth=8, min_samples_leaf=40, class_weight="balanced", random_state=42), SMOTE(random_state=42)).fit(Xtr, ytr),
        "Random Forest + SMOTE (tuned)": pipe(RandomForestClassifier(n_estimators=100, min_samples_leaf=20, max_features=0.5, class_weight="balanced", random_state=42, n_jobs=-1), SMOTE(random_state=42)).fit(Xtr, ytr),
    }

models = train()
COST_FN = st.sidebar.slider("Cost of a missed risky customer (FN) vs false alarm (FP)", 1, 50, 10)
rows, probs = [], {}
for n, m in models.items():
    p = m.predict_proba(Xte)[:, 1]; probs[n] = p; yp = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, yp).ravel()
    rows.append(dict(Model=n, Accuracy=accuracy_score(yte, yp), Precision=precision_score(yte, yp, zero_division=0), Recall=recall_score(yte, yp),
                     F1=f1_score(yte, yp), AUC_ROC=roc_auc_score(yte, p), FN=fn, FP=fp, Cost=COST_FN * fn + fp))
res = pd.DataFrame(rows).set_index("Model"); best = res.Cost.idxmin()

t1, t2, t3, t4 = st.tabs(["🔮 Predict Risk", "📊 Model Comparison", "📈 ROC & Confusion Matrix", "🗂 Data"])

with t1:
    st.success(f"Recommended model (lowest business cost): **{best}**")
    model_name = st.selectbox("Model", list(models), index=list(models).index(best))
    thr = st.slider("Alert threshold (lower = catch more risky customers)", 0.05, 0.95, 0.5, 0.01)
    cols = st.columns(4); inp = {}
    for i, c in enumerate(X.columns):
        inp[c] = cols[i % 4].number_input(c, float(X[c].min()), float(X[c].max()), float(X[c].median()))
    if st.button("Check customer", type="primary"):
        pr = models[model_name].predict_proba(pd.DataFrame([inp]))[0, 1]
        (st.error if pr >= thr else st.success)(f"{'🚨 HIGH RISK' if pr >= thr else '✅ LOW RISK'}  |  probability of default = {pr:.1%}")
        st.progress(float(pr))

with t2:
    st.dataframe(res.style.background_gradient(cmap="RdYlGn", subset=["Recall", "F1", "AUC_ROC"]).background_gradient(cmap="RdYlGn_r", subset=["FN", "Cost"]).format(precision=3))
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(); res[["Recall", "F1", "AUC_ROC"]].plot.barh(ax=ax, color=["#be123c", "#6d28d9", "#047857"]); ax.set_title("Minority-class metrics"); c1.pyplot(fig)
    fig, ax = plt.subplots(); res.Cost.sort_values().plot.barh(ax=ax, color="#b45309"); ax.set_title(f"Business cost ({COST_FN}×FN + FP)"); c2.pyplot(fig)
    st.caption("Accuracy alone is misleading on imbalanced data - judge models by Recall, F1, AUC and cost.")

with t3:
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, p in probs.items():
        f, t, _ = roc_curve(yte, p); ax.plot(f, t, label=f"{n} ({roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=7); ax.set_title("ROC curves"); st.pyplot(fig)
    m = st.selectbox("Confusion matrix for", list(models), key="cm")
    cm = confusion_matrix(yte, (probs[m] >= .5).astype(int)); fig, ax = plt.subplots(figsize=(4, 3.5)); ax.imshow(cm, cmap="Reds")
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, v, ha="center", va="center", fontsize=16)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Low", "High"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Low", "High"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); st.pyplot(fig)

with t4:
    st.caption(f"Data source: {source} | High-risk share: {y.mean():.1%}")
    st.dataframe(df.head(50)); st.write(df.describe().T)
