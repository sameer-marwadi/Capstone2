import streamlit as st
import pandas as pd
import numpy as np
import requests
from io import StringIO

import plotly.express as px
import plotly.graph_objects as go

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, roc_curve, precision_recall_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance


# -----------------------------
# Aesthetic / layout
# -----------------------------
st.set_page_config(page_title="Telco Churn Studio", page_icon="📉", layout="wide")

st.markdown(
    """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1200px; }
h1, h2, h3 { letter-spacing: -0.02em; }
.card {
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 14px 16px;
  background: rgba(255,255,255,0.03);
}
.small { opacity: 0.85; font-size: 0.95rem; }
hr { margin: 0.6rem 0 1rem 0; opacity: 0.25; }

/* Colored sidebar step buttons by key */
div[id="st-key-step1_load"] button {background:#2563eb !important; color:white !important; border:1px solid #1e40af !important;}
div[id="st-key-step2_clean"] button {background:#16a34a !important; color:white !important; border:1px solid #14532d !important;}
div[id="st-key-step3_viz"] button {background:#f59e0b !important; color:black !important; border:1px solid #b45309 !important;}
div[id="st-key-step45_train"] button {background:#a855f7 !important; color:white !important; border:1px solid #6b21a8 !important;}
div[id="st-key-step6_tune"] button {background:#ef4444 !important; color:white !important; border:1px solid #7f1d1d !important;}
div[id="st-key-step7_eval"] button {background:#06b6d4 !important; color:black !important; border:1px solid #0e7490 !important;}
div[id="st-key-step8_imp"] button {background:#111827 !important; color:white !important; border:1px solid #374151 !important;}
div[id="st-key-step9_risk"] button {background:#f97316 !important; color:white !important; border:1px solid #9a3412 !important;}
div[id="st-key-step10_predict"] button {background:#22c55e !important; color:black !important; border:1px solid #166534 !important;}
div[id^="st-key-step"] button {border-radius:14px !important;}
</style>
""",
    unsafe_allow_html=True,
)

DEFAULT_TELCO_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
RANDOM_STATE = 42


# -----------------------------
# Session state
# -----------------------------
def ss_init():
    defaults = dict(
        raw_df=None,
        df=None,
        X_train=None,
        X_test=None,
        y_train=None,
        y_test=None,
        preprocess=None,
        trained_models=None,
        base_results=None,
        tuned_model=None,
        tuned_name=None,
        tuned_cv_score=None,
        best_model=None,
        best_name=None,
        best_metrics=None,
        risk_df=None,
        schema=None,
        viz_ready=False,
        show_prediction=False,
        _show_importance=False,
        _ui_key_counter=0,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

ss_init()


def next_ui_key(prefix: str) -> str:
    """
    Generate a guaranteed-unique Streamlit key for the current script run.
    This prevents StreamlitDuplicateElementKey when the same block renders twice.
    """
    st.session_state._ui_key_counter += 1
    return f"{prefix}_{st.session_state._ui_key_counter}"


# -----------------------------
# Core functions (mirrors your notebook logic)
# -----------------------------
@st.cache_data(show_spinner=False)
def download_csv(url: str) -> pd.DataFrame:
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return pd.read_csv(StringIO(r.text))

def cleanup_telco(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges has blanks; coerce to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Target encode Yes/No
    if "Churn" in df.columns and df["Churn"].dtype == object:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Feature engineering from your notebook (safe)
    if "tenure" in df.columns and "TotalCharges" in df.columns:
        df["AvgChargesPerMonth"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # Keep only rows with target
    df = df.dropna(subset=["Churn"])
    return df

def split_xy(df: pd.DataFrame):
    drop_cols = ["Churn"]
    if "customerID" in df.columns:
        drop_cols.append("customerID")
    X = df.drop(columns=drop_cols)
    y = df["Churn"].astype(int)
    return X, y

def infer_feature_types(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "bool"]).columns.tolist()
    return numeric_features, categorical_features

def build_preprocess(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop"
    )

def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, random_state=RANDOM_STATE,
            class_weight="balanced_subsample", n_jobs=-1
        ),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    }

def eval_pipe(pipe, X_test, y_test):
    proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None
    pred = (proba >= 0.5).astype(int) if proba is not None else pipe.predict(X_test)

    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, proba) if proba is not None else None
    ap = average_precision_score(y_test, proba) if proba is not None else None
    cm = confusion_matrix(y_test, pred)
    rep = classification_report(y_test, pred, output_dict=True)
    return dict(acc=float(acc), auc=None if auc is None else float(auc), ap=None if ap is None else float(ap),
                cm=cm, rep=rep, proba=proba, pred=pred)

def plot_confusion(cm):
    fig = go.Figure(data=go.Heatmap(z=cm, x=["Pred 0", "Pred 1"], y=["True 0", "True 1"]))
    fig.update_layout(title="Confusion Matrix", height=360, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def plot_roc_pr(y_test, proba, title_prefix=""):
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)

    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Model"))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line=dict(dash="dash")))
    roc_fig.update_layout(title=f"{title_prefix}ROC Curve", xaxis_title="FPR", yaxis_title="TPR",
                          height=380, margin=dict(l=20, r=20, t=50, b=20))

    pr_fig = go.Figure()
    pr_fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name="Model"))
    pr_fig.update_layout(title=f"{title_prefix}Precision–Recall Curve", xaxis_title="Recall", yaxis_title="Precision",
                         height=380, margin=dict(l=20, r=20, t=50, b=20))
    return roc_fig, pr_fig

def get_onehot_feature_names(preprocess, numeric_features, categorical_features):
    try:
        ohe = preprocess.named_transformers_["cat"].named_steps["onehot"]
        cat_names = ohe.get_feature_names_out(categorical_features)
        return list(numeric_features) + list(cat_names)
    except Exception:
        return None


# -----------------------------
# UI
# -----------------------------
st.title("📉 Telco Churn Prediction Studio")
st.caption("Button-driven workflow: Load → Clean → Visualize → Model → Tune → Evaluate → Explain → Predict")

with st.sidebar:
    st.markdown("### Dataset")
    dataset_url = st.text_input("CSV URL", value=DEFAULT_TELCO_URL)
    uploaded = st.file_uploader("…or upload Telco-Customer-Churn.csv", type=["csv"])

    st.markdown("---")
    st.markdown("### Steps")
    step_load = st.button("Step 1: Load Dataset", use_container_width=True, key="step1_load")
    step_clean = st.button("Step 2: Cleanup Dataset", use_container_width=True, key="step2_clean")
    step_viz = st.button("Step 3: Show Visualization/Pre-Analysis", use_container_width=True, key="step3_viz")
    step_train = st.button("Step 4/5- Train 3 Models", use_container_width=True, key="step45_train")
    step_tune = st.button("Step 6- Hyperparameter Tuning", use_container_width=True, key="step6_tune")
    step_eval = st.button("Step 7- Evaluate Best Model", use_container_width=True, key="step7_eval")
    step_imp = st.button("Step 8-Feature Importance", use_container_width=True, key="step8_imp")
    step_risk = st.button("Step 9 - Top 10 Highest Risk Customer", use_container_width=True, key="step9_risk")
    step_predict = st.button("Step 10- New Customer Prediction", use_container_width=True, key="step10_predict")

    st.markdown("---")
    st.markdown('<div class="small">Tip: run steps in order. The app remembers state.</div>', unsafe_allow_html=True)


# Step 1
if step_load:
    try:
        if uploaded is not None:
            df0 = pd.read_csv(uploaded)
        else:
            df0 = download_csv(dataset_url)
        st.session_state.raw_df = df0
        st.session_state.df = None
        st.session_state.trained_models = None
        st.session_state.base_results = None
        st.session_state.tuned_model = None
        st.session_state.best_model = None
        st.session_state.best_name = None
        st.session_state.best_metrics = None
        st.session_state.risk_df = None
        st.session_state.viz_ready = False
        st.session_state.show_prediction = False
        st.session_state._show_importance = False
        st.success(f"Loaded dataset: {df0.shape[0]:,} rows × {df0.shape[1]} cols")
    except Exception as e:
        st.error(f"Load failed: {e}")

# Step 2
if step_clean:
    if st.session_state.raw_df is None:
        st.warning("Load the dataset first (Step 1).")
    else:
        df1 = cleanup_telco(st.session_state.raw_df)
        st.session_state.df = df1
        st.success(f"Cleaned dataset: {df1.shape[0]:,} rows × {df1.shape[1]} cols")

# Step 3
if step_viz:
    st.session_state.viz_ready = True

# Step 8
if step_imp:
    if st.session_state.best_model is None:
        st.warning("Train/tune a best model first.")
    else:
        st.session_state._show_importance = True

# Step 10
if step_predict:
    st.session_state.show_prediction = True


# Main area: overview
colA, colB = st.columns([1.25, 1], gap="large")

with colA:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Data Preview")
    if st.session_state.raw_df is None:
        st.info("Load the dataset to begin.")
    else:
        st.dataframe(st.session_state.raw_df.head(12), use_container_width=True)
        st.write("Columns:", list(st.session_state.raw_df.columns))
    st.markdown("</div>", unsafe_allow_html=True)

with colB:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Current State")
    st.write({
        "loaded": st.session_state.raw_df is not None,
        "cleaned": st.session_state.df is not None,
        "trained_3_models": st.session_state.base_results is not None,
        "best_model_ready": st.session_state.best_model is not None,
    })
    if st.session_state.df is not None:
        churn_rate = float(st.session_state.df["Churn"].mean())
        st.metric("Churn Rate (mean)", f"{churn_rate:.3f}")
    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Step 3 — Visualizations (show ALL graphs)
# -----------------------------
if st.session_state.viz_ready:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Step 3 — Visualization / Preliminary Analysis (All Graphs)")

    if st.session_state.df is None:
        st.warning("Clean the dataset first (Step 2).")
    else:
        df = st.session_state.df

        # 1) Churn distribution
        st.plotly_chart(px.histogram(df, x="Churn", title="Churn Distribution", barmode="group"),
                        use_container_width=True)

        # 2) Numeric vs churn boxplots (if present)
        grid1, grid2 = st.columns(2)
        with grid1:
            if "MonthlyCharges" in df.columns:
                st.plotly_chart(px.box(df, x="Churn", y="MonthlyCharges", title="MonthlyCharges vs Churn"),
                                use_container_width=True)
            if "TotalCharges" in df.columns:
                st.plotly_chart(px.box(df, x="Churn", y="TotalCharges", title="TotalCharges vs Churn"),
                                use_container_width=True)
        with grid2:
            if "tenure" in df.columns:
                st.plotly_chart(px.box(df, x="Churn", y="tenure", title="Tenure vs Churn"),
                                use_container_width=True)
            if "AvgChargesPerMonth" in df.columns:
                st.plotly_chart(px.box(df, x="Churn", y="AvgChargesPerMonth", title="AvgChargesPerMonth vs Churn"),
                                use_container_width=True)

        # 3) Churn-rate by key categorical variables (if present)
        st.markdown("**Churn-rate breakdowns**")
        cat_candidates = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                          "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"]
        for c in cat_candidates:
            if c in df.columns:
                tmp = df.groupby(c)["Churn"].mean().reset_index()
                tmp["ChurnRate"] = tmp["Churn"]
                st.plotly_chart(px.bar(tmp, x=c, y="ChurnRate", title=f"Churn Rate by {c}"),
                                use_container_width=True)

        # 4) Seaborn KDE density plots (as a “gallery”)
        with st.expander("Seaborn density plots (KDE)"):
            if "MonthlyCharges" in df.columns:
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", common_norm=False, fill=True, alpha=0.35, ax=ax)
                ax.set_title("MonthlyCharges Density by Churn")
                st.pyplot(fig, clear_figure=True)

            if "tenure" in df.columns:
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.kdeplot(data=df, x="tenure", hue="Churn", common_norm=False, fill=True, alpha=0.35, ax=ax)
                ax.set_title("Tenure Density by Churn")
                st.pyplot(fig, clear_figure=True)

            if "TotalCharges" in df.columns:
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.kdeplot(data=df, x="TotalCharges", hue="Churn", common_norm=False, fill=True, alpha=0.35, ax=ax)
                ax.set_title("TotalCharges Density by Churn")
                st.pyplot(fig, clear_figure=True)

    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Step 4/5 — Train 3 models
# -----------------------------
if step_train:
    if st.session_state.df is None:
        st.warning("Clean the dataset first (Step 2).")
    else:
        df = st.session_state.df
        X, y = split_xy(df)
        numeric_features, categorical_features = infer_feature_types(X)
        preprocess = build_preprocess(numeric_features, categorical_features)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )

        st.session_state.X_train, st.session_state.X_test = X_train, X_test
        st.session_state.y_train, st.session_state.y_test = y_train, y_test
        st.session_state.preprocess = preprocess
        st.session_state.schema = dict(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            feature_columns=list(X.columns),
        )

        models = make_models()
        trained = {}
        results = {}

        with st.spinner("Training models..."):
            for name, model in models.items():
                pipe = Pipeline([("preprocess", preprocess), ("model", model)])
                pipe.fit(X_train, y_train)
                trained[name] = pipe
                results[name] = eval_pipe(pipe, X_test, y_test)

        st.session_state.trained_models = trained
        st.session_state.base_results = results

        # pick best base model by PR-AUC then ROC-AUC then accuracy
        best = None
        best_score = -1
        for name, r in results.items():
            score = r["ap"] if r["ap"] is not None else (r["auc"] if r["auc"] is not None else r["acc"])
            if score > best_score:
                best_score, best = score, name

        st.session_state.best_model = trained[best]
        st.session_state.best_name = best
        st.success(f"Trained 3 models. Best base model: {best} (score={best_score:.3f})")

# Step 5 display
if st.session_state.base_results:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Step 5 — Model Outputs (Test Set)")

    cols = st.columns(3)
    for i, (name, r) in enumerate(st.session_state.base_results.items()):
        with cols[i]:
            st.markdown(f"**{name}**")
            st.metric("Accuracy", f"{r['acc']:.3f}")
            if r["auc"] is not None:
                st.metric("ROC-AUC", f"{r['auc']:.3f}")
            if r["ap"] is not None:
                st.metric("PR-AUC", f"{r['ap']:.3f}")

    with st.expander("Details: classification report + confusion matrix"):
        for i, (name, r) in enumerate(st.session_state.base_results.items()):
            st.markdown(f"#### {name}")
            st.plotly_chart(plot_confusion(r["cm"]), use_container_width=True, key=next_ui_key("cm"))
            st.write({
                "precision (churn=1)": r["rep"]["1"]["precision"],
                "recall (churn=1)": r["rep"]["1"]["recall"],
                "f1 (churn=1)": r["rep"]["1"]["f1-score"],
            })

    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Step 6 — Hyperparameter Tuning
# -----------------------------
if step_tune:
    if st.session_state.preprocess is None:
        st.warning("Train the 3 models first (Step 4/5).")
    else:
        preprocess = st.session_state.preprocess
        X_train, y_train = st.session_state.X_train, st.session_state.y_train

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        rf_pipe = Pipeline([("preprocess", preprocess), ("model", RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced_subsample"
        ))])
        rf_param_dist = {
            "model__n_estimators": [200, 400, 600],
            "model__max_depth": [None, 6, 10, 14],
            "model__min_samples_split": [2, 6, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.5, 0.8]
        }

        hgb_pipe = Pipeline([("preprocess", preprocess), ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE))])
        hgb_param_dist = {
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__max_depth": [None, 3, 5, 7],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [10, 20, 30, 50],
            "model__l2_regularization": [0.0, 0.1, 1.0, 5.0]
        }

        lr_pipe = Pipeline([("preprocess", preprocess), ("model", LogisticRegression(
            max_iter=4000, class_weight="balanced", random_state=RANDOM_STATE
        ))])
        lr_param_dist = {"model__C": [0.1, 0.3, 1, 3, 10]}

        searches = [
            ("Random Forest (tuned)", rf_pipe, rf_param_dist, 30),
            ("Histogram GB (tuned)", hgb_pipe, hgb_param_dist, 30),
            ("Logistic Regression (tuned)", lr_pipe, lr_param_dist, 10),
        ]

        best_name, best_est, best_score, best_params = None, None, -1, None

        with st.spinner("Running hyperparameter search (RandomizedSearchCV)…"):
            for name, pipe, dist, n_iter in searches:
                rs = RandomizedSearchCV(
                    pipe, param_distributions=dist, n_iter=n_iter,
                    scoring="average_precision", cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=0
                )
                rs.fit(X_train, y_train)
                if rs.best_score_ > best_score:
                    best_score = float(rs.best_score_)
                    best_name = name
                    best_est = rs.best_estimator_
                    best_params = rs.best_params_

        st.session_state.tuned_model = best_est
        st.session_state.tuned_name = best_name
        st.session_state.tuned_cv_score = best_score
        st.session_state.best_model = best_est
        st.session_state.best_name = best_name

        st.success(f"Best tuned model: {best_name} (CV PR-AUC = {best_score:.3f})")
        st.write({"best_params": best_params})


# -----------------------------
# Step 7 — Evaluate Best Model
# -----------------------------
if step_eval:
    if st.session_state.best_model is None:
        st.warning("Train (Step 4/5) and/or tune (Step 6) a model first.")
    else:
        st.info("Best model evaluation is shown below (test set).")

if st.session_state.best_model is not None and st.session_state.X_test is not None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Step 7 — Best Model Evaluation (Test Set)")

    best = st.session_state.best_model
    X_test, y_test = st.session_state.X_test, st.session_state.y_test

    r = eval_pipe(best, X_test, y_test)
    st.session_state.best_metrics = r

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Best model", st.session_state.best_name or "—")
    with m2:
        st.metric("Accuracy", f"{r['acc']:.3f}")
    with m3:
        st.metric("ROC-AUC", f"{r['auc']:.3f}" if r["auc"] is not None else "n/a")

    if r["proba"] is not None:
        roc_fig, pr_fig = plot_roc_pr(y_test, r["proba"], title_prefix="")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(roc_fig, use_container_width=True)
        with c2:
            st.plotly_chart(pr_fig, use_container_width=True)

    st.plotly_chart(plot_confusion(r["cm"]), use_container_width=True, key=next_ui_key("cm"))
    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Step 8 — Feature Importance
# -----------------------------
if st.session_state.get("_show_importance", False):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Step 8 — Feature Importance")

    best = st.session_state.best_model
    X_test, y_test = st.session_state.X_test, st.session_state.y_test
    preprocess = best.named_steps["preprocess"]
    model = best.named_steps["model"]

    numeric_features = st.session_state.schema["numeric_features"]
    categorical_features = st.session_state.schema["categorical_features"]
    feature_names = get_onehot_feature_names(preprocess, numeric_features, categorical_features)

    if hasattr(model, "feature_importances_") and feature_names is not None:
        imp = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        imp = imp.sort_values("importance", ascending=False).head(25)
        fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                     title="Top Feature Importances (model.feature_importances_)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Using permutation importance (works for any model; may take a moment).")

        X_test_trans = preprocess.transform(X_test)
        pi = permutation_importance(
            model,
            X_test_trans,
            y_test,
            n_repeats=7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            scoring="average_precision"
        )

        if feature_names is None:
            feature_names = [f"f{i}" for i in range(len(pi.importances_mean))]

        imp = pd.DataFrame({"feature": feature_names, "importance": pi.importances_mean})
        imp = imp.sort_values("importance", ascending=False).head(25)
        fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                     title="Top Feature Importances (Permutation)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Step 9 — Top 10 Highest Risk Customers
# -----------------------------
if step_risk:
    if st.session_state.best_model is None or st.session_state.df is None:
        st.warning("You need cleaned data + a best model first.")
    else:
        df = st.session_state.df.copy()
        best = st.session_state.best_model

        X_all, _ = split_xy(df)
        proba_all = best.predict_proba(X_all)[:, 1]

        df_scores = df.copy()
        df_scores["ChurnRisk"] = proba_all

        cols = ["ChurnRisk", "Churn"]
        if "customerID" in df_scores.columns:
            cols = ["customerID"] + cols

        st.session_state.risk_df = df_scores[cols].sort_values("ChurnRisk", ascending=False)

if st.session_state.best_model is not None and st.session_state.df is not None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Step 9 — Top 10 Highest-Risk Customers")

    if st.session_state.risk_df is not None:
        top10 = st.session_state.risk_df.head(10)
        st.dataframe(top10, use_container_width=True)
        st.plotly_chart(px.bar(top10, x="ChurnRisk", title="Top 10 Churn Risk Scores", height=360),
                        use_container_width=True)
    else:
        st.info("Click **Step 9 - Top 10 Highest Risk Customer** to generate the Top 10 list.")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # -----------------------------
    # Step 10 — New Customer Prediction (gated by button)
    # -----------------------------
    if st.session_state.show_prediction:
        st.subheader("Step 10 — New Customer Prediction")

        df = st.session_state.df
        X_all, _ = split_xy(df)
        numeric_features = st.session_state.schema["numeric_features"]
        categorical_features = st.session_state.schema["categorical_features"]

        with st.form("predict_form"):
            c1, c2, c3 = st.columns(3)
            row = {}

            for i, col in enumerate(numeric_features):
                with [c1, c2, c3][i % 3]:
                    default = float(pd.to_numeric(X_all[col], errors="coerce").median()) if col in X_all.columns else 0.0
                    row[col] = st.number_input(col, value=default)

            for i, col in enumerate(categorical_features):
                with [c1, c2, c3][i % 3]:
                    opts = sorted(X_all[col].astype("string").fillna("Unknown").unique().tolist())
                    row[col] = st.selectbox(col, options=opts)

            submit = st.form_submit_button("🔮 Predict Churn Risk")
            if submit:
                X_new = pd.DataFrame([row], columns=X_all.columns)
                proba = float(st.session_state.best_model.predict_proba(X_new)[:, 1][0])
                label = "Yes" if proba >= 0.5 else "No"

                m1, m2 = st.columns([1, 1.2])
                with m1:
                    st.metric("Predicted Churn", label)
                with m2:
                    st.metric("Churn Probability", f"{proba:.3f}")
                st.progress(min(max(proba, 0.0), 1.0))
    else:
        st.info("Click **Step 10- New Customer Prediction** in the sidebar to open the prediction form.")

    st.markdown("</div>", unsafe_allow_html=True)
