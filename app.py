"""
Credit Card Fraud Detection — Enterprise Dashboard
Professional ML-powered risk intelligence for transaction monitoring.
"""

import math
import os
import io
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "fraud_dataset_clustered.csv")
MODEL_PATH = os.path.join(BASE_DIR, "fraud_model.pkl")
KMEANS_PATH = os.path.join(BASE_DIR, "kmeans_model.pkl")
KMEANS_SCALER_PATH = os.path.join(BASE_DIR, "kmeans_scaler.pkl")
PCA_PATH = os.path.join(BASE_DIR, "pca_model.pkl")

REQUIRED_COLUMNS = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
    "fraud",
]

# 3 behaviour features (for Behaviour Analytics boxplots)
KMEANS_FEATURES = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
]

# All 7 input features for clustering & PCA (same as notebook: X_cluster = df.drop(columns=["fraud", "Cluster"]))
CLUSTER_FEATURES = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]

# Column order expected by the trained model (must match training): 7 inputs + cluster
FEATURE_COLUMNS = CLUSTER_FEATURES + ["cluster"]

# -----------------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# DESIGN SYSTEM — Clean light theme (white cards, dark text, clear charts)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    :root {
        --bg-page:      #f0f4f8;
        --bg-card:      #ffffff;
        --bg-elevated:  #f6f8fa;
        --border:       #e2e8f0;
        --text-primary: #1e293b;
        --text-secondary: #475569;
        --text-muted:   #64748b;
        --accent:       #2563eb;
        --accent-hover: #1d4ed8;
        --success:     #059669;
        --warning:     #d97706;
        --danger:      #dc2626;
        --radius: 10px;
        --shadow: 0 1px 3px rgba(0,0,0,0.08);
        --shadow-hover: 0 4px 12px rgba(0,0,0,0.1);
    }

    [data-testid="stAppViewContainer"] {
        background: var(--bg-page) !important;
    }
    .main .block-container {
        padding: 1.5rem 2rem 2rem !important;
        max-width: 1400px !important;
    }
    div[data-testid="stDecoration"] { display: none !important; }

    .enterprise-header {
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
        border: none;
        border-radius: var(--radius);
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        box-shadow: var(--shadow-hover);
    }
    .enterprise-header h1 {
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .enterprise-header .subtitle {
        color: rgba(255,255,255,0.9);
        font-size: 0.95rem;
        margin: 0;
    }
    .enterprise-header .badge {
        display: inline-block;
        background: rgba(255,255,255,0.25);
        color: #fff;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        margin-top: 0.75rem;
    }

    .card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: var(--shadow);
    }
    .card-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1.25rem;
        margin-bottom: 2rem;
    }
    .kpi-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1.25rem;
        text-align: center;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        box-shadow: var(--shadow);
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: var(--shadow-hover);
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: var(--text-primary);
        line-height: 1.2;
    }
    .kpi-value.accent { color: var(--accent); }
    .kpi-value.success { color: var(--success); }
    .kpi-value.danger { color: var(--danger); }
    .kpi-label {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin-top: 0.35rem;
    }

    .prediction-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 2rem;
        margin: 2rem 0;
        box-shadow: var(--shadow);
    }
    .prediction-card h3 {
        font-size: 1.1rem;
        color: var(--text-primary);
        margin: 0 0 1.25rem 0;
    }
    .risk-gauge-wrap { margin: 1rem 0 1.5rem 0; }
    .risk-gauge-label {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
        color: var(--text-primary);
    }
    .risk-gauge-bar {
        height: 10px;
        background: var(--bg-elevated);
        border-radius: 5px;
        overflow: hidden;
        border: 1px solid var(--border);
    }
    .risk-gauge-fill {
        height: 100%;
        border-radius: 5px;
        transition: width 0.4s ease;
    }
    .result-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-top: 0.75rem;
    }
    .result-badge.safe { background: #d1fae5; color: #065f46; border: 1px solid #059669; }
    .result-badge.fraud { background: #fee2e2; color: #991b1b; border: 1px solid #dc2626; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: var(--bg-card);
        padding: 0.35rem;
        border-radius: var(--radius);
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
    }
    .stTabs [data-baseweb="tab"] {
        background: var(--bg-elevated) !important;
        color: var(--text-secondary) !important;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: var(--accent) !important;
        color: #fff !important;
    }

    section[data-testid="stSidebar"] {
        background: var(--bg-card) !important;
        border-right: 1px solid var(--border);
        box-shadow: 2px 0 8px rgba(0,0,0,0.04);
    }
    section[data-testid="stSidebar"] .stMarkdown { color: var(--text-primary) !important; }
    section[data-testid="stSidebar"] label { color: var(--text-secondary) !important; }

    .stButton > button {
        background: var(--accent) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.25rem !important;
        transition: background 0.2s ease;
    }
    .stButton > button:hover {
        background: var(--accent-hover) !important;
    }

    .stDataFrame { border-radius: 8px; overflow: hidden; box-shadow: var(--shadow); }
    .stDataFrame table { border: 1px solid var(--border) !important; }

    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 1rem;
    }
    .stPyplot fig { background: #fff !important; }

    /* Risk prediction input boxes — bordered */
    div[data-testid="stNumberInput"] > div,
    div[data-testid="stSelectbox"] > div {
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        padding: 4px 8px !important;
    }
    div[data-testid="stNumberInput"] input {
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_dataset(df: pd.DataFrame) -> list:
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def get_model(algo_name: str):
    if algo_name == "Logistic Regression":
        return LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    if algo_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=250,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
    if algo_name == "Neural Network":
        return MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=500,
            random_state=42,
        )
    if algo_name == "SVM":
        return SVC(kernel="rbf", probability=True, random_state=42, class_weight="balanced")
    if algo_name == "XGBoost" and XGBOOST_AVAILABLE:
        return XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            eval_metric="logloss",
        )
    return None


def smooth_prob_for_display(prob: float, temperature: float = 2.5) -> float:
    if prob is None:
        return None
    eps = 1e-6
    p = max(eps, min(1 - eps, prob))
    logit = math.log(p / (1 - p))
    logit_s = logit / temperature
    return 1.0 / (1.0 + math.exp(-logit_s))


def format_fraud_risk(prob: float) -> str:
    if prob is None:
        return "N/A"
    return f"{prob:.2%}"


def get_risk_band(prob: float) -> tuple:
    if prob is None:
        return "Unknown", "#64748b"
    if prob < 0.15:
        return "Low", "#059669"
    if prob < 0.50:
        return "Medium", "#d97706"
    return "High", "#dc2626"


# Human-readable feature names for risk drivers
FEATURE_LABELS = {
    "distance_from_home": "Distance from home",
    "distance_from_last_transaction": "Distance from last transaction",
    "ratio_to_median_purchase_price": "Ratio to median purchase price",
    "repeat_retailer": "Repeat retailer",
    "used_chip": "Chip used",
    "used_pin_number": "PIN used",
    "online_order": "Online order",
    "cluster": "Behaviour cluster",
}


def get_risk_drivers(row: pd.DataFrame, model, kmeans, scaler_k, df_ref: pd.DataFrame) -> tuple:
    """
    Return (increases_risk, decreases_risk) — lists of (feature_key, contribution, short_reason).
    Contribution = current_prob - prob_when_feature_set_to_baseline; positive = increases risk.
    """
    if not hasattr(model, "predict_proba"):
        return [], []
    prob_base = float(model.predict_proba(row)[0][1])
    baseline = {}
    for col in FEATURE_COLUMNS:
        if col not in df_ref.columns:
            continue
        if col == "cluster":
            continue
        s = df_ref[col].dropna()
        if s.dtype.kind in "fc":
            baseline[col] = float(s.median())
        else:
            baseline[col] = int(s.mode().iloc[0]) if len(s.mode()) else 0

    def predict_row(r: pd.DataFrame):
        r = r.copy()
        k_in = r[CLUSTER_FEATURES].values
        if scaler_k is not None:
            k_in = scaler_k.transform(k_in)
        r["cluster"] = kmeans.predict(k_in)
        r = r.reindex(columns=FEATURE_COLUMNS).fillna(0)
        return float(model.predict_proba(r)[0][1])

    increases, decreases = [], []
    all_positive, all_negative = [], []  # for fallback when risk is extreme
    for col in ["distance_from_home", "distance_from_last_transaction", "ratio_to_median_purchase_price",
                "repeat_retailer", "used_chip", "used_pin_number", "online_order"]:
        if col not in row.columns or col not in baseline:
            continue
        r_mod = row.copy()
        r_mod[col] = baseline[col]
        prob_neutral = predict_row(r_mod)
        contrib = prob_base - prob_neutral
        label = FEATURE_LABELS.get(col, col)
        if contrib > 0:
            all_positive.append((col, contrib, label))
            if contrib > 0.001:
                increases.append((col, contrib, label))
        elif contrib < 0:
            all_negative.append((col, -contrib, label))
            if contrib < -0.001:
                decreases.append((col, -contrib, label))

    # When risk is very high/low, show top contributors even if below threshold so we always explain
    if prob_base >= 0.9 and not increases and all_positive:
        all_positive.sort(key=lambda x: -x[1])
        increases = all_positive[:5]
    if prob_base <= 0.1 and not decreases and all_negative:
        all_negative.sort(key=lambda x: -x[1])
        decreases = all_negative[:5]

    increases.sort(key=lambda x: -x[1])
    decreases.sort(key=lambda x: -x[1])
    return increases, decreases


def model_to_bytes(model_obj) -> io.BytesIO:
    buf = io.BytesIO()
    joblib.dump(model_obj, buf)
    buf.seek(0)
    return buf


def fig_to_image(fig, **savefig_kw):
    """Save matplotlib figure to PNG bytes for equal-size display in columns."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100, facecolor="white", **savefig_kw)
    buf.seek(0)
    return buf


def train_pipeline(df: pd.DataFrame, algo_name: str, progress_callback=None):
    df = df.copy()
    def update(pct, msg):
        if progress_callback:
            progress_callback(pct, msg)

    update(5, "Preparing data...")
    for col in REQUIRED_COLUMNS:
        if col != "fraud":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["fraud"] = pd.to_numeric(df["fraud"], errors="coerce").fillna(0).astype(int)
    df = df.dropna()

    update(20, "Clustering (KMeans on 7 features, same as notebook)...")
    scaler_k = StandardScaler()
    X_cluster = df[CLUSTER_FEATURES].values
    X_k = scaler_k.fit_transform(X_cluster)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_k)

    update(30, "PCA for cluster visualization (7 features → PC1, PC2)...")
    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_k)

    update(45, f"Training {algo_name}...")
    X = df.drop(["fraud"], axis=1)
    y = df["fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    base = get_model(algo_name)
    if base is None:
        raise RuntimeError("Algorithm not available. Install xgboost if needed.")
    model = CalibratedClassifierCV(base, cv=5, method="sigmoid")
    model.fit(X_train, y_train)

    update(75, "Evaluating...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    roc_auc = None
    roc_plot = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_plot = (fpr, tpr)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    update(100, "Done")
    return df, model, kmeans, scaler_k, pca, report, cm, acc, roc_auc, roc_plot


# -----------------------------------------------------------------------------
# SIDEBAR — Model & data admin
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ Fraud Detection Dashboard")
    st.markdown("---")
    st.markdown("**Model & data**")
    algo_options = ["Logistic Regression", "Random Forest", "Neural Network", "SVM"]
    algo_options.append("XGBoost" if XGBOOST_AVAILABLE else "XGBoost (install xgboost)")
    algo = st.selectbox("Algorithm", algo_options, label_visibility="collapsed")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if uploaded:
        try:
            up_df = pd.read_csv(uploaded)
            missing = validate_dataset(up_df)
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                st.caption(f"✓ {len(up_df):,} rows")
        except Exception as e:
            st.error(str(e))

    retrain = st.button("Retrain model", use_container_width=True)
    if retrain and uploaded and algo != "XGBoost (install xgboost)":
        try:
            uploaded.seek(0)
            up_df = pd.read_csv(uploaded)
            if validate_dataset(up_df):
                st.error("Fix columns and re-upload.")
            else:
                prog = st.progress(0, text="Training...")
                def update_prog(pct, msg):
                    prog.progress(pct / 100, text=msg)
                df_out, model, kmeans, scaler_k, pca, report, cm, acc, roc_auc, roc_plot = train_pipeline(
                    up_df, algo, progress_callback=update_prog
                )
                df_out.to_csv(DATA_PATH, index=False)
                joblib.dump(model, MODEL_PATH)
                joblib.dump(kmeans, KMEANS_PATH)
                joblib.dump(scaler_k, KMEANS_SCALER_PATH)
                joblib.dump(pca, PCA_PATH)
                prog.progress(1.0, text="Saved.")
                st.success("Model retrained and saved.")
                st.cache_data.clear()
                st.rerun()
        except Exception as e:
            st.exception(e)

    st.markdown("---")
    if os.path.exists(MODEL_PATH):
        try:
            m = joblib.load(MODEL_PATH)
            st.download_button(
                "Download model (.pkl)",
                data=model_to_bytes(m),
                file_name="fraud_model.pkl",
                mime="application/octet-stream",
                use_container_width=True,
            )
        except Exception:
            pass

# -----------------------------------------------------------------------------
# MAIN — Load data or show first-run state
# -----------------------------------------------------------------------------
if not os.path.exists(DATA_PATH):
    st.markdown("""
    <div class="enterprise-header">
        <h1>🛡️ Credit Card Fraud Detection System</h1>
        <p class="subtitle">Transaction monitoring and risk scoring powered by ML</p>
        <span class="badge">Enterprise</span>
    </div>
    """, unsafe_allow_html=True)
    st.info("**No dataset loaded.** Upload a CSV with the required columns (see PROJECT_GUIDE.md) and click **Retrain model** in the sidebar to create the clustered dataset and train the model. You can use `Data_11_Credit_Card_Fraud_Detection_Dataset.csv`.")
    st.stop()

try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()

# Validate required columns
missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {', '.join(missing)}. Please upload a valid CSV and retrain.")
    st.stop()

# Work on a copy and ensure numeric types
df = df.copy()
for col in REQUIRED_COLUMNS:
    if col not in df.columns:
        continue
    if col == "fraud":
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    else:
        df[col] = pd.to_numeric(df[col], errors="coerce")
if "cluster" in df.columns:
    df["cluster"] = pd.to_numeric(df["cluster"], errors="coerce").fillna(0).astype(int)

# -----------------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------------
st.markdown("""
<div class="enterprise-header">
    <h1>🛡️ Credit Card Fraud Detection System</h1>
    <p class="subtitle">Transaction monitoring and risk scoring powered by ML</p>
    <span class="badge">Enterprise</span>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# KPI STRIP
# -----------------------------------------------------------------------------
total = int(len(df))
fraud = int(df["fraud"].sum()) if "fraud" in df.columns else 0
legit = total - fraud
fraud_pct = (fraud / total * 100) if total else 0

st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-value">{total:,}</div>
        <div class="kpi-label">Total transactions</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-value danger">{fraud:,}</div>
        <div class="kpi-label">Fraudulent</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-value success">{legit:,}</div>
        <div class="kpi-label">Legitimate</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-value accent">{fraud_pct:.2f}%</div>
        <div class="kpi-label">Fraud rate</div>
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TABS
# -----------------------------------------------------------------------------
tab_overview, tab_behaviour, tab_clusters, tab_model = st.tabs([
    "Overview",
    "Behaviour analytics",
    "Clusters",
    "Model performance",
])

with tab_overview:
    try:
        st.markdown('<p class="section-title">Dataset overview</p>', unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True, height=320)
        if "fraud" in df.columns:
            st.markdown("**Transaction class distribution**")
            fig, ax = plt.subplots(figsize=(6, 3))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")
            for spine in ax.spines.values():
                spine.set_color("#e2e8f0")
            ax.tick_params(colors="#475569")
            ax.set_ylabel("Number of transactions", color="#475569")
            ax.set_xlabel("")
            ax.yaxis.label.set_fontsize(10)
            _palette = {0: "#059669", 1: "#dc2626", "0": "#059669", "1": "#dc2626"}
            sns.countplot(x="fraud", data=df, hue="fraud", palette=_palette, legend=False, ax=ax)
            ax.set_xticklabels(["Legitimate", "Fraudulent"])
            ax.set_title("Legitimate vs fraudulent transaction count", fontsize=12, color="#475569")
            # Add value labels on each bar
            for container in ax.containers:
                ax.bar_label(container, fmt="%d", label_type="edge", color="#475569", fontsize=10)
            st.pyplot(fig)
            plt.close(fig)
    except Exception as e:
        st.error("Overview section error")
        st.exception(e)

with tab_behaviour:
    try:
        st.markdown('<p class="section-title">Behaviour vs fraud</p>', unsafe_allow_html=True)
        _palette = {0: "#059669", 1: "#dc2626", "0": "#059669", "1": "#dc2626"}
        boxplot_figs = []
        for f in KMEANS_FEATURES:
            if f not in df.columns or "fraud" not in df.columns:
                continue
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")
            for spine in ax.spines.values():
                spine.set_color("#e2e8f0")
            ax.tick_params(colors="#475569")
            sns.boxplot(x="fraud", y=f, data=df, ax=ax, palette=_palette)
            ax.set_ylabel(f, color="#475569")
            boxplot_figs.append(fig)
        num = df.select_dtypes(include=["number"])
        corr_fig = None
        if "fraud" in num.columns:
            corr_series = num.corr()["fraud"].drop(["fraud", "cluster"], errors="ignore").sort_values(ascending=True)
            if len(corr_series) > 0:
                corr_fig, ax = plt.subplots(figsize=(6, 4))
                corr_fig.patch.set_facecolor("#ffffff")
                ax.set_facecolor("#ffffff")
                colors = ["#dc2626" if x < 0 else "#059669" for x in corr_series.values]
                bars = ax.barh(corr_series.index, corr_series.values, color=colors, edgecolor="#e2e8f0")
                ax.axvline(0, color="#475569", linewidth=0.8, linestyle="-")
                max_abs = max(abs(corr_series.min()), abs(corr_series.max()), 0.1)
                ax.set_xlim(-max_abs - 0.05, max_abs + 0.05)
                ax.set_xlabel("Correlation with fraud", color="#475569")
                ax.tick_params(colors="#475569")
                for spine in ax.spines.values():
                    spine.set_color("#e2e8f0")
                for bar, val in zip(bars, corr_series.values):
                    ax.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
                            f"{val:.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=9, color="#1e293b")
        # Side-by-side: render as images so both get equal column width and same display size
        if len(boxplot_figs) >= 2:
            b1, b2 = st.columns(2)
            with b1:
                st.image(fig_to_image(boxplot_figs[0]), use_container_width=True)
                plt.close(boxplot_figs[0])
            with b2:
                st.image(fig_to_image(boxplot_figs[1]), use_container_width=True)
                plt.close(boxplot_figs[1])
        if len(boxplot_figs) == 3 or corr_fig is not None:
            b3, b4 = st.columns(2)
            with b3:
                if len(boxplot_figs) >= 3:
                    st.image(fig_to_image(boxplot_figs[2]), use_container_width=True)
                    plt.close(boxplot_figs[2])
            with b4:
                if corr_fig is not None:
                    st.image(fig_to_image(corr_fig), use_container_width=True)
                    plt.close(corr_fig)
        elif len(boxplot_figs) == 1:
            st.image(fig_to_image(boxplot_figs[0]), use_container_width=True)
            plt.close(boxplot_figs[0])
            if corr_fig is not None:
                st.image(fig_to_image(corr_fig), use_container_width=True)
                plt.close(corr_fig)
        elif corr_fig is not None:
            st.image(fig_to_image(corr_fig), use_container_width=True)
            plt.close(corr_fig)
        # Categorical variables vs fraud (count by category, colored by fraud)
        cat_vars = ["repeat_retailer", "used_chip", "used_pin_number", "online_order"]
        cat_labels = {"repeat_retailer": "Repeat retailer", "used_chip": "Chip used", "used_pin_number": "PIN used", "online_order": "Online order"}
        if "fraud" in df.columns:
            st.markdown("**Categorical variables vs fraud**")
            cat_figs = []
            for col in cat_vars:
                if col not in df.columns:
                    continue
                fig, ax = plt.subplots(figsize=(5, 3.5))
                fig.patch.set_facecolor("#ffffff")
                ax.set_facecolor("#ffffff")
                for spine in ax.spines.values():
                    spine.set_color("#e2e8f0")
                ax.tick_params(colors="#475569")
                sns.countplot(x=col, hue="fraud", data=df, palette=_palette, ax=ax)
                ax.set_xticklabels(["No", "Yes"])
                ax.set_xlabel(cat_labels.get(col, col), color="#475569")
                ax.set_ylabel("Count", color="#475569")
                ax.set_title(cat_labels.get(col, col) + " vs fraud", fontsize=11, color="#475569")
                ax.legend(title="", labels=["Legitimate", "Fraudulent"], loc="upper right")
                for container in ax.containers:
                    ax.bar_label(container, fmt="%d", label_type="edge", color="#475569", fontsize=9)
                cat_figs.append((fig, col))
            if cat_figs:
                for i in range(0, len(cat_figs), 2):
                    c1, c2 = st.columns(2)
                    with c1:
                        fig, _ = cat_figs[i]
                        st.image(fig_to_image(fig), use_container_width=True)
                        plt.close(fig)
                    with c2:
                        if i + 1 < len(cat_figs):
                            fig, _ = cat_figs[i + 1]
                            st.image(fig_to_image(fig), use_container_width=True)
                            plt.close(fig)
        if not boxplot_figs and corr_fig is None and "fraud" not in df.columns:
            st.info("No numeric features to show.")
    except Exception as e:
        st.error("Behaviour analytics error")
        st.exception(e)

with tab_clusters:
    try:
        st.markdown('<p class="section-title">Cluster segmentation (PC1 vs PC2)</p>', unsafe_allow_html=True)
        if "cluster" in df.columns and all(c in df.columns for c in CLUSTER_FEATURES):
            X_k = df[CLUSTER_FEATURES].values
            scaler_k = None
            if os.path.exists(KMEANS_SCALER_PATH):
                scaler_k = joblib.load(KMEANS_SCALER_PATH)
            if scaler_k is not None:
                X_k = scaler_k.transform(X_k)
            else:
                scaler_k = StandardScaler()
                X_k = scaler_k.fit_transform(X_k)
            pca_obj = None
            if os.path.exists(PCA_PATH):
                pca_obj = joblib.load(PCA_PATH)
            if pca_obj is not None:
                X_pca = pca_obj.transform(X_k)
            else:
                pca_obj = PCA(n_components=2, random_state=42)
                X_pca = pca_obj.fit_transform(X_k)
            df_plot = df.copy()
            df_plot["PC1"] = X_pca[:, 0]
            df_plot["PC2"] = X_pca[:, 1]
            fig, ax = plt.subplots(figsize=(7, 4))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")
            for spine in ax.spines.values():
                spine.set_color("#e2e8f0")
            ax.tick_params(colors="#475569")
            ax.grid(True, linestyle="-", alpha=0.3, color="#94a3b8")
            CLUSTER_COLORS = ["#2563eb", "#dc2626", "#059669"]
            sns.scatterplot(
                x=df_plot["PC1"],
                y=df_plot["PC2"],
                hue=df_plot["cluster"].astype(int),
                palette=CLUSTER_COLORS,
                s=30,
                alpha=0.8,
                ax=ax,
            )
            # Plot cluster centroids in PCA space (same as notebook)
            if os.path.exists(KMEANS_PATH):
                kmeans = joblib.load(KMEANS_PATH)
                centroids_scaled = kmeans.cluster_centers_
                centroids_pca = pca_obj.transform(centroids_scaled)
                ax.scatter(
                    centroids_pca[:, 0],
                    centroids_pca[:, 1],
                    marker="X",
                    s=150,
                    c="black",
                    edgecolors="white",
                    linewidths=1.5,
                    zorder=5,
                    label="Centroids",
                )
            ax.set_xlabel("Principal Component 1", color="#475569")
            ax.set_ylabel("Principal Component 2", color="#475569")
            ax.set_title("KMeans Clusters (PCA Projection)", fontsize=14, color="#475569")
            st.pyplot(fig)
            plt.close(fig)

            # Cluster profile table (mean of each feature and fraud rate per cluster)
            st.markdown("**Cluster profile (mean by cluster)**")
            table_cols = ["cluster"] + CLUSTER_FEATURES + (["fraud"] if "fraud" in df.columns else [])
            cluster_profile = df.groupby("cluster", as_index=False)[[c for c in table_cols if c != "cluster" and c in df.columns]].mean()
            cluster_profile.insert(0, "Cluster", cluster_profile.pop("cluster").astype(int))
            cluster_profile = cluster_profile.round(6)
            st.dataframe(cluster_profile, use_container_width=True)
        else:
            st.info("Retrain the model to generate cluster labels.")
    except Exception as e:
        st.error("Clusters section error")
        st.exception(e)

with tab_model:
    st.markdown('<p class="section-title">Model performance</p>', unsafe_allow_html=True)
    if not os.path.exists(MODEL_PATH):
        st.warning("No trained model. Upload data and retrain from the sidebar.")
    else:
        try:
            model = joblib.load(MODEL_PATH)
            # Use only columns the model expects (same order as training)
            use_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
            if "fraud" not in df.columns or len(use_cols) < len(FEATURE_COLUMNS):
                st.warning("Dataset missing columns the model needs. Retrain with the full dataset.")
            else:
                X = df[use_cols]
                y = df["fraud"]
                y_pred = model.predict(X)
                acc = accuracy_score(y, y_pred)
                roc_auc = None
                roc_data = None
                if hasattr(model, "predict_proba"):
                    y_proba = model.predict_proba(X)[:, 1]
                    roc_auc = roc_auc_score(y, y_proba)
                    fpr, tpr, _ = roc_curve(y, y_proba)
                    roc_data = (fpr, tpr)
                c1, c2 = st.columns(2)
                roc_str = f"{roc_auc:.4f}" if roc_auc is not None else "N/A"
                with c1:
                    st.markdown(f"""
                    <div style="background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.08);">
                        <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.25rem;">Accuracy (full data)</div>
                        <div style="font-size: 1.5rem; font-weight: 700; color: var(--text-primary);">{acc:.4f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    st.markdown(f"""
                    <div style="background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.08);">
                        <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.25rem;">ROC-AUC</div>
                        <div style="font-size: 1.5rem; font-weight: 700; color: var(--text-primary);">{roc_str}</div>
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown("**Classification report**")
                st.dataframe(pd.DataFrame(classification_report(y, y_pred, output_dict=True)).T, use_container_width=True)
                st.markdown("**Confusion matrix & ROC curve**")
                cm = confusion_matrix(y, y_pred)
                m1, m2 = st.columns(2)
                with m1:
                    fig, ax = plt.subplots(figsize=(4, 3))
                    fig.patch.set_facecolor("#ffffff")
                    ax.set_facecolor("#ffffff")
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "Count"}, annot_kws={"size": 12, "weight": "bold"})
                    ax.set_xlabel("Predicted", color="#475569")
                    ax.set_ylabel("Actual", color="#475569")
                    ax.tick_params(colors="#475569")
                    for spine in ax.spines.values():
                        spine.set_color("#e2e8f0")
                    for t in ax.texts:
                        val = int(t.get_text())
                        t.set_color("white" if val > 5000 else "#1e293b")
                        t.set_weight("bold")
                    st.pyplot(fig)
                    plt.close(fig)
                with m2:
                    if roc_data:
                        fpr, tpr = roc_data
                        fig2, ax2 = plt.subplots(figsize=(4, 3))
                        fig2.patch.set_facecolor("#ffffff")
                        ax2.set_facecolor("#ffffff")
                        ax2.plot(fpr, tpr, color="#2563eb", linewidth=2)
                        ax2.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", alpha=0.8)
                        ax2.set_xlabel("FPR", color="#475569")
                        ax2.set_ylabel("TPR", color="#475569")
                        ax2.tick_params(colors="#475569")
                        for spine in ax2.spines.values():
                            spine.set_color("#e2e8f0")
                        st.pyplot(fig2)
                        plt.close(fig2)
                    else:
                        st.info("ROC not available.")
        except Exception as e:
            st.error("Model evaluation failed.")
            st.exception(e)

# -----------------------------------------------------------------------------
# REAL-TIME PREDICTION (collapsible)
# -----------------------------------------------------------------------------
st.markdown("---")
with st.expander("⚡ Real-time risk prediction", expanded=False):
    with st.expander("📖 How do these inputs affect risk?", expanded=False):
        st.markdown("""
        **Inputs are grouped into two types:**

        - **Behaviour** (where & how much): *Distance from home*, *Distance from last transaction*, *Ratio to median purchase price* — these capture location and spending behaviour used for clustering and risk.
        - **Transaction & payment** (how the purchase was made): *Repeat retailer*, *Chip used*, *PIN used*, *Online order* — these describe the merchant, verification method, and channel (in-person vs online).

        | Input | Type | Effect on risk |
        |-------|------|-----------------|
        | **Distance from home** | Behaviour | Higher values usually **increase** risk — a transaction far from the cardholder’s home is more often fraud. |
        | **Distance from last transaction** | Behaviour | Larger values can **increase** risk — a big jump in location between the last and current transaction is more suspicious. |
        | **Ratio to median purchase price** | Behaviour | Higher ratio (spending much more than usual) tends to **increase** risk — unusual amounts are more common in fraud. |
        | **Repeat retailer** | Transaction & payment | Same merchant as before is often slightly **lower** risk; new merchant can be slightly higher risk. |
        | **Chip used** | Transaction & payment | **Yes** usually **lowers** risk — chip (EMV) is harder to counterfeit than a swipe. |
        | **PIN used** | Transaction & payment | **Yes** usually **lowers** risk — PIN adds a second factor of authentication. |
        | **Online order** | Transaction & payment | **Yes** often **increases** risk — card-not-present transactions are easier to use fraudulently. |

        Your **exact** risk is computed by the model from all inputs together. After you click *Predict*, the *Why this risk level?* section shows which of your inputs are pushing risk up or down.
        """)
    stats = {}
    for col in KMEANS_FEATURES:
        if col in df.columns:
            stats[col] = {"min": float(df[col].min()), "max": float(df[col].max()), "med": float(df[col].median())}

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        distance_home = st.number_input(
            "Distance from home",
            min_value=0.0,
            value=float(stats.get("distance_from_home", {}).get("med", 10)),
            format="%.2f",
            help="Distance from cardholder home",
        )
    with c2:
        distance_last = st.number_input(
            "Distance from last transaction",
            min_value=0.0,
            value=float(stats.get("distance_from_last_transaction", {}).get("med", 1.0)),
            format="%.2f",
        )
    with c3:
        ratio_purchase = st.number_input(
            "Ratio to median purchase price",
            min_value=0.0,
            value=float(stats.get("ratio_to_median_purchase_price", {}).get("med", 1.0)),
            format="%.2f",
        )
    with c4:
        repeat = st.selectbox("Repeat retailer", ["No", "Yes"])

    c5, c6, c7 = st.columns(3)
    with c5:
        chip = st.selectbox("Chip used", ["No", "Yes"])
    with c6:
        pin = st.selectbox("PIN used", ["No", "Yes"])
    with c7:
        online = st.selectbox("Online order", ["No", "Yes"])

    predict_clicked = st.button("Predict fraud risk")

    if predict_clicked:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(KMEANS_PATH):
            st.error("Model or KMeans missing. Retrain from the sidebar.")
        else:
            try:
                model = joblib.load(MODEL_PATH)
                kmeans = joblib.load(KMEANS_PATH)
                scaler_k = joblib.load(KMEANS_SCALER_PATH) if os.path.exists(KMEANS_SCALER_PATH) else None

                row = pd.DataFrame([[
                    distance_home,
                    distance_last,
                    ratio_purchase,
                    1 if repeat == "Yes" else 0,
                    1 if chip == "Yes" else 0,
                    1 if pin == "Yes" else 0,
                    1 if online == "Yes" else 0,
                ]], columns=[
                    "distance_from_home",
                    "distance_from_last_transaction",
                    "ratio_to_median_purchase_price",
                    "repeat_retailer",
                    "used_chip",
                    "used_pin_number",
                    "online_order",
                ])
                k_in = row[CLUSTER_FEATURES].values
                if scaler_k is not None:
                    k_in = scaler_k.transform(k_in)
                row["cluster"] = kmeans.predict(k_in)
                row = row.reindex(columns=FEATURE_COLUMNS).fillna(0)

                pred = int(model.predict(row)[0])
                prob = None
                if hasattr(model, "predict_proba"):
                    prob = float(model.predict_proba(row)[0][1])
                display_prob = prob
                risk_str = format_fraud_risk(display_prob)
                band_name, band_color = get_risk_band(display_prob)
                risk_pct = (display_prob if display_prob is not None else 0) * 100

                st.markdown(f"""
                <div class="prediction-card">
                    <h3>Result</h3>
                    <div class="risk-gauge-wrap">
                        <div class="risk-gauge-label">
                            <span>Fraud risk</span>
                            <span style="font-weight:700;color:{band_color};">{risk_str} · {band_name}</span>
                        </div>
                        <div class="risk-gauge-bar">
                            <div class="risk-gauge-fill" style="width:{min(100, risk_pct)}%;background:{band_color};"></div>
                        </div>
                    </div>
                    <div class="result-badge {'fraud' if pred == 1 else 'safe'}">
                        {'🚨 Flagged as fraud' if pred == 1 else '✔ Cleared'}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Why this risk? — drivers based on inputs
                inc, dec = get_risk_drivers(row, model, kmeans, scaler_k, df)
                st.markdown("**Why this risk level?**")
                col_inc, col_dec = st.columns(2)
                with col_inc:
                    if inc:
                        st.caption("Increases risk")
                        for _, contrib, label in inc:
                            st.markdown(f"- {label} **(+{contrib:.1%})**")
                    else:
                        st.caption("Increases risk")
                        st.caption("_None above threshold_")
                with col_dec:
                    if dec:
                        st.caption("Decreases risk")
                        for _, contrib, label in dec:
                            st.markdown(f"- {label} **(-{contrib:.1%})**")
                    else:
                        st.caption("Decreases risk")
                        st.caption("_None above threshold_")
            except Exception as e:
                st.error("Prediction failed.")
                st.exception(e)

st.markdown("---")
st.caption("Credit Card Fraud Detection System · Enterprise Dashboard · Confidential")
