import math
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os
import io
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

# ===== Optional XGBoost =====
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ================= GLOBAL CSS (FINAL FIX) =================
st.markdown("""
<style>

/* ================= GLOBAL THEME ================= */
html, body, [class*="css"]{
    color:#EAECEE;
    background-color:#0B0F1A !important;
}

.block-container{
    padding-top:0rem !important;
}

/* Remove Streamlit top decoration line */
div[data-testid="stDecoration"]{
    display:none !important;
}

/* ================= REMOVE ALL EXTRA BLACK BARS ================= */
/* These wrappers create the dark rounded bars in some Streamlit versions */
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stVerticalBlock"],
div[data-testid="stBlock"],
div[data-testid="stContainer"]{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Remove any HR separators */
hr{
    display:none !important;
}

/* Remove extra top spacing that can appear */
div[data-testid="stAppViewContainer"] > .main{
    padding-top: 0px !important;
    margin-top: 0px !important;
}

/* ================= HEADER ================= */
.full-header{
    width:100vw;
    position:relative;
    left:50%;
    right:50%;
    margin-left:-50vw;
    margin-right:-50vw;

    background: radial-gradient(circle at top,
        #13213f 0%,
        #0E1D39 40%,
        #081325 85%,
        #020617 100%
    );

    min-height:260px;

    display:flex;
    flex-direction:column;
    justify-content:center;
    align-items:center;

    padding:60px 180px 55px 180px;

    border-bottom:1px solid rgba(255,255,255,0.10);

    box-shadow:
        inset 0 -18px 35px rgba(0,0,0,0.45),
        inset 0 12px 32px rgba(255,255,255,0.04),
        0 8px 25px rgba(0,0,0,0.45);
}

.header-title{
    display:flex;
    align-items:center;
    gap:14px;
    color:white;
    font-size:46px;
    font-weight:900;
    text-align:center;
}

.header-sub{
    color:#D0D6E2;
    font-size:18px;
    margin-top:12px;
}

/* ================= SECTION BOXES ================= */
.section-box{
    background:#0F172A;
    padding:16px;
    border-radius:12px;
    border:1px solid #1F2937;
    margin-bottom:16px;
}

/* ================= METRIC CARDS ================= */
.metric-card{
    background:#111827;
    padding:15px;
    border-radius:10px;
    border:1px solid #1F2937;
    text-align:center;
}
.metric-value{
    font-size:26px;
    font-weight:800;
    color:#22C55E;
}
.metric-label{
    color:#9CA3AF;
    font-size:13px;
}

/* ================= TABS ================= */
.stTabs [role="tablist"]{
    justify-content:center;
}

.stTabs [role="tab"]{
    background:white;
    border-radius:8px;
    padding:10px 18px;
    margin:4px;
    color:#111827;
    border:1px solid #d1d5db;
    font-weight:600;
}

.stTabs [aria-selected="true"]{
    background:#2563EB !important;
    color:white !important;
    border:1px solid #2563EB !important;
}

/* ================= SIDEBAR ARROW (MAKE IT VISIBLE ON DARK HEADER) ================= */
/* Make arrow icon white (important on dark header) */
button[kind="header"] svg{
    color: white !important;
    fill: white !important;
}

/* Style the arrow button itself */
button[kind="header"]{
    background: rgba(255,255,255,0.10) !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    border-radius: 12px !important;
    padding: 8px 10px !important;

    backdrop-filter: blur(10px) !important;
    -webkit-backdrop-filter: blur(10px) !important;

    box-shadow: 0 6px 18px rgba(0,0,0,0.35) !important;
    transition: all 0.25s ease-in-out !important;
}

/* Hover effect */
button[kind="header"]:hover{
    background: rgba(255,255,255,0.18) !important;
    border: 1px solid rgba(255,255,255,0.30) !important;
    transform: scale(1.03);
}

/* Keep sidebar background default (do not force dark) */
section[data-testid="stSidebar"]{
    background: white !important;
    color: #111827 !important;
}

section[data-testid="stSidebar"] *{
    color: #111827 !important;
}

/* ================= REMOVE THE OLD GHOST BAR FIX (NOT NEEDED NOW) ================= */
.section-box:first-of-type{
    display:none !important;
}

</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown("""
<div class="full-header">
    <div class="header-title">
        💳 Credit Card Fraud Analytics & Prediction Dashboard
    </div>
    <div class="header-sub">
        Premium Enterprise Risk Intelligence System
    </div>
</div>
""", unsafe_allow_html=True)


# ================= PATHS (AUTO WORKS IN SAME FOLDER) =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "fraud_dataset_clustered.csv")
MODEL_PATH = os.path.join(BASE_DIR, "fraud_model.pkl")
KMEANS_PATH = os.path.join(BASE_DIR, "kmeans_model.pkl")
KMEANS_SCALER_PATH = os.path.join(BASE_DIR, "kmeans_scaler.pkl")
META_PATH = os.path.join(BASE_DIR, "training_meta.json")


# ================= REQUIRED COLUMNS =================
REQUIRED_COLUMNS = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
    "fraud"
]


# ================= FUNCTIONS =================
@st.cache_data
def load_data(path):
    return pd.read_csv(path)


def validate_dataset(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return missing


def get_model(algo_name: str):
    if algo_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=250,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )

    if algo_name == "Logistic Regression":
        return LogisticRegression(
            max_iter=3000,
            class_weight="balanced"
        )

    if algo_name == "XGBoost":
        if not XGBOOST_AVAILABLE:
            return None
        return XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            eval_metric="logloss"
        )

    return None


def model_to_bytes(model_obj):
    buffer = io.BytesIO()
    joblib.dump(model_obj, buffer)
    buffer.seek(0)
    return buffer


def smooth_prob_for_display(prob: float, temperature: float = 2.5) -> float:
    """Pull extreme probabilities toward 0.5 for clearer display (model decision unchanged)."""
    if prob is None:
        return None
    eps = 1e-6
    p = max(eps, min(1 - eps, prob))
    logit = math.log(p / (1 - p))
    logit_s = logit / temperature
    return 1.0 / (1.0 + math.exp(-logit_s))


def format_fraud_risk(prob: float) -> str:
    """Display fraud probability; avoid misleading '0%' for very small values."""
    if prob is None:
        return "N/A"
    if prob < 0.001:
        return "<0.1%"
    if prob > 0.999:
        return ">99.9%"
    return f"{prob:.2%}"


def get_risk_band(prob: float) -> tuple:
    """Return (band_name, band_color) for Low/Medium/High risk."""
    if prob is None:
        return "Unknown", "#6B7280"
    if prob < 0.15:
        return "Low", "#22C55E"
    if prob < 0.50:
        return "Medium", "#F59E0B"
    return "High", "#EF4444"


def train_models(df, algo_name="Random Forest", progress_bar=None):
    df = df.copy()

    def update(p, msg):
        if progress_bar is not None:
            progress_bar.progress(p, text=msg)

    update(5, "Preparing dataset...")

    # Ensure numeric
    for col in REQUIRED_COLUMNS:
        if col != "fraud":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["fraud"] = pd.to_numeric(df["fraud"], errors="coerce").fillna(0).astype(int)

    df = df.dropna()

    update(20, "Training KMeans clustering...")

    # KMeans on 3 behaviour features — scale so no single feature dominates (like notebook)
    kmeans_features = [
        "distance_from_home",
        "distance_from_last_transaction",
        "ratio_to_median_purchase_price"
    ]
    kmeans_scaler = StandardScaler()
    X_kmeans = kmeans_scaler.fit_transform(df[kmeans_features])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_kmeans)

    update(45, f"Training {algo_name} model...")

    # ML model training
    X = df.drop(["fraud"], axis=1)
    y = df["fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    base_model = get_model(algo_name)
    if base_model is None:
        raise Exception("Selected algorithm not available. Install required package.")

    # Sigmoid (Platt) calibration gives smoother risk % than isotonic for tree models
    model = CalibratedClassifierCV(base_model, cv=5, method="sigmoid")
    model.fit(X_train, y_train)

    update(75, "Evaluating model performance...")

    y_pred = model.predict(X_test)

    # Metrics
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

    update(100, "Training complete ✅")

    metrics_dict = {
        "algorithm": algo_name,
        "train_rows": int(len(df)),
        "accuracy_test": float(acc),
        "roc_auc_test": float(roc_auc) if roc_auc is not None else None
    }

    return df, model, kmeans, kmeans_scaler, report, cm, metrics_dict, roc_plot


# ================= SIDEBAR: UPLOAD + RETRAIN + DOWNLOAD =================
st.sidebar.header("⚙️ Admin Panel")
st.sidebar.write("Upload a new dataset (same columns) and retrain the model.")

algo_options = ["Random Forest", "Logistic Regression"]
if XGBOOST_AVAILABLE:
    algo_options.append("XGBoost")
else:
    algo_options.append("XGBoost (install required)")

algo_selected = st.sidebar.selectbox("🧠 Choose Algorithm", algo_options)

uploaded_file = st.sidebar.file_uploader("📤 Upload New Dataset (CSV)", type=["csv"])
retrain_clicked = st.sidebar.button("🔁 Retrain Model")

# store last training in session
if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = None
if "last_model_bytes" not in st.session_state:
    st.session_state.last_model_bytes = None
if "last_algo" not in st.session_state:
    st.session_state.last_algo = None


if uploaded_file is not None:
    new_df = pd.read_csv(uploaded_file)

    missing_cols = validate_dataset(new_df)

    if missing_cols:
        st.sidebar.error("Dataset columns mismatch!")
        st.sidebar.write("Missing columns:")
        st.sidebar.write(missing_cols)
    else:
        st.sidebar.success("Dataset validated successfully ✅")
        st.sidebar.write(f"Rows: {len(new_df)}")

        if retrain_clicked:
            if algo_selected == "XGBoost (install required)":
                st.sidebar.error("XGBoost is not installed.")
                st.sidebar.code("pip install xgboost")
            else:
                progress = st.sidebar.progress(0, text="Starting training...")

                try:
                    clustered_df, model, kmeans, kmeans_scaler, report, cm, metrics_dict, roc_plot = train_models(
                        new_df,
                        algo_name=algo_selected,
                        progress_bar=progress
                    )

                    # Save updated dataset + models + cluster scaler
                    clustered_df.to_csv(DATA_PATH, index=False)
                    joblib.dump(model, MODEL_PATH)
                    joblib.dump(kmeans, KMEANS_PATH)
                    joblib.dump(kmeans_scaler, KMEANS_SCALER_PATH)

                    # Store for download button
                    st.session_state.last_metrics = metrics_dict
                    st.session_state.last_model_bytes = model_to_bytes(model)
                    st.session_state.last_algo = algo_selected

                    st.sidebar.success("Retraining completed & saved ✅")
                    st.success("Model retrained successfully. Dashboard updated with new dataset.")
                    st.cache_data.clear()
                    st.rerun()

                except Exception as e:
                    st.sidebar.error("Training failed ❌")
                    st.sidebar.exception(e)

# Download model button (works after retrain OR from disk)
if os.path.exists(MODEL_PATH):
    try:
        if st.session_state.last_model_bytes is not None:
            file_name = f"fraud_model_{st.session_state.last_algo.replace(' ', '_')}.pkl"
            data_bytes = st.session_state.last_model_bytes
        else:
            disk_model = joblib.load(MODEL_PATH)
            file_name = "fraud_model.pkl"
            data_bytes = model_to_bytes(disk_model)

        st.sidebar.download_button(
            "⬇️ Download Trained Model (.pkl)",
            data=data_bytes,
            file_name=file_name,
            mime="application/octet-stream"
        )
    except Exception:
        pass


# ================= LOAD MAIN DATA =================
if os.path.exists(DATA_PATH):
    df = load_data(DATA_PATH)
else:
    st.error("fraud_dataset_clustered.csv not found in the project folder.")
    st.stop()


# ================= DATASET OVERVIEW =================
st.markdown('<div class="section-box">', unsafe_allow_html=True)
st.subheader("📌 Dataset Overview")

c1, c2, c3 = st.columns(3)

total_txn = int(len(df))
fraud_txn = int(df["fraud"].sum())
legit_txn = int(total_txn - fraud_txn)

c1.markdown(f"""
<div class="metric-card">
    <div class="metric-value">{total_txn}</div>
    <div class="metric-label">Total Transactions</div>
</div>
""", unsafe_allow_html=True)

c2.markdown(f"""
<div class="metric-card">
    <div class="metric-value">{fraud_txn}</div>
    <div class="metric-label">Fraudulent Transactions</div>
</div>
""", unsafe_allow_html=True)

c3.markdown(f"""
<div class="metric-card">
    <div class="metric-value">{legit_txn}</div>
    <div class="metric-label">Legitimate Transactions</div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.write(df.head(5))
st.markdown('</div>', unsafe_allow_html=True)


# ================= TABS =================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Fraud Distribution",
    "📌 Behaviour Analytics",
    "📍 Cluster Intelligence",
    "🤖 Model Performance"
])

# ---------------- TAB 1 ----------------
with tab1:
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Fraud vs Non-Fraud Distribution")

    col = st.columns([1, 2, 1])
    with col[1]:
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.countplot(
            x="fraud",
            data=df,
            hue="fraud",
            palette={0: "green", 1: "red"},
            legend=False,
            ax=ax
        )
        ax.set_title("Fraud vs Non-Fraud Count")
        st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 2 ----------------
with tab2:
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Behaviour Risk Indicators")

    features = [
        "distance_from_home",
        "distance_from_last_transaction",
        "ratio_to_median_purchase_price"
    ]

    colA, colB = st.columns(2)
    with colA:
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.boxplot(x="fraud", y=features[0], data=df, ax=ax)
        ax.set_title("Distance from Home vs Fraud")
        st.pyplot(fig)

    with colB:
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.boxplot(x="fraud", y=features[1], data=df, ax=ax)
        ax.set_title("Distance from Last Transaction vs Fraud")
        st.pyplot(fig)

    colC, colD = st.columns(2)
    with colC:
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.boxplot(x="fraud", y=features[2], data=df, ax=ax)
        ax.set_title("Spending Ratio vs Fraud")
        st.pyplot(fig)

    with colD:
        numeric_df = df.select_dtypes(include=["int64", "float64"])
        corr = numeric_df.corr()["fraud"].sort_values(ascending=False)
        st.subheader("Correlation with Fraud")
        st.bar_chart(corr)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 3 ----------------
with tab3:
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Customer Behaviour Clusters")

    if "cluster" in df.columns:
        col = st.columns([1, 2, 1])
        with col[1]:
            fig, ax = plt.subplots(figsize=(5, 3))
            sns.scatterplot(
                x=df["distance_from_home"],
                y=df["distance_from_last_transaction"],
                hue=df["cluster"],
                palette="deep",
                s=30,
                ax=ax
            )
            ax.set_title("Cluster Segmentation")
            st.pyplot(fig)
    else:
        st.warning("Cluster column missing. Please retrain model to generate clusters.")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 4 ----------------
with tab4:
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Model Performance Evaluation")

    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)

            X = df.drop(["fraud"], axis=1)
            y = df["fraud"]

            y_pred = model.predict(X)

            # Metrics (Full dataset)
            acc_full = accuracy_score(y, y_pred)

            roc_auc_full = None
            roc_data = None
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X)[:, 1]
                roc_auc_full = roc_auc_score(y, y_proba)
                fpr, tpr, _ = roc_curve(y, y_proba)
                roc_data = (fpr, tpr)

            m1, m2 = st.columns(2)

            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{acc_full:.4f}</div>
                    <div class="metric-label">Accuracy (Full Dataset)</div>
                </div>
                """, unsafe_allow_html=True)

            with m2:
                if roc_auc_full is not None:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{roc_auc_full:.4f}</div>
                        <div class="metric-label">ROC-AUC (Full Dataset)</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">N/A</div>
                        <div class="metric-label">ROC-AUC (Not Supported)</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            col1, col2 = st.columns(2)

            with col1:
                st.write("Classification Report")
                st.dataframe(pd.DataFrame(classification_report(
                    y, y_pred, output_dict=True
                )).transpose())

            with col2:
                cm = confusion_matrix(y, y_pred)
                fig, ax = plt.subplots(figsize=(5, 3))
                sns.heatmap(cm, annot=True, cmap="Reds", fmt="d", ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

            if roc_data is not None:
                st.markdown("<br>", unsafe_allow_html=True)
                st.subheader("ROC Curve")

                fpr, tpr = roc_data
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.plot(fpr, tpr)
                ax.plot([0, 1], [0, 1], linestyle="--")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve")
                st.pyplot(fig)

        except Exception as e:
            st.error("Model evaluation failed.")
            st.exception(e)
    else:
        st.warning("fraud_model.pkl not found. Please retrain using sidebar.")

    st.markdown('</div>', unsafe_allow_html=True)


# ================= REAL-TIME PREDICTION =================
st.subheader("⚡ Real-Time Fraud Prediction")
st.markdown('<div class="section-box">', unsafe_allow_html=True)

# Dataset stats for input hints (typical ranges)
num_cols = ["distance_from_home", "distance_from_last_transaction", "ratio_to_median_purchase_price"]
stats = {}
for col in num_cols:
    if col in df.columns:
        stats[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }

c1, c2, c3, c4 = st.columns(4)
with c1:
    d_min = stats.get("distance_from_home", {}).get("min", 0)
    d_max = stats.get("distance_from_home", {}).get("max", 1000)
    distance_home = st.number_input(
        "Distance From Home",
        min_value=0.0,
        value=float(stats.get("distance_from_home", {}).get("median", 10)),
        help=f"Typical range: {d_min:.1f} – {d_max:.1f}",
        format="%.2f"
    )
with c2:
    dl_min = stats.get("distance_from_last_transaction", {}).get("min", 0)
    dl_max = stats.get("distance_from_last_transaction", {}).get("max", 200)
    distance_last = st.number_input(
        "Distance From Last Transaction",
        min_value=0.0,
        value=float(stats.get("distance_from_last_transaction", {}).get("median", 1.0)),
        help=f"Typical range: {dl_min:.2f} – {dl_max:.2f}",
        format="%.2f"
    )
with c3:
    r_min = stats.get("ratio_to_median_purchase_price", {}).get("min", 0)
    r_max = stats.get("ratio_to_median_purchase_price", {}).get("max", 20)
    ratio_purchase = st.number_input(
        "Ratio to Median Purchase Price",
        min_value=0.0,
        value=float(stats.get("ratio_to_median_purchase_price", {}).get("median", 1.0)),
        help=f"Typical range: {r_min:.2f} – {r_max:.2f}",
        format="%.2f"
    )
with c4:
    repeat = st.selectbox("Repeat Retailer?", ["No", "Yes"], help="Same merchant as before?")

c5, c6, c7 = st.columns(3)
with c5:
    chip = st.selectbox("Chip Used?", ["No", "Yes"], help="Chip (EMV) used for payment")
with c6:
    pin = st.selectbox("PIN Used?", ["No", "Yes"], help="PIN entered")
with c7:
    online = st.selectbox("Online Order?", ["No", "Yes"], help="Transaction made online")

if st.button("🎯 Predict Fraud Risk"):
    try:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(KMEANS_PATH):
            st.error("Model/KMeans file missing. Please retrain first from sidebar.")
        else:
            model = joblib.load(MODEL_PATH)
            kmeans = joblib.load(KMEANS_PATH)
            kmeans_scaler = joblib.load(KMEANS_SCALER_PATH) if os.path.exists(KMEANS_SCALER_PATH) else None

            input_df = pd.DataFrame([[
                distance_home,
                distance_last,
                ratio_purchase,
                1 if repeat == "Yes" else 0,
                1 if chip == "Yes" else 0,
                1 if pin == "Yes" else 0,
                1 if online == "Yes" else 0
            ]], columns=[
                "distance_from_home",
                "distance_from_last_transaction",
                "ratio_to_median_purchase_price",
                "repeat_retailer",
                "used_chip",
                "used_pin_number",
                "online_order"
            ])

            kmeans_features = [
                "distance_from_home",
                "distance_from_last_transaction",
                "ratio_to_median_purchase_price"
            ]
            kmeans_input = input_df[kmeans_features]
            if kmeans_scaler is not None:
                kmeans_input = kmeans_scaler.transform(kmeans_input)
            input_df["cluster"] = kmeans.predict(kmeans_input)

            pred = model.predict(input_df)[0]
            prob = None
            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(input_df)[0][1])

            # Smoothed probability for display so risk % isn't stuck at 0.1% or 99.99%
            display_prob = smooth_prob_for_display(prob) if prob is not None else None
            risk_str = format_fraud_risk(display_prob)
            band_name, band_color = get_risk_band(display_prob)
            risk_pct = (display_prob if display_prob is not None else 0) * 100

            st.markdown("---")
            st.markdown("### 📊 Result")

            # Risk gauge
            st.markdown(f"""
            <div style="margin-bottom:12px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                    <span style="color:#9CA3AF;">Fraud risk</span>
                    <span style="font-weight:700;color:{band_color};">{risk_str} · {band_name}</span>
                </div>
                <div style="height:12px;background:#1F2937;border-radius:6px;overflow:hidden;">
                    <div style="height:100%;width:{min(100, risk_pct)}%;background:{band_color};border-radius:6px;transition:width 0.3s ease;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if pred == 1:
                st.error(f"🚨 **Flagged as fraud** — Risk: {risk_str} ({band_name})")
            else:
                st.success(f"✔ **Cleared** — Risk: {risk_str} ({band_name})")

    except Exception as e:
        st.error("Prediction Error")
        st.exception(e)

st.markdown('</div>', unsafe_allow_html=True)
