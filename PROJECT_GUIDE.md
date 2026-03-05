# Credit Card Fraud Detection — Project Guide

This document explains **every part** of your project: what each file does, how the data flows, how the model is trained, and how the dashboard works.

---

## Running the dashboard

**Enterprise UI (recommended for demos / MNC delivery):**
```bash
cd "Credit Card Fraud Detection"
pip install -r requirements.txt
streamlit run app.py
```

**Legacy dashboard:** `streamlit run dashboard.py`

If `fraud_dataset_clustered.csv` is missing, upload your CSV (e.g. `Data_11_Credit_Card_Fraud_Detection_Dataset.csv`) in the sidebar and click **Retrain model** to generate it and train the model.

---

## 1. Project overview

**Goal:** Detect whether a credit card transaction is **fraudulent (1)** or **legitimate (0)** using transaction features, and show the result in a web dashboard with analytics and real-time prediction.

**Main pieces:**
- **Data:** CSV with 8 columns (7 features + 1 target `fraud`).
- **Clustering:** KMeans on 3 “behaviour” features to add a `cluster` label (0, 1, or 2).
- **Model:** A classifier (Random Forest, Logistic Regression, or XGBoost) trained on all 8 features (including `cluster`), then **calibrated** so the predicted “fraud probability” is easier to interpret.
- **Dashboard:** Streamlit app that shows the data, lets you retrain, and runs live fraud-risk prediction.

---

## 2. File structure

| File | Purpose |
|------|--------|
| `app.py` | **Enterprise dashboard** — professional UI, full analytics and prediction (recommended). |
| `dashboard.py` | Legacy Streamlit app: same logic, different UI. |
| `Credit_Card_Fraud_Notebook.ipynb` | Jupyter notebook for exploration: EDA, KMeans, and model comparison (SMOTE, etc.). |
| `Data_11_Credit_Card_Fraud_Detection_Dataset.csv` | Original dataset (no `cluster`). |
| `fraud_dataset_clustered.csv` | Same data **with** a `cluster` column; created/updated when you retrain in the dashboard. |
| `fraud_model.pkl` | Trained (and calibrated) classifier saved by the dashboard. |
| `kmeans_model.pkl` | Fitted KMeans model for assigning clusters. |
| `kmeans_scaler.pkl` | StandardScaler used for the 3 features before KMeans (so clustering is not dominated by one feature). |

---

## 3. Dataset and features

The model expects a CSV with these columns:

| Column | Type | Meaning |
|--------|------|--------|
| `distance_from_home` | Float | Distance from cardholder’s home when the transaction happened. |
| `distance_from_last_transaction` | Float | Distance from the location of the previous transaction. |
| `ratio_to_median_purchase_price` | Float | Transaction amount relative to the customer’s typical (median) purchase. |
| `repeat_retailer` | 0/1 | 1 = same merchant as before, 0 = new merchant. |
| `used_chip` | 0/1 | 1 = chip (EMV) used, 0 = e.g. swipe/magstripe. |
| `used_pin_number` | 0/1 | 1 = PIN entered, 0 = no PIN. |
| `online_order` | 0/1 | 1 = online, 0 = in-person. |
| `fraud` | 0/1 | **Target:** 1 = fraud, 0 = legitimate. |

After training, the dashboard also adds and uses a **`cluster`** column (0, 1, or 2) from KMeans; the classifier is trained on all 8 features including `cluster`.

---

## 4. Dashboard layout (high level)

When you run `streamlit run dashboard.py`, the app:

1. **Loads** `fraud_dataset_clustered.csv` (or shows an error if it’s missing).
2. **Shows** a dark-themed header, then:
   - **Dataset overview** (total / fraud / legitimate counts + first 5 rows).
   - **Four tabs:** Fraud distribution, Behaviour analytics, Cluster intelligence, Model performance.
   - **Real-time prediction** form and result at the bottom.
3. **Sidebar:** Upload CSV, choose algorithm, retrain, download model.

So: **one Python file** drives the whole UI and logic.

---

## 5. Styling (CSS in `dashboard.py`)

The block around lines 42–224 is **global CSS** applied to the Streamlit app:

- **Theme:** Dark background (`#0B0F1A`), light text.
- **Header:** Full-width gradient banner with title and subtitle.
- **Section boxes:** Dark panels (e.g. `#0F172A`) with borders for overview and tabs.
- **Metric cards:** Boxes for numbers (e.g. total transactions, accuracy) with green accent.
- **Tabs:** Centered tab list; active tab in blue.
- **Sidebar:** Kept light so the collapse/expand arrow is visible on the dark header.

All of this only affects **how** the app looks, not the data or model logic.

---

## 6. Paths and configuration

```python
BASE_DIR = ...           # Folder containing dashboard.py
DATA_PATH                 # fraud_dataset_clustered.csv
MODEL_PATH                # fraud_model.pkl
KMEANS_PATH               # kmeans_model.pkl
KMEANS_SCALER_PATH        # kmeans_scaler.pkl
```

Everything is under the same folder as `dashboard.py`, so you can move the project and it still finds the CSVs and `.pkl` files.

**`REQUIRED_COLUMNS`** is the list of column names the app expects in any uploaded CSV (including `fraud`). If you upload a file, the app checks that these columns exist before allowing retrain.

---

## 7. Core functions (logic)

### 7.1 Loading and validation

- **`load_data(path)`**  
  Reads a CSV with `pd.read_csv`, cached by Streamlit so the same file isn’t re-read every time the script reruns.

- **`validate_dataset(df)`**  
  Returns the list of missing columns from `REQUIRED_COLUMNS`. Used in the sidebar to allow retrain only when the uploaded CSV has the right structure.

### 7.2 Model creation

- **`get_model(algo_name)`**  
  Returns an **unfitted** sklearn-style classifier:
  - **Random Forest:** 250 trees, `class_weight="balanced"` for imbalanced fraud/not fraud.
  - **Logistic Regression:** 3000 max iterations, `class_weight="balanced"`.
  - **XGBoost:** 400 trees, depth 5, etc., if `xgboost` is installed.

The dashboard then wraps this in **CalibratedClassifierCV** so the predicted probabilities are better behaved (see below).

### 7.3 Display helpers (risk % and bands)

- **`smooth_prob_for_display(prob, temperature=2.5)`**  
  Takes the model’s fraud probability and “smooths” it for display using temperature scaling (logit / temperature). So very extreme values (e.g. 0.001 or 0.999) are shown as less extreme (e.g. ~6% or ~97%), making the gauge and labels easier to read. The **actual decision** (fraud vs not) is still from the raw model.

- **`format_fraud_risk(prob)`**  
  Turns a probability into a string:
  - &lt; 0.001 → `"<0.1%"`
  - &gt; 0.999 → `">99.9%"`
  - Else → e.g. `"12.50%"`.

- **`get_risk_band(prob)`**  
  Returns a label and color:
  - **Low** (&lt; 15%) → green  
  - **Medium** (15–50%) → amber  
  - **High** (≥ 50%) → red  

Used for the risk gauge and the “Cleared” / “Flagged as fraud” message.

### 7.4 Training pipeline: `train_models(df, algo_name, progress_bar)`

This is the heart of “retrain” in the dashboard.

1. **Prepare data**  
   - Convert all `REQUIRED_COLUMNS` to numeric; drop rows with NaN.  
   - `fraud` is forced to 0/1 integer.

2. **KMeans clustering**  
   - **Features used:** `distance_from_home`, `distance_from_last_transaction`, `ratio_to_median_purchase_price`.  
   - **Scaling:** `StandardScaler` is fit on these 3 columns and the scaled values are used for KMeans (so no single feature dominates).  
   - **Model:** KMeans with 3 clusters, random_state=42.  
   - **Output:** New column `cluster` (0, 1, or 2) added to `df`.  
   - The **scaler** is kept and later saved to `kmeans_scaler.pkl` so that at prediction time the same scaling is applied before calling `kmeans.predict(...)`.

3. **Train classifier**  
   - **X** = all columns except `fraud` (so: the 7 original features + `cluster`).  
   - **y** = `fraud`.  
   - Split 80% train / 20% test, stratified by `y`.  
   - **Base model** = `get_model(algo_name)`.  
   - **Calibration:** `CalibratedClassifierCV(base_model, cv=5, method="sigmoid")` is fit on the training set. This (Platt/sigmoid) calibration makes the predicted probabilities less extreme and more interpretable as “fraud risk %”.

4. **Evaluate**  
   - Predictions and (where available) probabilities on the test set.  
   - Accuracy, ROC-AUC, classification report, confusion matrix, ROC curve data.

5. **Return**  
   - Updated dataframe (with `cluster`), calibrated model, KMeans, **scaler**, report, confusion matrix, metrics dict, and ROC curve data.

So: **cluster** is added using **scaled** behavioural features; the **classifier** is trained on **original features + cluster** and then **calibrated** for better probability estimates.

---

## 8. Sidebar (admin panel)

- **Algorithm:** Dropdown to choose Random Forest, Logistic Regression, or XGBoost (or “install required” if XGBoost isn’t installed).
- **File upload:** CSV uploader. The app checks that the file has `REQUIRED_COLUMNS` and shows row count when valid.
- **Retrain button:**  
  - Calls `train_models(uploaded_df, algo_selected, progress_bar)`.  
  - Saves:  
    - `fraud_dataset_clustered.csv` (data + `cluster`),  
    - `fraud_model.pkl`,  
    - `kmeans_model.pkl`,  
    - `kmeans_scaler.pkl`.  
  - Updates session state for the download button and triggers a rerun so the main view uses the new data and model.
- **Download model:** Lets you download the current `fraud_model.pkl` (from last retrain or from disk).

So the sidebar is where **data and models are updated**; the main area is for **viewing and predicting**.

---

## 9. Main area: dataset overview

- **Three metric cards:** Total transactions, Fraudulent count, Legitimate count (from the loaded CSV).
- **Table:** First 5 rows of the dataframe (so you can quickly see the columns and sample values).

This is all based on `fraud_dataset_clustered.csv` that was loaded at startup (or after a retrain and rerun).

---

## 10. Tabs

### Tab 1: Fraud distribution

- **Count plot:** Bar chart of fraud vs non-fraud (0 vs 1) with green/red.  
- Just a visual summary of the class balance in the current dataset.

### Tab 2: Behaviour analytics

- **Box plots:** Each of the 3 behavioural features (`distance_from_home`, `distance_from_last_transaction`, `ratio_to_median_purchase_price`) vs `fraud` (0/1).  
- **Bar chart:** Correlation of each numeric column with `fraud`.  
- Helps you see which behaviours are associated with fraud in the data.

### Tab 3: Cluster intelligence

- **Scatter plot:** `distance_from_home` (x) vs `distance_from_last_transaction` (y), points coloured by `cluster` (0, 1, 2).  
- Only shown if the loaded dataframe has a `cluster` column (i.e. it was produced by the dashboard’s training step or a compatible pipeline).

### Tab 4: Model performance

- **Requires:** `fraud_model.pkl` to exist (from at least one retrain).  
- Loads the saved model and runs it on the **full** loaded dataset (all rows).  
- **Metrics:** Accuracy and ROC-AUC on that full set.  
- **Classification report:** Precision, recall, F1 per class.  
- **Confusion matrix:** Heatmap of actual vs predicted.  
- **ROC curve:** FPR vs TPR.  
- So this tab answers: “If I apply the current model to the current dataset, how does it perform?”

---

## 11. Real-time fraud prediction

This is the form at the bottom where you enter one transaction and get a fraud risk.

**Inputs (same 7 features as in the data):**

- **Distance From Home** (number)  
- **Distance From Last Transaction** (number)  
- **Ratio to Median Purchase Price** (number)  
- **Repeat Retailer?** (Yes/No → 1/0)  
- **Chip Used?** (Yes/No → 1/0)  
- **PIN Used?** (Yes/No → 1/0)  
- **Online Order?** (Yes/No → 1/0)  

Default numeric values are the **medians** from the loaded dataset; help text shows min–max ranges from the data.

**When you click “Predict Fraud Risk”:**

1. **Load** `fraud_model.pkl`, `kmeans_model.pkl`, and (if present) `kmeans_scaler.pkl`.
2. **Build** a one-row dataframe with the 7 features (same names as in the CSV).
3. **Assign cluster:**  
   - Take the 3 behavioural columns.  
   - If `kmeans_scaler.pkl` exists: transform them with the scaler, then call `kmeans.predict(scaled_values)`.  
   - If not (old run): call `kmeans.predict(raw_values)`.  
   - Add the resulting cluster (0, 1, or 2) as the 8th column.
4. **Predict:**  
   - `model.predict(input_df)` → 0 or 1 (not fraud / fraud).  
   - `model.predict_proba(input_df)[:, 1]` → raw fraud probability.
5. **Display:**  
   - `display_prob = smooth_prob_for_display(prob)` so the shown % isn’t stuck at 0.1% or 99.99%.  
   - Risk band and colour from `get_risk_band(display_prob)`.  
   - **Risk gauge:** Horizontal bar with length = display risk % and colour = band.  
   - Text: “Cleared” (green) or “Flagged as fraud” (red) plus the displayed risk % and band.

So: **same features and same pipeline as training** (including scaled KMeans + cluster), with a **smoothed** risk % for better UX.

---

## 12. Notebook (`Credit_Card_Fraud_Notebook.ipynb`)

The notebook is for **offline exploration** and learning, not for running the live dashboard:

- **Load data** (e.g. `fraud_dataset.csv` — the original CSV without `cluster`).
- **Descriptive analytics:** Distributions, correlation heatmap.
- **KMeans:** StandardScaler + elbow method, then 3 clusters on the 3 behavioural features (same idea as the dashboard).
- **Feature importance:** Logistic regression coefficients.
- **Models:** Train/test split, SMOTE on the training set, then Logistic Regression, Decision Tree, Random Forest, Gradient Boosting; classification report and AUC.

The **dashboard** re-implements the same ideas (scaled KMeans, then a single chosen classifier with calibration) and adds the UI, saving/loading of models and scaler, and real-time prediction. So the notebook and dashboard are **aligned in methodology** but the dashboard is the “production” app.

---

## 13. End-to-end flow summary

1. You run the app; it loads `fraud_dataset_clustered.csv` and (if present) `fraud_model.pkl`, `kmeans_model.pkl`, `kmeans_scaler.pkl`.
2. You see overview, tabs (distribution, behaviour, clusters, performance), and the prediction form.
3. To **retrain:** Upload a CSV with `REQUIRED_COLUMNS` → choose algorithm → Retrain. The app runs `train_models`, adds `cluster` with scaled KMeans, trains and calibrates the classifier, then saves the dataset and all three `.pkl` files.
4. To **predict:** Fill the form → Predict. The app builds one row (7 features), assigns cluster using the saved KMeans + scaler, runs the saved model, then shows decision and a smoothed risk % with gauge and band.

That’s how every part of the project fits together.
