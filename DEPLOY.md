# Deploy Credit Card Fraud Detection Dashboard

## 1. Push your project to GitHub

### First time (create repo on GitHub, then push)

1. **Create a new repository on GitHub**
   - Go to [github.com](https://github.com) → **New repository**
   - Name it e.g. `credit-card-fraud-detection`
   - Do **not** add a README, .gitignore, or license (we have our own)
   - Click **Create repository**

2. **Open terminal in your project folder** and run:

```bash
cd "C:\Users\ADITYA\Desktop\My_Project\Credit Card Fraud Detection"

git init
git add app.py dashboard.py requirements.txt PROJECT_GUIDE.md DEPLOY.md .gitignore
git add "Credit Card Fraud Detection using ML.ipynb" "Credit_Card_Fraud_Notebook.ipynb"
git add "Data_11_Credit_Card_Fraud_Detection_Dataset.csv"
git status
git commit -m "Initial commit: Credit Card Fraud Detection dashboard"
git branch -M main
git remote add origin https://github.com/adicseng/Credit-Card-Fraud-Dashboard.git
git push -u origin main
```

For this project the repo is: `https://github.com/adicseng/Credit-Card-Fraud-Dashboard`

**Optional:** To include the trained model and clustered data so the app works without upload:

```bash
git add fraud_dataset_clustered.csv fraud_model.pkl kmeans_model.pkl kmeans_scaler.pkl pca_model.pkl
git commit -m "Add sample data and trained model"
git push
```

---

## 2. Deploy on Streamlit Community Cloud (free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with **GitHub**.
2. Click **New app**.
3. Choose:
   - **Repository:** `YOUR_USERNAME/credit-card-fraud-detection`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**. Streamlit will install from `requirements.txt` and run `streamlit run app.py`.

Your app will get a URL like: `https://your-app-name.streamlit.app`

**Note:** If you did not push `fraud_dataset_clustered.csv` or the `.pkl` files, the app will show “No dataset loaded” until someone uploads a CSV and clicks **Retrain model** in the sidebar.

---

## 3. Optional: Add a README for the repo

Create `README.md` in the same folder with a short description and link to the live app, then:

```bash
git add README.md
git commit -m "Add README"
git push
```
