# Streamlit Cloud Deployment Guide

Deploy the Return-Risk Scorer dashboard to Streamlit Cloud in < 5 minutes.

## Prerequisites

- GitHub account
- Streamlit Cloud account (free at https://streamlit.io/cloud)
- This repo pushed to GitHub

## Step 1: Ensure model.pkl is committed

The model file is NOT in `.gitignore`, so it will automatically be committed. Verify:

```bash
git status | grep model.pkl
# Should show: modified: src/model.pkl (or nothing if already committed)

git add -A
git commit -m "Add trained model and dashboard"
git push origin main
```

## Step 2: Create Streamlit Cloud App

1. Go to https://share.streamlit.io
2. Click "New app"
3. Select your GitHub repository
4. Branch: `main` (or your branch)
5. Main file path: `app.py`
6. Click "Deploy"

Streamlit will automatically:
- Install dependencies from `requirements.txt`
- Download `src/model.pkl` from your repo
- Load all CSV data files
- Boot the dashboard

## Step 3: Configure Streamlit Cloud Secrets (optional)

If you want to add tracking, alerts, or logging, create `.streamlit/secrets.toml`:

```toml
# .streamlit/secrets.toml (git-ignored, only on Streamlit Cloud)
[logging]
email = "alerts@example.com"
```

Add to `.gitignore` so it doesn't get committed:

```bash
echo ".streamlit/secrets.toml" >> .gitignore
```

## Troubleshooting

### "ModuleNotFoundError: No module named 'xgboost'"

- Streamlit automatically installs from `requirements.txt`
- If still failing, restart the app (click the refresh icon in the top-right corner)

### "FileNotFoundError: src/model.pkl"

- Ensure `src/model.pkl` is committed to GitHub:
  ```bash
  git add src/model.pkl
  git commit -m "Add model.pkl"
  git push
  ```
- Restart the Streamlit app

### "Audit log is empty"

- This is normal for a fresh deployment. The first batch you score (or the
  `python src/score.py` demo) will generate entries.

### App loads slowly on first visit

- Streamlit Cloud's free tier has slower startup on first access after ~30min idle
- Subsequent loads are fast
- For production, consider Streamlit Cloud's paid tiers

## Local Development

To test locally before deploying:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then visit `http://localhost:8501`.

## Data Files in Streamlit Cloud

All these are loaded from the repo on startup:

```
data/orders.csv           (real UCI Online Retail orders, ~21.9k, cleaned)
data/test_scored.csv      (held-out test set with predictions)
data/calib_scored.csv     (calibration set with predictions)
src/model.pkl             (trained XGBoost + calibrator)
outputs/metrics.json      (performance metrics)
outputs/*.png             (curves and charts)
audit_log/decisions.jsonl (audit trail, append-only)
```

No database or external API needed — everything is self-contained.

## Production Considerations

For a real deployment beyond the free tier:

1. **Secrets Management** — Use `.streamlit/secrets.toml` for API keys, DB credentials
2. **Caching** — The app already caches metrics/output loading with `@st.cache_data`
3. **Audit Log** — Currently appended to a `.jsonl` file. For multi-instance deployments, use a database.
4. **Model Versioning** — Update `model_version` in `score.py` when retraining
5. **Feature Versions** — Bump `FEATURE_VERSION` in `score.py` when feature engineering changes
6. **Threshold Versions** — Bump `THRESHOLD_VERSION` in `score.py` when the threshold is recalibrated

## Manual Retraining & Redeploy

If you retrain the model (e.g. with fresh order data):

```bash
python src/train.py
python src/evaluate.py
python src/explain.py
python src/compare_baselines.py
python src/cost_sensitivity_sweep.py

# Commit new model and outputs
git add src/model.pkl outputs/ audit_log/
git commit -m "Retrain model with new data"
git push
```

Streamlit Cloud will automatically redeploy within seconds.

## Scaling Beyond Streamlit Cloud

For production with many concurrent users:

1. **Backend API** — Deploy the `score_orders()` logic in `src/score.py` as a FastAPI/Flask microservice
2. **Model Serving** — Use BentoML or a dedicated model server for inference
3. **Database** — Move the audit log to PostgreSQL or DynamoDB
4. **Frontend** — Streamlit for internal dashboards, a separate app for any customer-facing scoring UI

The current code is modular enough that `score_orders()` in `src/score.py` can be
extracted into a REST API with only light glue code — the dashboard, batch scorer,
and CLI already all call the same function.

## Support

- **Streamlit Docs** — https://docs.streamlit.io
- **This Project** — See README.md for architecture details

---

**TL;DR:**
```bash
git push to GitHub
-> Go to https://share.streamlit.io
-> Connect repo + select app.py
-> Done
```
