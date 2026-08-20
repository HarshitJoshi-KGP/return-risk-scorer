# Implementation Checklist

## Core ML Pipeline

- [x] **Data** — Real UCI Online Retail transactions (Dec 2010-Dec 2011), invoice-level
      aggregation to ~21.9k orders; `is_returned` = 1 for cancellation invoices (`C`-prefixed)
- [x] **Feature Engineering** — One-hot categorical + numeric features, explicit handling
      of undefined features (e.g. `prior_return_rate` for brand-new customers)
- [x] **Model Training** — XGBoost (200 trees, depth 4) on train slice (n=14,914)
- [x] **Calibration** — Isotonic regression on a separate calibration slice (n=2,633) so
      probabilities are trustworthy for cost-based thresholding
- [x] **Temporal Split** — Train/calib/test split by `order_date` (not random), most
      recent orders held out, to simulate real deployment
- [x] **Held-out Evaluation** — ROC-AUC 0.9426, PR-AUC 0.7642 on test set (n=4,387)

## Evaluation & Analysis

- [x] **PR Curve** — Precision vs. Recall across thresholds
- [x] **Calibration Curve** — Predicted vs. observed return rate by score bin
- [x] **Confusion Matrix** — TN=3554, FP=220, FN=113, TP=500 @ chosen threshold (0.27)
- [x] **ROC-AUC** — 0.9426
- [x] **Brier Score** — 0.0527 (added to `outputs/metrics.json` via `evaluate.py`)
- [x] **F1 Score** — 0.7502 at the project's actual selected threshold (0.27), not a
      separately-tuned F1-optimal threshold
- [x] **Baseline Model Comparison** (`src/compare_baselines.py`) — trained on the
      identical real-data temporal split:
      Logistic Regression (ROC-AUC 0.9256), Random Forest (ROC-AUC 0.9417),
      XGBoost (ROC-AUC 0.9466). XGBoost genuinely wins on this real data — the
      production choice is not merely asserted.
- [x] **Cost Sensitivity Sweep** (`src/cost_sensitivity_sweep.py`) — optimal threshold
      ranges from 0.08 (favor recall) to 0.32 (favor precision) across
      conservative/balanced/aggressive cost scenarios; confirms the ~16% savings figure
      is conditional on the stated FP/FN cost assumptions, not a fixed property of the model

## Explainability

- [x] **Global Feature Importance** — SHAP summary plot; `prior_return_rate` dominates
- [x] **Per-Order Explanations** — SHAP values for top contributing factors (5 flagged orders)
- [x] **Plain-Language Reasoning** — every decision logged with a readable explanation
      (e.g. "model score 0.182 vs threshold 0.270")

## Business Logic

- [x] **Cost-Based Threshold** — threshold (0.27) chosen by minimizing
      ₹(FP_cost + FN_cost) on the calibration set, never the test set
  - FP cost = 15% of order amount (review friction, lost sale)
  - FN cost = 35% of order amount (return shipping, restocking, processing)
  - Saves ~₹2,251 (~16.1%) on the test set vs. flagging nothing
- [x] **Documented Failure Mode** — cold-start customers (0 prior orders, tenure ≤3d)
      behave differently from the model's calibrated population (measured on the
      held-out test set; small sample, directional)
- [x] **Fallback Logic** — cold-start routing with a low-value exception
      (< ₹500 auto-approved, to avoid a review-queue bottleneck out of proportion to the risk)
- [x] **Decision Routes** — 3 routing paths: `model`, `fallback_cold_start`, `fallback_low_value`

## Audit & Explainability

- [x] **Audit Log Schema** — every decision logged with:
  - `timestamp` — ISO 8601 timestamp
  - `order_id` — order identifier
  - `features_used` — the feature values that produced the score
  - `raw_score` — pre-calibration model output
  - `calibrated_risk_score` — post-calibration probability
  - `threshold_applied` — decision threshold (0.27)
  - `route` — which decision path (`model` / `fallback_cold_start` / `fallback_low_value`)
  - `decision` — final outcome (`auto_approve` / `flag_for_review` / `manual_review`)
  - `reason` — human-readable explanation
  - `cold_start` — explicit boolean for cold-start detection
  - `model_version` — model version string
  - `feature_version` — separate feature-engineering version
  - `threshold_version` — separate threshold-calibration version
- [x] **Append-Only Log** — JSONL format, no extra tooling needed for auditor review
- [x] **Versioning** — separate version fields allow independent tracking of
      model / feature / threshold changes over time

## Dashboard & Deployment

- [x] **Streamlit App (`app.py`)** — 4-tab interactive dashboard
  - **Model Report** — metrics, curves, SHAP, baseline comparison, cost sensitivity —
    all read from this project's own `outputs/` files
  - **Score Order** — single-order scoring form, calling the existing `score_orders()`
  - **Batch Scorer** — CSV upload → score → download, with audit-log append
  - **Audit Log** — browse decisions, filter by decision / route / cold-start
- [x] **Relative Paths** — all file I/O in `src/` and `app.py` resolves from
      `Path(__file__)`, no hardcoded machine paths, works unchanged on Streamlit Cloud
- [x] **Data Caching** — `@st.cache_data` caches metrics/output loading in the dashboard
- [x] **Streamlit Config** — `.streamlit/config.toml` for theme/server config
- [x] **Headless Ready** — app boots and serves without a browser (verified with
      `streamlit run app.py --server.headless true`)

## Scripts & Modules

- [x] **train.py** — model training with temporal split and calibration (portable paths)
- [x] **evaluate.py** — evaluation metrics, curves, cost analysis, Brier + F1 (portable paths)
- [x] **explain.py** — SHAP explanations, global + per-order (portable paths)
- [x] **score.py** — scoring pipeline used by the app, batch processing, and CLI
  - portable paths throughout
  - detects cold-start via `fallback.py`
  - writes the enriched audit log schema (cold_start + version fields)
- [x] **compare_baselines.py** *(new)* — trains LR, RF, XGBoost on the identical real-data
      temporal split, using `features.py`'s `build_features()`/`temporal_split()` for consistency
- [x] **cost_sensitivity_sweep.py** *(new)* — sweeps thresholds across 3 cost scenarios on
      the project's real scored data (`calib_scored.csv` / `test_scored.csv`)
- [x] **fallback.py** — cold-start detection and decision routing (unchanged; already
      identical between the two source projects)
- [x] **features.py** — feature engineering with consistent categorical encoding
      (unchanged; already identical between the two source projects)

## Documentation

- [x] **README.md** — architecture, real-data description, model justification, results
      (updated with Brier/F1, baseline comparison, and cost-sensitivity findings)
- [x] **QUICKSTART.md** *(new)* — fast onboarding guide with a tour of the dashboard
- [x] **STREAMLIT_DEPLOYMENT.md** *(new)* — step-by-step Streamlit Cloud deployment guide
- [x] **IMPLEMENTATION_CHECKLIST.md** *(new, this file)*
- [x] **DELIVERABLES.md** *(new)* — summary of what changed and why

## Configuration Files

- [x] **requirements.txt** — added `streamlit>=1.32` and `pillow>=9.0`
- [x] **.streamlit/config.toml** *(new)* — theme, logging, server config for cloud

## Outputs Generated

- [x] **metrics.json** — ROC-AUC, PR-AUC, Brier, F1, precision, recall, confusion matrix,
      calibration bins, cost analysis
- [x] **pr_curve.png / calibration_curve.png / confusion_matrix.png / cost_curve.png**
- [x] **shap_summary.png / flagged_examples.json**
- [x] **baseline_comparison.json / .png** *(new)*
- [x] **cost_sensitivity_sweep.json / .png** *(new)*

## Data Files (unchanged from the base project)

- [x] **data/orders.csv** — real UCI-derived orders, ~21.9k rows, 16 columns
- [x] **data/test_scored.csv / calib_scored.csv** — scored splits used by evaluation,
      baseline comparison, and the cost sensitivity sweep
- [x] **audit_log/decisions.jsonl** — audit trail, now with the richer schema

## Testing Performed for This Merge

- [x] Python syntax/import check on every modified/new file
- [x] `metrics.json` verified to contain `brier_score` and `f1_at_threshold`, with
      `roc_auc` and `chosen_threshold` unchanged from the base project
- [x] `baseline_comparison.json` / `.png` generated from the real data and inspected
- [x] `cost_sensitivity_sweep.json` / `.png` generated; "Current (balanced)" scenario's
      optimal threshold (0.270) cross-checked against `evaluate.py`'s `chosen_threshold`
- [x] Audit log entries inspected for the new `cold_start` / `feature_version` /
      `threshold_version` fields
- [x] `streamlit run app.py --server.headless true` started cleanly (no traceback in logs)
- [x] `score.py`'s built-in demo (`python src/score.py`) scores a sample batch end-to-end
- [x] `score_orders()` exercised directly for a single-row DataFrame (single-order path)

## Honest Limitations (unchanged from the base project, restated here)

- [x] UCI Online Retail has no native `payment_method` / `discount_pct` /
      `device_ip_reuse` / `address_mismatch`; these are neutral defaults
- [x] Category labels are keyword approximations from product descriptions
- [x] Cold-start is measured on a small held-out slice — directional, not proof
- [x] Cost assumptions are illustrative and stated explicitly, not sourced from finance
- [x] This scores return/cancellation risk at order time only

---

## Summary

The project remains the real-UCI-data pipeline from the base project, with the
engineering/product layer (portable paths, Brier/F1, baseline comparison, cost
sensitivity sweep, richer audit metadata, Streamlit dashboard, deployment support,
docs) ported on top. No model was retrained with different logic, no threshold was
changed, and no metric was fabricated or copied from the synthetic-data reference project.
