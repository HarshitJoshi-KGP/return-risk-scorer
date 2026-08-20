# Quick Start Guide

## What is this?

A return-risk detection system trained on **real UCI Online Retail transactions**, with:
- XGBoost model + isotonic calibration
- Cost-based threshold selection (~16% savings vs. flagging nothing)
- Baseline comparison (Logistic Regression, Random Forest, XGBoost)
- Cost sensitivity sweep across FP/FN cost assumptions
- Per-order SHAP explanations
- Documented failure mode (cold-start fallback)
- Interactive Streamlit dashboard

## Install & Run (5 min)

### Option 1: Local Development

```bash
git clone <repo-url>
cd return-risk-scorer
pip install -r requirements.txt

streamlit run app.py
```

Open http://localhost:8501 in your browser.

### Option 2: Streamlit Cloud

1. Push this repo to GitHub
2. Go to https://share.streamlit.io
3. Click "New app" → select this repo → set `app.py` as the main file
4. Deploy

See `STREAMLIT_DEPLOYMENT.md` for the full walkthrough.

## Dashboard Tour

### Model Report Tab
- Performance metrics: ROC-AUC 0.9426, PR-AUC 0.7642, Brier 0.0527, F1 @ threshold 0.7502
- Calibration validation (predicted score tracks observed return rate closely)
- Cost analysis: ~₹11,769 at threshold 0.27 vs ~₹14,021 for "flag nothing" (~16% savings)
- SHAP feature importance (`prior_return_rate` dominates)
- Baseline comparison: XGBoost (0.9466 ROC-AUC) edges out Random Forest (0.9417) and
  Logistic Regression (0.9256) on the real held-out test set
- Cost sensitivity sweep: optimal threshold ranges from 0.08 (favor recall) to 0.32
  (favor precision) depending on cost assumptions

### Score Order Tab
Enter a single order's details → get an instant risk score + decision, using the
project's actual scoring function (`src/score.py`) — not a separate reimplementation.

### Batch Scorer Tab
Upload a CSV of orders → scores all of them, appends to the audit log, and returns a
downloadable CSV with decisions and a breakdown by decision type.

### Audit Log Tab
Browse historical decisions — filter by decision, route (model vs. fallback), and
cold-start status; inspect the full versioned entry for any order.

## Key Files

```
app.py                          <- Streamlit dashboard (run this)
src/
  |- score.py                  <- Scoring pipeline (used by app.py, batch, and CLI)
  |- train.py                  <- Model training on real UCI data
  |- evaluate.py                <- Evaluation metrics (incl. Brier, F1)
  |- explain.py                 <- SHAP explanations
  |- compare_baselines.py       <- LR / RF / XGBoost comparison on real data
  |- cost_sensitivity_sweep.py  <- Cost sensitivity analysis on real data
  |- fallback.py                <- Cold-start fallback logic
  |- features.py                <- Feature engineering + temporal split
  |- model.pkl                  <- Trained model (committed to repo)
data/
  |- orders.csv                 <- Real UCI Online Retail orders (~21.9k, cleaned)
  |- uci_orders_raw.csv         <- Raw UCI extract before feature derivation
  |- test_scored.csv            <- Held-out test set with predictions
  |- calib_scored.csv           <- Calibration slice with predictions
  |- generate_synthetic.py      <- Original synthetic generator (kept for ablation only)
outputs/
  |- metrics.json                <- All performance metrics
  |- pr_curve.png / calibration_curve.png / cost_curve.png / confusion_matrix.png
  |- shap_summary.png / flagged_examples.json
  |- baseline_comparison.json / .png
  |- cost_sensitivity_sweep.json / .png
audit_log/
  |- decisions.jsonl             <- Audit trail (append-only, human-readable)
```

## Full Pipeline

To retrain from scratch:

```bash
python src/train.py                       # Train XGBoost + calibrate on real UCI data
python src/evaluate.py                     # Metrics + curves (incl. Brier, F1)
python src/explain.py                      # SHAP explanations
python src/compare_baselines.py            # Baseline comparison
python src/cost_sensitivity_sweep.py       # Cost sensitivity sweep
```

Each step reads from `data/orders.csv` / the scored CSVs it produces and is independent
and idempotent. (`data/generate_synthetic.py` remains available separately for anyone
who wants to regenerate the original synthetic dataset for comparison — the production
pipeline above does not use it.)

## Audit Log Fields

Every scored order writes one JSONL line:

```json
{
  "timestamp": "2026-08-20T22:02:17.312302+00:00",
  "order_id": "C553032",
  "features_used": {
    "amount": 42.0,
    "category": "home_goods",
    "payment_method": "card",
    "customer_tenure_days": 2,
    "prior_return_rate": 0.0,
    "device_ip_reuse": 0,
    "address_mismatch": 0
  },
  "raw_score": 0.8715,
  "calibrated_risk_score": 0.8305,
  "threshold_applied": 0.27,
  "route": "model",
  "decision": "flag_for_review",
  "reason": "model score 0.831 vs threshold 0.270",
  "cold_start": false,
  "model_version": "return-risk-scorer-v1",
  "feature_version": "1.0",
  "threshold_version": "1.0"
}
```

## Documented Failure Mode

The model cannot be trusted on **cold-start customers** (0 prior orders, tenure ≤3 days).

Why? The strongest feature is `prior_return_rate`, which is undefined for new customers
and defaults to 0 (misleadingly "safe").

Solution: `fallback.py` detects this slice and:
- Routes to **manual review** for orders ≥ ₹500
- **Auto-approves** low-value orders < ₹500 (cost of review exceeds risk)

This routing is visible in the audit log (`route: fallback_cold_start`) and the
explicit `cold_start: true/false` field.

## Honest Limitations

1. UCI Online Retail has no native `payment_method`, `discount_pct`, `device_ip_reuse`,
   or `address_mismatch` fields — these are set to neutral defaults.
2. Category labels are keyword approximations from product descriptions, not an
   official taxonomy.
3. Cold-start fallback is measured on a small held-out slice — directionally right,
   not a large-sample proof.
4. Cost assumptions are illustrative and stated explicitly; see the cost sensitivity
   sweep for how the optimal threshold moves under different assumptions.
5. This scores return/cancellation risk at order time; it doesn't predict time-to-return
   or repeat-returner behavior.

## Configuration

Edit `src/fallback.py` to adjust:
```python
COLD_START_TENURE_DAYS = 3    # customer tenure threshold
```
(the low-value auto-approve cutoff of ₹500 is set inline in `fallback_decision`)

Edit `src/evaluate.py` to adjust:
```python
FP_COST_RATE = 0.15    # cost of wrongly flagging a good order, as a fraction of order amount
FN_COST_RATE = 0.35    # cost of missing a return, as a fraction of order amount
```

Edit `.streamlit/config.toml` to adjust dashboard appearance.

## Testing

```bash
# Quick smoke test of the scoring function
python -c "
import sys; sys.path.insert(0, 'src')
from score import score_orders
import pandas as pd

df = pd.read_csv('data/orders.csv').sample(5)
scored = score_orders(df, write_audit_log=False)
print(scored[['order_id', 'risk_score', 'decision']])
"

# Check audit log
tail -5 audit_log/decisions.jsonl

# Validate JSON
python -m json.tool outputs/metrics.json
```

## Next Steps

- **Deploy to Streamlit Cloud** — see `STREAMLIT_DEPLOYMENT.md`
- **Adjust thresholds** — rerun `src/cost_sensitivity_sweep.py` with real finance-sourced costs
- **Integrate scoring** — extract `score_orders()` from `src/score.py` into a REST API
- **Monitor drift** — track calibration over time using the audit log

## Support

- See `README.md` for the full architecture and results write-up
- See `STREAMLIT_DEPLOYMENT.md` for cloud deployment
- Model selection rationale in `README.md` Section 4
- Failure mode analysis in `README.md` Section 7

---

Run `streamlit run app.py` and start exploring.
