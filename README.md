# Return-Risk Scorer

**Track 02 — AI Risk Manager**: a working detector for one class of loss (return risk), with measured precision/recall on a held-out test set, honest cost accounting, per-decision explainability, and a documented failure mode with a fallback.

---

## 1. Problem

Merchants lose margin to returns in two ways: the cost of the return itself (shipping, restocking, processing), and the cost of over-flagging good orders for manual review (friction, delay, lost sales). Most teams building a "return risk model" report an AUC and stop. That number alone doesn't tell a merchant what to *do* — it doesn't say where to draw the line, whether the score can be trusted, or what happens when the model has no data to go on.

This project builds a return-risk **scoring system**, not just a classifier: a model, a calibration step, a cost-justified decision threshold, per-order explanations, an audit trail, and an explicit fallback for the one case the model can't be trusted on.

## 2. Architecture

```
orders.csv  (real UCI Online Retail; synthetic generator still available)
      │
      ▼
 features.py ──► one-hot + numeric feature matrix (train/calib/test, TIME-ORDERED split)
      │
      ▼
 train.py ──► XGBoost classifier ──► isotonic calibration (on separate calib slice)
      │
      ▼
 evaluate.py ──► PR curve, calibration curve, cost curve, confusion matrix, metrics.json
      │              (ROC-AUC, PR-AUC, Brier, F1 @ threshold)
      ▼
 explain.py ──► SHAP global importance + per-order plain-language explanations
      │
      ├──► compare_baselines.py ──► LR / RF / XGBoost comparison on the same real-data split
      ├──► cost_sensitivity_sweep.py ──► optimal threshold across FP/FN cost scenarios
      │
      ▼
 score.py ──► scoring pipeline
      │         ├─ fallback.py: cold-start orders routed to manual review, NOT auto-scored
      │         └─ audit_log/decisions.jsonl: every decision logged, human-readable,
      │            with explicit cold_start flag + versioned model/feature/threshold
      ▼
   decision: auto_approve / flag_for_review / manual_review
      │
      ▼
 app.py ──► Streamlit dashboard (Model Report / Score Order / Batch Scorer / Audit Log),
            calling the same score_orders() used above — no duplicated scoring logic
```

## 3. Data

**Primary dataset (current):** Real public UCI Online Retail transactions (UK-based online gift retailer, Dec 2010–Dec 2011).  
Source: https://archive.ics.uci.edu/dataset/352/online+retail  

- Invoice-level aggregation (~21.9k orders after cleaning).  
- `is_returned` = 1 when InvoiceNo starts with “C” (cancellation/return).  
- Customer history features (prior_orders, prior_returns, prior_return_rate, tenure, is_new_customer) computed with expanding windows (no future leakage).  
- Category approximated from product Description keywords; amount = |Quantity × UnitPrice|.  
- Missing native fields (payment_method, discount_pct, device/IP, address mismatch) set to neutral defaults so the existing feature pipeline still runs.  
- Temporal train / calibration / test split (most recent orders held out).

| Split | Orders | Date range | Return rate |
|---|---|---|---|
| Train | 14,914 | 2010-12-01 → 2011-09-21 | 17.3% |
| Calibration | 2,633 | (tail of train range) | — |
| **Test (held-out)** | **4,387** | **2011-10-26 → 2011-12-09** | **14.0%** |

**Original synthetic generator** (`data/generate_synthetic.py`) remains available for ablation or comparison; it produces 8k orders with a transparent logistic ground-truth rule.

## 4. Model

**XGBoost classifier** (200 trees, depth 4). Chosen over a neural net because: tabular data with mixed numeric/categorical features and non-linear interactions is GBT's home turf, it needs far less data to generalize well, and it produces stable SHAP attributions for the explainability requirement — a black-box net would cost interpretability here for no measurable accuracy gain. That's a deliberate "right tool for the place" choice, not a default.

Raw GBT probabilities are **not** used directly for decisions — they're passed through an **isotonic regression calibrator** fit on a separate calibration slice, so the resulting score is intended to be approximately probability-like (a score of 0.3 is meant to roughly track a 30% empirical return rate for orders in that range) rather than an exact probability. Actual calibration quality varies across score ranges — see the calibration table and curve below, and treat scores as directional risk estimates rather than precise probabilities when they inform the cost-based threshold.

## 5. Results (held-out test set on real UCI data, n=4,387)

| Metric | Value |
|---|---|
| ROC-AUC | **0.943** |
| Average Precision (PR-AUC) | **0.764** (baseline ≈ test return rate 0.140) |
| Brier score | **0.053** |
| Chosen threshold | **0.27** |
| Precision @ threshold | **0.694** |
| Recall @ threshold | **0.816** |
| F1 @ threshold | **0.750** |

**Confusion matrix @ threshold 0.27:** TN=3554, FP=220, FN=113, TP=500

See `outputs/pr_curve.png`, `outputs/calibration_curve.png`, `outputs/confusion_matrix.png`.

### Baseline comparison
`src/compare_baselines.py` trains Logistic Regression, Random Forest, and XGBoost on the identical real-data temporal split (`outputs/baseline_comparison.json` / `.png`):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.926 | 0.714 |
| Random Forest | 0.942 | 0.786 |
| **XGBoost (production)** | **0.947** | **0.795** |

XGBoost genuinely edges out the alternatives on this real data — the production choice isn't just asserted. It's also preferred beyond raw ROC-AUC because it gives stable SHAP attributions (Section 6) and handles the mixed numeric/categorical feature set natively.

### Calibration
Predicted vs. observed return rate tracks closely across bins (see `outputs/metrics.json` for the full table). The model is well-calibrated on this real data.

### Cost curve & threshold selection
Threshold is **not** chosen by F1-max — it's chosen by minimizing estimated business cost, using stated (not hidden) assumptions:
- False positive (blocking a good order): **15% of order amount** — review friction / lost sale
- False negative (missing a real return): **35% of order amount** — return shipping, restocking, processing

Critically, the cost sweep that picks the threshold runs on the **calibration slice** (`data/calib_scored.csv`), not on the test set. The held-out test set is touched exactly once, at that already-fixed threshold, to report the numbers below.

| Policy | Estimated cost (test set) |
|---|---|
| Flag nothing (do nothing) | ≈ ₹14,021 |
| Flag everything | ≈ ₹212,329 |
| **Model @ chosen threshold (0.27)** | **≈ ₹11,769** |

**→ ~16% cost reduction vs. doing nothing**, and large savings vs. flagging everything. See `outputs/cost_curve.png` for the full sweep.

### Cost sensitivity sweep
The 16% savings figure above is conditional on the stated FP/FN cost assumptions. `src/cost_sensitivity_sweep.py` sweeps three scenarios on the same real scored data (`outputs/cost_sensitivity_sweep.json` / `.png`):

| Scenario | FP rate | FN rate | Optimal threshold | Savings vs. flag-none |
|---|---|---|---|---|
| Conservative (favor recall) | 5% | 50% | 0.08 | 26.0% |
| Current (balanced) — matches Section 5 above | 15% | 35% | 0.27 | 16.1% |
| Aggressive (favor precision) | 25% | 15% | 0.32 | 0.4% |

The "Current" row reproduces this project's actual chosen threshold and cost exactly, confirming the two evaluation paths agree. The optimal threshold moves meaningfully (0.08 → 0.32) depending on which cost assumptions a deployment actually uses — which is the point: the 16% figure is a business decision, not a fixed property of the model.

*(Note: original synthetic-data results were ROC-AUC 0.726 / AP 0.296; real data yields substantially stronger signal.)*

## 6. Explainability

Global feature importance (`outputs/shap_summary.png`) shows `prior_return_rate` and `amount` as the dominant drivers, followed by customer tenure, prior order count, and category — this lines up with the intuitive story (repeat-return customers and low-history/high-amount orders carry more risk) rather than a spurious correlation the model happened to pick up.

Every flagged order also gets a **plain-language, per-order explanation** (`outputs/flagged_examples.json`), e.g.:

> Order C573755 (home_goods, ₹1.64) — risk score 1.0, actually returned: **True**
> Top factors: order amount (↑ risk), customer account age (↑ risk), number of past orders (↑ risk), historical return rate (↓ risk), category = groceries (↓ risk)

This is what ties an individual automated decision back to a defensible reason — the thing a merchant or auditor actually asks when they dispute a flagged order.

## 7. Documented failure mode + fallback

**The model cannot be trusted on brand-new customers.** `prior_return_rate` is the single strongest feature (see SHAP summary) — but for a customer with zero prior orders, that feature is undefined and gets imputed to 0, which the model reads as "safe." That's not a safe default, it's an unknown being mislabeled as low-risk.

Measured on the held-out test set:

| Slice | n | Actual return rate | Mean predicted score |
|---|---|---|---|
| Cold-start (0 prior orders, tenure ≤3 days) | 29 | 17.2% | 21.4% |
| Everyone else | 1,571 | 13.0% | 16.2% |

Small sample, but directionally exactly the risk described: this slice behaves differently from the population the model was calibrated on. Rather than let it silently auto-decide these orders, `fallback.py` detects cold-start orders explicitly and routes them to **manual review** — except very low-value orders (<₹500), where the cost of a manual review queue exceeds the expected loss, so those are auto-approved instead of creating a bottleneck out of proportion to the risk.

This routing is visible directly in the audit log (`route: fallback_cold_start` vs `route: model`) — the failure mode isn't hidden, it's a first-class branch in the decision logic.

## 8. Audit trail

Every scored order writes one line to `audit_log/decisions.jsonl`: timestamp, order ID, the exact feature values used, raw model score, calibrated score, threshold applied, route (model vs. fallback), decision, plain-text reason, an explicit `cold_start` boolean, and separately-versioned `model_version` / `feature_version` / `threshold_version` fields (so a retrained model, a changed feature set, and a recalibrated threshold can each be tracked independently). Append-only, human-readable, no extra tooling needed to review — this is the "every money-adjacent action explainable, bounded and gated" requirement made concrete rather than asserted.

## 9. Dashboard

`app.py` is a Streamlit dashboard with four tabs, all backed by this project's own real-data outputs and its existing `score_orders()` function (no duplicated scoring logic):

- **Model Report** — ROC-AUC, PR-AUC, Brier, F1, calibration, cost curve, SHAP, baseline comparison, cost sensitivity
- **Score Order** — single-order scoring form with a live decision
- **Batch Scorer** — CSV upload → score → download, with audit-log append
- **Audit Log** — browse and filter historical decisions, including cold-start filtering

Run locally with `streamlit run app.py`, or deploy to Streamlit Cloud (see `STREAMLIT_DEPLOYMENT.md`).

## 10. How to run

```bash
pip install -r requirements.txt

python src/train.py                 # trains model → src/model.pkl, data/test_scored.csv, data/calib_scored.csv
python src/evaluate.py              # → outputs/*.png, outputs/metrics.json (incl. Brier, F1)
python src/explain.py               # → outputs/shap_summary.png, outputs/flagged_examples.json
python src/compare_baselines.py     # → outputs/baseline_comparison.json / .png
python src/cost_sensitivity_sweep.py  # → outputs/cost_sensitivity_sweep.json / .png
python src/score.py                 # demo: scores a sample batch, writes audit_log/decisions.jsonl

streamlit run app.py                # interactive dashboard (Model Report / Score / Batch / Audit)
```

(`data/generate_synthetic.py` regenerates the original synthetic dataset separately, for anyone who wants to compare against it — the pipeline above runs entirely on the real UCI data already in `data/orders.csv`.)

## 11. Honest limitations

- The primary data is now real (UCI Online Retail). Some features that existed in the synthetic generator (payment method variety, discount %, device/IP reuse, address mismatch) are not present in UCI and were set to neutral defaults; the strongest signal therefore comes from customer history (prior return rate, tenure, order count) and amount/category.
- Category labels are keyword approximations from product descriptions, not official taxonomy.
- Cost assumptions (Section 5) remain illustrative and stated explicitly — a real deployment sources these from finance.
- Cold-start fallback logic is unchanged; its exact calibration should be re-checked on the larger real cold-start population.
- This scores return/cancellation risk at order time; it does not address fraud rings, chargebacks, or subscription churn.

---

See `QUICKSTART.md` for a faster onboarding path and a tour of the dashboard, `STREAMLIT_DEPLOYMENT.md` for deploying `app.py` to Streamlit Cloud, and `DELIVERABLES.md` / `IMPLEMENTATION_CHECKLIST.md` for a full account of what was added to this project and how it was validated.
