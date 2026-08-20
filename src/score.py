"""
Scoring pipeline: the piece that would actually run in production.

Every scored order writes ONE line to audit_log/decisions.jsonl containing:
  timestamp, order_id, the exact feature values used, raw score, calibrated
  score, threshold applied, decision, route, cold_start flag, and separately
  versioned model_version / feature_version / threshold_version.

This is deliberately append-only and human-readable (JSONL) so it can be
handed to a risk/compliance reviewer without any extra tooling -- this is
the "explainable, bounded and gated" requirement made concrete, and it's
what ties an individual decision back to the SHAP explanation for that
same order if someone disputes it later.
"""

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Portable, machine-independent paths (relative to this file's location),
# so this module works unchanged whether imported from the CLI, Streamlit,
# or any other entry point, on any machine.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features
from fallback import needs_fallback, fallback_decision

MODEL_PATH = PROJECT_ROOT / "src" / "model.pkl"
MODEL_META_PATH = PROJECT_ROOT / "src" / "model_meta.json"
AUDIT_LOG_PATH = PROJECT_ROOT / "audit_log" / "decisions.jsonl"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"

# Bumped independently when the corresponding artifact changes, so the audit
# log can distinguish "which feature set produced this score" from "which
# threshold was applied" without conflating them into one model_version string.
FEATURE_VERSION = "1.0"
THRESHOLD_VERSION = "1.0"

# Columns this pipeline generates. If a batch CSV already contains any of
# these (e.g. a previously-scored file gets re-uploaded), they're dropped
# from the input before scoring so the freshly computed values win instead
# of pandas suffixing them into risk_score_x / risk_score_y on merge.
GENERATED_COLUMNS = ["risk_score", "decision", "route", "reason"]


def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        artifact = pickle.load(f)
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
    with open(MODEL_META_PATH, "r") as f:
        model_meta = json.load(f)
    return artifact, metrics["chosen_threshold"], model_meta["model_version"]


def score_orders(orders_df: pd.DataFrame, write_audit_log: bool = True) -> pd.DataFrame:
    """
    Scores a batch of new orders. Routes cold-start / low-confidence orders
    to the fallback path instead of trusting the model blindly (see fallback.py).
    Returns the input df with risk_score, decision, and routing columns added.

    If orders_df already has any previously-generated scoring columns
    (risk_score, decision, route, reason -- e.g. a re-uploaded scored CSV),
    those are dropped first so the newly computed values overwrite them
    instead of the merge suffixing duplicates like risk_score_x/risk_score_y.
    """
    artifact, threshold, model_version = load_artifacts()
    base_model = artifact["base_model"]
    calibrator = artifact["calibrator"]
    feature_columns = artifact["feature_columns"]
    cat_map = artifact["category_map"]

    orders_df = orders_df.drop(columns=[c for c in GENERATED_COLUMNS if c in orders_df.columns])

    X, _, _ = build_features(orders_df, fit_categories=cat_map)
    X = X.reindex(columns=feature_columns, fill_value=0)

    raw_scores = base_model.predict_proba(X)[:, 1]
    calibrated_scores = calibrator.predict(raw_scores)

    results = []
    log_lines = []

    for i, (_, order) in enumerate(orders_df.iterrows()):
        raw_score = float(raw_scores[i])
        risk_score = float(calibrated_scores[i])

        # Explicit cold-start flag, independent of which branch handled the
        # order -- lets the audit log/dashboard filter on this directly
        # rather than inferring it from the route string.
        is_cold_start = needs_fallback(order)

        if is_cold_start:
            decision, route, reason = fallback_decision(order, risk_score)
        else:
            decision = "flag_for_review" if risk_score >= threshold else "auto_approve"
            route = "model"
            reason = f"model score {risk_score:.3f} vs threshold {threshold:.3f}"

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "order_id": order["order_id"],
            "features_used": {col: (order[col].item() if hasattr(order[col], "item") else order[col])
                               for col in ["amount", "category", "payment_method", "customer_tenure_days",
                                           "prior_return_rate", "device_ip_reuse", "address_mismatch"]},
            "raw_score": round(raw_score, 4),
            "calibrated_risk_score": round(risk_score, 4),
            "threshold_applied": threshold,
            "route": route,
            "decision": decision,
            "reason": reason,
            "cold_start": is_cold_start,
            "model_version": model_version,
            "feature_version": FEATURE_VERSION,
            "threshold_version": THRESHOLD_VERSION,
        }
        log_lines.append(record)
        results.append({
            "order_id": order["order_id"],
            "risk_score": risk_score,
            "route": route,
            "decision": decision,
            "reason": reason,
        })

    if write_audit_log:
        # Recreate audit_log/ and decisions.jsonl on demand -- the log is
        # append-only demo/runtime output, not something that needs to ship
        # pre-populated, so it's fine (and expected) for this to start empty.
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(AUDIT_LOG_PATH, "a") as f:
            for record in log_lines:
                f.write(json.dumps(record) + "\n")

    results_df = pd.DataFrame(results)
    return orders_df.merge(results_df, on="order_id")


if __name__ == "__main__":
    # Demo: score a small sample batch from the test set and show the audit trail
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "orders.csv", parse_dates=["order_date"])
    sample = test_df.sample(10, random_state=7)
    scored = score_orders(sample)
    print(scored[["order_id", "category", "amount", "risk_score", "route", "decision"]].to_string(index=False))
    print(f"\nAudit log written to {AUDIT_LOG_PATH}")
