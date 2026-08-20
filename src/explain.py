"""
Explainability layer.

Produces:
  - shap_summary.png          global feature importance (beeswarm)
  - flagged_examples.json      top-N flagged orders with their top contributing
                                 features, phrased in plain language -- this is
                                 what a risk analyst (or the audit log) would read
                                 to understand WHY an order was flagged, not just THAT.

Uses SHAP TreeExplainer on the base XGBoost model (SHAP is computed on raw
model output; the calibrator is a monotonic transform so it doesn't change
which features drove the decision, only the probability scale).
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Portable, machine-independent paths (relative to this file's location).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features

MODEL_PATH = PROJECT_ROOT / "src" / "model.pkl"
TEST_SCORED_PATH = PROJECT_ROOT / "data" / "test_scored.csv"
OUT_DIR = PROJECT_ROOT / "outputs"

FEATURE_LABELS = {
    "amount": "order amount",
    "discount_pct": "discount applied",
    "customer_tenure_days": "customer account age",
    "is_new_customer": "brand-new customer",
    "prior_orders": "number of past orders",
    "prior_returns": "number of past returns",
    "prior_return_rate": "historical return rate",
    "device_ip_reuse": "device/IP shared with other accounts",
    "address_mismatch": "billing/shipping address mismatch",
    "hour_of_day": "hour of purchase",
    "is_late_night": "late-night purchase (12am-5am)",
}


def humanize_feature(fname):
    if fname in FEATURE_LABELS:
        return FEATURE_LABELS[fname]
    if fname.startswith("category__"):
        return f"category = {fname.split('__', 1)[1]}"
    if fname.startswith("payment_method__"):
        return f"payment method = {fname.split('__', 1)[1]}"
    return fname


def main():
    with open(MODEL_PATH, "rb") as f:
        artifact = pickle.load(f)
    base_model = artifact["base_model"]
    feature_columns = artifact["feature_columns"]
    cat_map = artifact["category_map"]

    test_df = pd.read_csv(TEST_SCORED_PATH, parse_dates=["order_date"])
    X_test, _, _ = build_features(test_df, fit_categories=cat_map)
    X_test = X_test[feature_columns]

    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer.shap_values(X_test)

    # Global summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Per-order explanations for the top-N highest-risk flagged orders
    top_n = 5
    top_idx = test_df["risk_score"].sort_values(ascending=False).index[:top_n]

    flagged_examples = []
    for idx in top_idx:
        row_shap = shap_values[idx]
        order = test_df.loc[idx]

        contrib = sorted(
            zip(feature_columns, row_shap),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:5]

        flagged_examples.append({
            "order_id": order["order_id"],
            "risk_score": round(float(order["risk_score"]), 3),
            "category": order["category"],
            "amount": float(order["amount"]),
            "actually_returned": bool(order["is_returned"]),
            "top_contributing_factors": [
                {
                    "factor": humanize_feature(feat),
                    "shap_contribution": round(float(val), 4),
                    "direction": "increases risk" if val > 0 else "decreases risk",
                }
                for feat, val in contrib
            ],
        })

    with open(f"{OUT_DIR}/flagged_examples.json", "w") as f:
        json.dump(flagged_examples, f, indent=2)

    print(f"Saved SHAP summary plot and {len(flagged_examples)} flagged order explanations.")
    print(json.dumps(flagged_examples[0], indent=2))


if __name__ == "__main__":
    main()
