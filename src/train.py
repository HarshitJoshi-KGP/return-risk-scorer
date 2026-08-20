"""
Trains the return-risk model.

Model choice: gradient-boosted trees (XGBoost).
Why: tabular data with mixed numeric/categorical, non-linear interactions
(e.g. new-customer x high-amount x address-mismatch), robust to unscaled
features, and it gives well-behaved feature importances / SHAP values for
the explainability requirement. A deep net would need far more data to
beat GBTs here and would cost interpretability for no accuracy gain —
that's the "right tool for the right place" tradeoff made explicit.

Calibration: raw GBT probabilities are often not well-calibrated at the
tails. We fit isotonic regression on top of the base model using a held-out
calibration slice so the score is approximately probability-like (e.g. a
score of 0.8 is meant to roughly track an 80% empirical return rate for
orders in that range) rather than an exact probability -- calibration
quality varies across score ranges, so downstream cost-based threshold
decisions should treat scores as directional risk estimates, not precise
probabilities.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.isotonic import IsotonicRegression

# Portable, machine-independent paths: everything is relative to this file's
# location (src/), so the project runs unchanged on any machine or in CI.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features, temporal_split

DATA_PATH = PROJECT_ROOT / "data" / "orders.csv"
MODEL_PATH = PROJECT_ROOT / "src" / "model.pkl"
META_PATH = PROJECT_ROOT / "src" / "model_meta.json"


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["order_date"])

    # Temporal split: train / calibration / test (held-out, most recent)
    train_full, test_df = temporal_split(df, test_frac=0.2)
    train_df, calib_df = temporal_split(train_full, test_frac=0.15)

    X_train, y_train, cat_map = build_features(train_df)
    X_calib, y_calib, _ = build_features(calib_df, fit_categories=cat_map)
    X_test, y_test, _ = build_features(test_df, fit_categories=cat_map)

    base_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    base_model.fit(X_train, y_train)

    # Isotonic calibration on the separate calibration slice (not test!)
    # Manual fit (rather than CalibratedClassifierCV) keeps the calibration
    # step transparent and auditable: raw GBT score -> isotonic map -> calibrated score.
    raw_calib_scores = base_model.predict_proba(X_calib)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_calib_scores, y_calib)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "base_model": base_model,
            "calibrator": calibrator,
            "feature_columns": list(X_train.columns),
            "category_map": cat_map,
        }, f)

    meta = {
        "n_train": len(train_df),
        "n_calib": len(calib_df),
        "n_test": len(test_df),
        "train_date_range": [str(train_df.order_date.min()), str(train_df.order_date.max())],
        "test_date_range": [str(test_df.order_date.min()), str(test_df.order_date.max())],
        "train_return_rate": float(y_train.mean()),
        "test_return_rate": float(y_test.mean()),
        "feature_columns": list(X_train.columns),
        "model_version": "return-risk-scorer-v1",
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print("Training complete.")
    print(json.dumps(meta, indent=2))

    # Save test set predictions for downstream evaluation/explainability scripts
    raw_test_scores = base_model.predict_proba(X_test)[:, 1]
    calibrated_test_scores = calibrator.predict(raw_test_scores)
    test_out = test_df.copy()
    test_out["raw_score"] = raw_test_scores
    test_out["risk_score"] = calibrated_test_scores
    test_out.to_csv(PROJECT_ROOT / "data" / "test_scored.csv", index=False)

    # Also save calibration-slice predictions. These are used (not the test set!)
    # to pick the cost-minimizing decision threshold in evaluate.py, so the
    # threshold itself is chosen on data the reported test metrics never touch.
    calibrated_calib_scores = calibrator.predict(raw_calib_scores)
    calib_out = calib_df.copy()
    calib_out["raw_score"] = raw_calib_scores
    calib_out["risk_score"] = calibrated_calib_scores
    calib_out.to_csv(PROJECT_ROOT / "data" / "calib_scored.csv", index=False)


if __name__ == "__main__":
    main()
