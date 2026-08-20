"""
Feature engineering for the return-risk scorer.

Kept deliberately simple and explainable: every feature here has an obvious
business meaning, which matters for the SHAP explanations downstream and for
an auditor reading the decision log to make sense of a flagged order.
"""

import pandas as pd

CATEGORICAL_COLS = ["category", "payment_method"]

NUMERIC_COLS = [
    "amount",
    "discount_pct",
    "customer_tenure_days",
    "is_new_customer",
    "prior_orders",
    "prior_returns",
    "prior_return_rate",
    "device_ip_reuse",
    "address_mismatch",
    "hour_of_day",
    "is_late_night",
]


def build_features(df: pd.DataFrame, fit_categories: dict | None = None):
    """
    One-hot encodes categorical columns and returns (X, y, category_map).
    If fit_categories is provided (from training), applies the same category
    set at inference time so column shapes always match — this is what
    prevents silent train/serve skew.
    """
    df = df.copy()

    if fit_categories is None:
        fit_categories = {col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_COLS}

    encoded_parts = [df[NUMERIC_COLS].reset_index(drop=True)]
    for col in CATEGORICAL_COLS:
        for cat_val in fit_categories[col]:
            encoded_parts.append(
                pd.Series((df[col] == cat_val).astype(int), name=f"{col}__{cat_val}").reset_index(drop=True)
            )

    X = pd.concat(encoded_parts, axis=1)
    y = df["is_returned"].reset_index(drop=True) if "is_returned" in df.columns else None

    return X, y, fit_categories


def temporal_split(df: pd.DataFrame, test_frac: float = 0.2):
    """
    Splits by order_date rather than randomly — held-out set is the most
    recent slice of orders, simulating real deployment where you train on
    the past and score the future.
    """
    df_sorted = df.sort_values("order_date").reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - test_frac))
    train_df = df_sorted.iloc[:split_idx].reset_index(drop=True)
    test_df = df_sorted.iloc[split_idx:].reset_index(drop=True)
    return train_df, test_df
