"""How much of the headline score survives when the label is built correctly?

    python src/linked_labels.py        # writes outputs/linked_labels.json

In data/orders.csv every "returned" row IS a cancellation invoice (its id starts with
"C") and every other row is a purchase. A model trained on it learns to tell the two
document types apart, and cancellations are small, so order amount alone nearly
solves it. That is not the question a merchant asks.

This script asks the real question: at the moment of purchase, will any line of this
order be cancelled within 30 days? Each cancelled line is linked to the customer's most
recent earlier purchase of the same product. History features count only returns that
had already happened. The newest 20% of orders are the test set, with a 30-day gap
before it so that every training label was known by then.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
WINDOW = pd.Timedelta(days=30)
NOT_PRODUCTS = {"POST", "D", "M", "BANK CHARGES", "PADS", "DOT", "CRUK", "C2"}
FEATURES = ["amount", "lines", "quantity", "largest_line", "mean_price", "is_uk",
            "prior_orders", "prior_returns", "prior_return_rate", "tenure_days", "hour"]


def build_orders(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.dropna(subset=["CustomerID"]).copy()
    raw["InvoiceNo"] = raw["InvoiceNo"].astype(str)
    raw["when"] = pd.to_datetime(raw["InvoiceDate"])
    raw = raw[~raw["StockCode"].astype(str).isin(NOT_PRODUCTS)]
    is_cancel = raw["InvoiceNo"].str.startswith("C")
    cancels = raw[is_cancel].sort_values("when")
    bought = raw[~is_cancel & (raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)].sort_values("when").copy()

    links = pd.merge_asof(
        cancels[["when", "CustomerID", "StockCode"]].assign(cancelled_at=cancels["when"]),
        bought[["when", "CustomerID", "StockCode", "InvoiceNo"]].assign(bought_at=bought["when"]),
        on="when", by=["CustomerID", "StockCode"],
    ).dropna(subset=["InvoiceNo"])
    links = links[links["cancelled_at"] - links["bought_at"] <= WINDOW]
    first_return = links.groupby("InvoiceNo")["cancelled_at"].min()

    bought["line_total"] = bought["Quantity"] * bought["UnitPrice"]
    orders = bought.groupby("InvoiceNo").agg(
        when=("when", "min"), customer=("CustomerID", "first"), amount=("line_total", "sum"),
        lines=("StockCode", "nunique"), quantity=("Quantity", "sum"),
        largest_line=("line_total", "max"), mean_price=("UnitPrice", "mean"),
        is_uk=("Country", lambda c: int(c.iloc[0] == "United Kingdom")),
    ).reset_index().sort_values("when", ignore_index=True)
    orders["returned_at"] = orders["InvoiceNo"].map(first_return)
    orders["returned"] = orders["returned_at"].notna().astype(int)
    orders["hour"] = orders["when"].dt.hour

    history = []
    for _, g in orders.groupby("customer"):
        when, returned_at = g["when"].to_numpy(), g["returned_at"].to_numpy()
        for i, now in zip(g.index, when):
            n, r = int((when < now).sum()), int((returned_at < now).sum())
            history.append((i, n, r, r / n if n else 0.0, (now - when[0]) / np.timedelta64(1, "D")))
    cols = ["i", "prior_orders", "prior_returns", "prior_return_rate", "tenure_days"]
    orders = orders.join(pd.DataFrame(history, columns=cols).set_index("i"))
    return orders[orders["when"] <= raw["when"].max() - WINDOW].reset_index(drop=True)


def main():
    v1 = pd.read_csv(ROOT / "data" / "orders.csv", parse_dates=["order_date"]).sort_values("order_date")
    v1_test = v1.iloc[int(len(v1) * 0.8):]

    orders = build_orders(pd.read_csv(ROOT / "data" / "OnlineRetail.csv", encoding="latin1"))
    cut = int(len(orders) * 0.8)
    test = orders.iloc[cut:]
    train = orders[orders["when"] < test["when"].iloc[0] - WINDOW]
    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, random_state=0)
    model.fit(train[FEATURES], train["returned"])
    score, y = model.predict_proba(test[FEATURES])[:, 1], test["returned"].to_numpy()

    rng, boots = np.random.default_rng(0), []
    for _ in range(1000):
        j = rng.integers(0, len(y), len(y))
        boots.append(roc_auc_score(y[j], score[j]))

    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    result = {
        "original_label": {
            "returned_rows_that_are_cancellation_invoices_pct": float(
                100 * v1.loc[v1["is_returned"] == 1, "order_id"].astype(str).str.startswith("C").mean()),
            "model_roc_auc": metrics["roc_auc"],
            "amount_alone_roc_auc": float(roc_auc_score(v1_test["is_returned"], -v1_test["amount"])),
        },
        "linked_label": {
            "n_train": len(train), "n_test": len(test), "test_return_rate": float(y.mean()),
            "roc_auc": float(roc_auc_score(y, score)),
            "roc_auc_95ci": [float(v) for v in np.percentile(boots, [2.5, 97.5])],
            "pr_auc": float(average_precision_score(y, score)),
            "amount_alone_roc_auc": float(roc_auc_score(y, test["amount"])),
        },
    }
    (ROOT / "outputs" / "linked_labels.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
