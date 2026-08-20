"""
Evaluates the return-risk model on the held-out test set.

Produces (in outputs/):
  - pr_curve.png          precision/recall across thresholds
  - calibration_curve.png predicted probability vs observed return rate
  - cost_curve.png        total business cost vs threshold, with chosen point marked
  - confusion_matrix.png  at the chosen operating threshold
  - metrics.json          all numbers, for the README / video narration

Cost assumptions (stated explicitly, not hidden):
  - False positive (blocking/flagging a GOOD order): cost = 0.15 x order amount
    (lost margin from friction/manual review/customer irritation, avg order ~1000)
  - False negative (missing an order that GETS returned): cost = 0.35 x order amount
    (return shipping, restocking, processing, and the lost sale)
  These are illustrative, deliberately documented assumptions -- a real
  deployment would source these from finance, not invent them silently.

Threshold selection: the cost-minimizing threshold is chosen by sweeping the
CALIBRATION slice (data/calib_scored.csv), never the test set. The test set
is only used once, at that already-chosen threshold, to report precision/
recall/cost/confusion-matrix. Picking the threshold on the same data used to
report its performance would silently inflate every downstream number --
this keeps the reported test metrics genuinely held-out.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    f1_score,
)

# Portable, machine-independent paths (relative to this file's location).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs"
TEST_SCORED_PATH = PROJECT_ROOT / "data" / "test_scored.csv"
CALIB_SCORED_PATH = PROJECT_ROOT / "data" / "calib_scored.csv"

FP_COST_RATE = 0.15  # cost of wrongly flagging a good order, as a fraction of order amount
FN_COST_RATE = 0.35  # cost of missing a return, as a fraction of order amount


def select_threshold(y_true, y_score, amounts):
    """
    Sweeps thresholds and returns the cost-minimizing one. Called on the
    CALIBRATION slice only -- this is a model-selection step, not a metric,
    so it must never see the test set.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in thresholds:
        preds = (y_score >= t).astype(int)
        fp_mask = (preds == 1) & (y_true == 0)
        fn_mask = (preds == 0) & (y_true == 1)
        cost = (amounts[fp_mask] * FP_COST_RATE).sum() + (amounts[fn_mask] * FN_COST_RATE).sum()
        costs.append(cost)

    costs = np.array(costs)
    best_idx = np.argmin(costs)
    return float(thresholds[best_idx]), thresholds, costs


def plot_pr_curve(y_true, y_score):
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color="#B8860B", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (AP = {ap:.3f})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/pr_curve.png", dpi=150)
    plt.close()
    return ap, precision, recall, thresholds


def plot_calibration_curve(y_true, y_score, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(y_score, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    observed_rates, predicted_means, counts = [], [], []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.sum() > 0:
            observed_rates.append(y_true[mask].mean())
            predicted_means.append(y_score[mask].mean())
            counts.append(mask.sum())

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    plt.plot(predicted_means, observed_rates, marker="o", color="#B8860B", label="Model")
    plt.xlabel("Predicted risk score (mean per bin)")
    plt.ylabel("Observed return rate")
    plt.title("Calibration Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/calibration_curve.png", dpi=150)
    plt.close()
    return list(zip(predicted_means, observed_rates, counts))


def plot_cost_curve(chosen_threshold, calib_thresholds, calib_costs, test_cost_at_threshold):
    """
    Plots the cost sweep computed on the CALIBRATION slice (where the
    threshold was actually selected), with the chosen threshold marked.
    Also annotates the cost that threshold produces on the held-out test
    set, so the plot makes the calib-select / test-report split visible
    rather than implying the curve itself was computed on test.
    """
    plt.figure(figsize=(6, 5))
    plt.plot(calib_thresholds, calib_costs, color="#B8860B", linewidth=2,
              label="Cost on calibration slice")
    plt.axvline(chosen_threshold, color="crimson", linestyle="--",
                label=f"Chosen threshold = {chosen_threshold:.2f}\n(test-set cost at this threshold: ₹{test_cost_at_threshold:,.0f})")
    plt.xlabel("Decision threshold")
    plt.ylabel("Total estimated cost (₹)")
    plt.title("Cost Curve: Threshold Selected on Calibration Slice")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/cost_curve.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_score, threshold):
    preds = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)

    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="YlOrBr")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                      color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["Predicted: Keep", "Predicted: Flag"])
    plt.yticks([0, 1], ["Actual: Not Returned", "Actual: Returned"])
    plt.title(f"Confusion Matrix @ threshold={threshold:.2f}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150)
    plt.close()
    return cm


def main():
    df = pd.read_csv(TEST_SCORED_PATH)
    y_true = df["is_returned"].values
    y_score = df["risk_score"].values
    amounts = df["amount"].values

    calib_df = pd.read_csv(CALIB_SCORED_PATH)
    calib_y_true = calib_df["is_returned"].values
    calib_y_score = calib_df["risk_score"].values
    calib_amounts = calib_df["amount"].values

    # Threshold is selected on the CALIBRATION slice only -- the test set
    # below is used exactly once, at this fixed threshold, purely to report
    # numbers. It never influences which threshold gets chosen.
    chosen_threshold, calib_thresholds, calib_costs = select_threshold(
        calib_y_true, calib_y_score, calib_amounts
    )

    ap, precision, recall, thresholds = plot_pr_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    calib_points = plot_calibration_curve(y_true, y_score)
    cm = plot_confusion_matrix(y_true, y_score, chosen_threshold)

    tn, fp, fn, tp = cm.ravel()
    precision_at_thr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_at_thr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # Brier score: mean squared error between calibrated probability and
    # outcome -- a proper scoring rule that rewards both discrimination and
    # calibration, computed on the full held-out test set (not threshold-dependent).
    brier = brier_score_loss(y_true, y_score)

    # F1 at the project's actual selected (cost-minimizing) threshold -- not
    # a separately-tuned F1-optimal threshold, so it reflects the operating
    # point the system actually uses.
    f1_at_thr = f1_score(y_true, (y_score >= chosen_threshold).astype(int))

    # Cost on the test set AT the calib-selected threshold (reporting only,
    # not used to pick the threshold).
    preds = (y_score >= chosen_threshold).astype(int)
    fp_mask = (preds == 1) & (y_true == 0)
    fn_mask = (preds == 0) & (y_true == 1)
    test_cost_at_threshold = float(
        (amounts[fp_mask] * FP_COST_RATE).sum() + (amounts[fn_mask] * FN_COST_RATE).sum()
    )

    plot_cost_curve(chosen_threshold, calib_thresholds, calib_costs, test_cost_at_threshold)

    # Cost of a naive "flag everyone" / "flag no one" baseline, for comparison
    cost_flag_none = float((amounts[y_true == 1] * FN_COST_RATE).sum())
    cost_flag_all = float((amounts[y_true == 0] * FP_COST_RATE).sum())

    metrics = {
        "roc_auc": round(float(roc_auc), 4),
        "average_precision": round(float(ap), 4),
        "chosen_threshold": round(float(chosen_threshold), 3),
        "threshold_selected_on": "calibration slice (data/calib_scored.csv), not test",
        "precision_at_threshold": round(float(precision_at_thr), 4),
        "recall_at_threshold": round(float(recall_at_thr), 4),
        "f1_at_threshold": round(float(f1_at_thr), 4),
        "brier_score": round(float(brier), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "estimated_cost_at_chosen_threshold_inr": round(test_cost_at_threshold, 2),
        "estimated_cost_flag_none_inr": round(cost_flag_none, 2),
        "estimated_cost_flag_all_inr": round(cost_flag_all, 2),
        "cost_savings_vs_flag_none_pct": round(100 * (1 - test_cost_at_threshold / cost_flag_none), 2) if cost_flag_none > 0 else None,
        "fp_cost_rate_assumption": FP_COST_RATE,
        "fn_cost_rate_assumption": FN_COST_RATE,
        "calibration_bins": [
            {"predicted_mean": round(p, 3), "observed_rate": round(o, 3), "n": int(n)}
            for p, o, n in calib_points
        ],
        "n_test_orders": len(df),
        "n_calib_orders": len(calib_df),
    }

    with open(f"{OUT_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
