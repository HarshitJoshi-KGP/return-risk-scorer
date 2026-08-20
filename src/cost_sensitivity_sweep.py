"""
Cost sensitivity analysis: sweep across several FP/FN cost assumptions to
show how the optimal decision threshold -- and the resulting savings claim
in outputs/metrics.json -- shift with different business priorities.

Uses this project's REAL scored data (data/calib_scored.csv to select each
scenario's threshold, data/test_scored.csv to report it), the same
calib-select / test-report split evaluate.py uses. The "current (balanced)"
scenario intentionally matches evaluate.py's FP_COST_RATE/FN_COST_RATE
(0.15 / 0.35) so it reproduces the chosen_threshold already in metrics.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"

COST_SCENARIOS = [
    {"name": "Conservative (favor recall)", "fp_rate": 0.05, "fn_rate": 0.50},
    {"name": "Current (balanced)", "fp_rate": 0.15, "fn_rate": 0.35},
    {"name": "Aggressive (favor precision)", "fp_rate": 0.25, "fn_rate": 0.15},
]


def main():
    print("[1] Loading calibration data (real UCI, threshold selection only)...")
    calib_data = pd.read_csv(DATA_DIR / "calib_scored.csv")
    y_calib = calib_data["is_returned"]
    scores_calib = calib_data["risk_score"]
    amounts_calib = calib_data["amount"]
    print(f"  Calibration set: n={len(y_calib)}, return_rate={y_calib.mean():.3f}")

    print("[1b] Loading held-out test data (real UCI, reporting only)...")
    test_data = pd.read_csv(DATA_DIR / "test_scored.csv")
    y_test = test_data["is_returned"]
    scores_test = test_data["risk_score"]
    amounts_test = test_data["amount"]
    print(f"  Test set: n={len(y_test)}, return_rate={y_test.mean():.3f}")

    thresholds = np.arange(0.01, 0.99, 0.01)
    results = {"scenarios": {}, "threshold_sweep": {"thresholds": [round(t, 2) for t in thresholds]}}

    print("\n[2] Cost sensitivity sweep...")

    for scenario in COST_SCENARIOS:
        fp_rate = scenario["fp_rate"]
        fn_rate = scenario["fn_rate"]

        # Cost is computed per-order (amount x rate), summed -- consistent
        # with evaluate.py's select_threshold, not an average-amount proxy.
        costs_calib = []
        costs_test = []

        for threshold in thresholds:
            preds_calib = (scores_calib >= threshold).astype(int)
            fp_mask_c = (preds_calib == 1) & (y_calib == 0)
            fn_mask_c = (preds_calib == 0) & (y_calib == 1)
            cost_calib = (amounts_calib[fp_mask_c] * fp_rate).sum() + (amounts_calib[fn_mask_c] * fn_rate).sum()
            costs_calib.append(float(cost_calib))

            preds_test = (scores_test >= threshold).astype(int)
            fp_mask_t = (preds_test == 1) & (y_test == 0)
            fn_mask_t = (preds_test == 0) & (y_test == 1)
            cost_test = (amounts_test[fp_mask_t] * fp_rate).sum() + (amounts_test[fn_mask_t] * fn_rate).sum()
            costs_test.append(float(cost_test))

        # Threshold is selected on the CALIBRATION slice only, same rule as
        # evaluate.py -- the test set is touched once, at that fixed
        # threshold, to report the cost below.
        best_idx = int(np.argmin(costs_calib))
        best_threshold = float(thresholds[best_idx])
        best_cost_test = costs_test[best_idx]

        cost_none = float((amounts_test[y_test == 1] * fn_rate).sum())
        cost_all = float((amounts_test[y_test == 0] * fp_rate).sum())
        savings_vs_none = (1 - best_cost_test / cost_none) * 100 if cost_none > 0 else 0.0

        results["scenarios"][scenario["name"]] = {
            "fp_cost_rate": fp_rate,
            "fn_cost_rate": fn_rate,
            "optimal_threshold": round(best_threshold, 3),
            "cost_at_optimal_threshold_test_inr": round(best_cost_test, 2),
            "cost_flag_none_test_inr": round(cost_none, 2),
            "cost_flag_all_test_inr": round(cost_all, 2),
            "savings_vs_flag_none_pct": round(savings_vs_none, 2),
        }

        print(f"  {scenario['name']:<30} FP={fp_rate}, FN={fn_rate}")
        print(f"    -> Optimal threshold: {best_threshold:.3f}, cost @ test: Rs.{best_cost_test:,.0f}")
        print(f"    -> Savings vs flag-none: {savings_vs_none:.1f}%")

        results["threshold_sweep"][scenario["name"]] = {
            "costs_on_calib": [round(c, 2) for c in costs_calib],
            "costs_on_test": [round(c, 2) for c in costs_test],
        }

    with open(OUT_DIR / "cost_sensitivity_sweep.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n[3] Saved cost_sensitivity_sweep.json")

    # Visualization: optimal thresholds and costs across scenarios
    fig, ax = plt.subplots(figsize=(12, 6))

    scenario_names = [s["name"] for s in COST_SCENARIOS]
    optimal_thresholds = [results["scenarios"][n]["optimal_threshold"] for n in scenario_names]
    optimal_costs = [results["scenarios"][n]["cost_at_optimal_threshold_test_inr"] for n in scenario_names]
    cost_none_vals = [results["scenarios"][n]["cost_flag_none_test_inr"] for n in scenario_names]

    x = np.arange(len(scenario_names))
    width = 0.35

    ax.bar(x - width / 2, optimal_costs, width, label="Model @ optimal threshold", alpha=0.8, color="#4C72B0")
    ax.bar(x + width / 2, cost_none_vals, width, label="Flag nothing (baseline)", alpha=0.8, color="#B8860B")

    ax.set_ylabel("Estimated cost on held-out test set (Rs.)")
    ax.set_title("Optimal Decision Threshold Shifts With Cost Assumptions (Real UCI Data)")
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names, fontsize=10)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for i, (threshold, cost) in enumerate(zip(optimal_thresholds, optimal_costs)):
        ax.text(i - width / 2, cost + max(optimal_costs) * 0.02, f"Threshold\n{threshold:.2f}",
                ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "cost_sensitivity_sweep.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved cost_sensitivity_sweep.png")

    print(f"\nOptimal threshold ranges from {min(optimal_thresholds):.3f} to {max(optimal_thresholds):.3f} "
          f"across scenarios -- the reported cost-savings figure is conditional on the FP/FN cost assumptions.")


if __name__ == "__main__":
    main()
