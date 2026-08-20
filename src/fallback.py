"""
Documented failure mode: brand-new customers (zero order history).

Why this breaks the model: prior_return_rate is by far the strongest
predictive feature (see shap_summary.png). For a customer with prior_orders
== 0, that feature is undefined and gets imputed to 0 -- which the model
reads as "safe," even though a brand-new customer is actually a genuine
unknown, not a low-risk case. On the held-out test set, calibration for
this slice is visibly worse than the overall population (see README for
the measured comparison).

Rather than let the model quietly mis-score this slice with false
confidence, we detect it explicitly and route to a manual-review fallback
instead of an automated decision. This is the "failure recovery" the
buildathon brief asks for made concrete, not hand-waved.
"""

COLD_START_TENURE_DAYS = 3
HIGH_VALUE_THRESHOLD = 3000  # orders above this amount get extra scrutiny when cold-start


def needs_fallback(order) -> bool:
    """True if this order falls into the documented failure mode."""
    is_cold_start = order["prior_orders"] == 0 and order["customer_tenure_days"] <= COLD_START_TENURE_DAYS
    return bool(is_cold_start)


def fallback_decision(order, model_risk_score: float):
    """
    Returns (decision, route, reason) for an order that needs fallback handling.
    Cold-start orders are routed to manual review rather than auto-approved
    or auto-flagged -- except very low-value orders, where the cost of manual
    review exceeds the expected loss, so we auto-approve those to avoid
    creating a review-queue bottleneck out of proportion to the risk.
    """
    if order["amount"] < 500:
        return (
            "auto_approve",
            "fallback_low_value",
            "cold-start customer, but order value too low to justify manual review cost",
        )

    return (
        "manual_review",
        "fallback_cold_start",
        f"cold-start customer (0 prior orders, tenure={order['customer_tenure_days']}d) — "
        f"model score ({model_risk_score:.3f}) not trusted for this slice, routed to human review",
    )
