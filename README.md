# Return-Risk Scorer

[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://fhfuukgtvzdacfeexw2s46.streamlit.app/)

Scores an order's return risk and turns the score into a decision: approve, flag, or send to a person.
Built on real transactions from the
[UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail). Shortlisted in the
top 200 of the Razorpay AI Buildathon 2026.

The focus is the decision layer around the model: calibrated scores, a threshold chosen by cost, a
reason for every decision, an audit log, and a fallback for customers the model knows nothing about.

![Dashboard](docs/dashboard.png)

## Results, and a problem with the labels

| Question the model answers | ROC-AUC | PR-AUC | Order amount alone |
|---|---|---|---|
| Is this invoice a cancellation? (deployed model) | 0.943 | 0.764 | 0.929 |
| **Will this purchase be cancelled within 30 days?** | **0.695** (95% CI 0.668 to 0.723) | **0.299** | 0.642 |

**The first row is inflated.** In the prepared data, every "returned" order is itself a cancellation
invoice, and every other order is a purchase. Cancellations are small, so the amount nearly gives the
answer away.

The second row is the question a merchant would ask. `src/linked_labels.py` matches each cancelled line
to the customer's most recent earlier purchase of that product, and counts only returns that had
already happened when the order was placed. On 3,136 later orders, 14.4% are cancelled. The model still
beats chance and order amount, by a modest margin.

The deployed model, its threshold and the cost figures below still use the first labels. Moving them to
the linked labels is the next step.

## How a decision is made

```
order → XGBoost → isotonic calibration → threshold → approve / flag
          └ no order history? → fallback: approve if small, otherwise a person decides
every decision → audit log with inputs, score, reason and versions
```

* **Calibration.** Scores are mapped to probabilities on a separate slice of data.
* **Threshold by cost.** A wrong flag is assumed to cost 15% of the order and a missed return 35%. The
  cheapest threshold (0.27) is picked on the calibration slice; the test set is used once.
* **Explanations.** SHAP names the top factors behind each score.
* **Audit log.** One line per decision in `audit_log/decisions.jsonl`, with separate versions for the
  model, features and threshold.

### Does the threshold depend on the costs?

Yes, a lot. That makes it a business decision:

| Assumed cost | Wrong flag | Missed return | Best threshold | Saving against flagging nothing |
|---|---|---|---|---|
| Favour catching returns | 5% | 50% | 0.08 | 26.0% |
| **Used here** | 15% | 35% | 0.27 | 16.1% |
| Favour few flags | 25% | 15% | 0.32 | 0.4% |

These savings use the original labels, so read them as a comparison between settings, not a forecast.

### New customers

| Test orders | n | Returned | Mean score |
|---|---|---|---|
| New customers (no orders, joined within 3 days) | 419 | 0.2% | 2.7% |
| Everyone else | 3,968 | 15.4% | 16.6% |

New customers look safe here because someone new has nothing to cancel yet. That is a product of the
labels, not evidence that they are low risk, so the fallback does not trust the score for them.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py              # report, single orders, CSV batches, audit log
```

To host it on Streamlit Community Cloud, set the main file to `app.py`. No secrets needed.

```bash
python src/train.py                    # fit and calibrate
python src/evaluate.py                 # metrics, threshold, plots
python src/explain.py                  # SHAP
python src/compare_baselines.py        # logistic regression and random forest
python src/cost_sensitivity_sweep.py   # the cost table
python src/linked_labels.py            # the linked-label result
```

## Limitations

* The script that turned the raw UCI file into `data/orders.csv` is not in this repository.
* Amounts are in pounds. The dashboard shows ₹, and the "small order" limit of 500 is applied to pounds.
* Payment method, discount, device and address fields do not exist in this dataset and hold fixed values.
* Product categories are guessed from keywords.
* The two cost rates are assumptions.
* There are no automated tests yet.

## Data credit

Chen, D. (2015). *Online Retail*. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
