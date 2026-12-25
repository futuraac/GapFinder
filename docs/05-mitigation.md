# 05 - Mitigation and Before/After (Day 5, Sep 26)

**Goal:** Apply one mitigation, re-measure everything, and present honest before/after evidence. This is the proof of impact.

## Method: Reweighting

Assign each training sample a weight so that group and outcome become statistically independent in the weighted data:

```
w(g, y) = P(g) * P(y) / P(g, y)
```

Retrain the same model with `sample_weight=w`, then evaluate on the **same untouched test set**.

## Tasks

- [ ] **5.1 Compute weights**
  - From training data only (never the test set).
  - Guard against empty group-outcome cells (skip and warn).
- [ ] **5.2 Retrain**
  - Same model type and hyperparameters, seed fixed, add `sample_weight`.
- [ ] **5.3 Re-evaluate**
  - Recompute overall metrics, per-group metrics, and all three gaps using the same code as Stage 4.
- [ ] **5.4 Before/after table**

```json
{
  "method": "reweighting",
  "before": {"accuracy": 0.0, "auroc": 0.0, "equal_opportunity": 0.0, "demographic_parity": 0.0, "fpr_difference": 0.0},
  "after":  {"accuracy": 0.0, "auroc": 0.0, "equal_opportunity": 0.0, "demographic_parity": 0.0, "fpr_difference": 0.0},
  "delta":  {"accuracy": 0.0, "auroc": 0.0, "equal_opportunity": 0.0, "demographic_parity": 0.0, "fpr_difference": 0.0},
  "verdict": "improved | mixed | no_improvement"
}
```

- [ ] **5.5 Verdict rule (deterministic)**
  - `improved`: target gap shrinks by at least 20% and accuracy drops by less than 3 points.
  - `mixed`: gap shrinks but accuracy cost is larger, or another gap worsens.
  - `no_improvement`: otherwise.
- [ ] **5.6 Trade-off statement**
  - Always report the accuracy cost and any gap that got worse.
- [ ] **5.7 Repeat-run check**
  - Run with 3 different seeds and report the range so you do not present a lucky result.

## Honesty Rules

- If reweighting does not help, say so. A truthful "no improvement" is better than a manufactured win.
- Never tune on the test set.
- State that one mitigation on one dataset is not a general guarantee.

## Done When

`mitigation_results.json` exists with before/after/delta and a verdict, verified for at least one dataset where the gap measurably changes.

## Fallback

If reweighting is unstable, switch to per-group threshold adjustment (choose thresholds on a validation split to equalize TPR) and document the switch.

When probability scores are available, **Reject Option Classification (ROC)**
is an alternative post-processing mitigation in `templates/threshold_mitigate.py`
(enable with `config.mitigation = "reject_option_classification"`). It selects
an uncertainty band margin around the decision boundary `0.5` on a held-out
validation split (never the final evaluation rows), scales the band per group
by validation calibration error, moves uncertain predictions to the favorable
label, and reports the same before/after gaps, accuracy cost, and deterministic
verdict plus a nested `roc` object.
