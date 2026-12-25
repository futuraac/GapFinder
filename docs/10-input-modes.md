# 10 - Input Modes: Train For Me vs Bring Your Own Predictions

GapFinder supports two ways to audit. Both use the same metrics engine and report.

## Mode A: Train for me (default)

**Upload:** CSV with features, a binary target column, and a sensitive column.
**What happens:** the agent trains logistic regression and gradient boosting, then audits the better one.
**Use case:** a team exploring a new dataset before building a model, and the demo path.

## Mode B: Bring your own predictions

**Upload:** CSV with a binary target column (`y_true`), a prediction column (`y_pred`), a sensitive column, and optionally a score column (`y_score`, a probability between 0 and 1).
**What happens:** the agent audits the predictions you supply. It never sees or runs your model.
**Use case:** a team that already has a deployed or trained model and wants a subgroup audit before release. This is the more realistic real-world path.

### Required and optional columns

| Column | Mode A | Mode B |
|---|---|---|
| Target (true label) | required | required |
| Sensitive attribute | required | required |
| Feature columns | required | optional (needed only for the proxy check) |
| Prediction column | not used | **required** (0/1 or two string labels) |
| Score column | not used | optional (enables threshold adjustment and AUROC) |

### What each mode can do

| Capability | Mode A | Mode B without scores | Mode B with scores |
|---|---|---|---|
| Per-group metrics and gaps | yes | yes | yes |
| Gap flagging | yes | yes | yes |
| AUROC | yes | no | yes |
| SHAP explanations | yes | no (model not available) | no |
| Proxy check on uploaded features | yes | yes, if features included | yes, if features included |
| Reweighting mitigation | yes | no (cannot retrain) | no |
| Threshold-adjustment mitigation | optional | no | **yes** |

The report states plainly which analyses were skipped and why. A skipped analysis is never faked.

## Pipeline differences

```
Mode A:  profile -> plan -> baseline -> group_metrics -> explain -> flag -> mitigate -> report
Mode B:  profile -> plan -> ingest_predictions -> group_metrics -> flag -> [threshold_mitigate if scores] -> report
```

The `ingest_predictions` step replaces `baseline`. It validates the columns, encodes labels, and writes `predictions.csv` in the same format the baseline step produces (`y_true`, `y_pred`, `y_prob`, `group`, `row_id`). Every later step reads that file, so the metrics engine needs no changes.

## Validation rules for Mode B

1. Prediction column must be binary (0/1, or exactly two distinct labels). Otherwise reject with a clear message.
2. Target and prediction must use the same label set. If labels are strings, ask the user to state which is the positive class.
3. Score column, if given, must be numeric in [0, 1]. Otherwise reject or offer to ignore it.
4. No missing values in target, prediction, or sensitive columns. Drop rows with missing values only after telling the user how many.
5. Same group-size rule: warn under 30 per group.
6. Warn if predictions are constant (all 0 or all 1), since metrics would be degenerate.

## Threshold adjustment (Mode B with scores)

Choose a separate decision threshold per group on a **validation split** (a seeded 30% of the uploaded rows) to equalize true-positive rate. Report results on the remaining 70% only. Never tune and evaluate on the same rows.

Caveat to state in the report: applying different thresholds per group can raise legal or policy concerns in some domains. Present it as a diagnostic, not a recommendation to deploy.

## Reject Option Classification (optional, Mode B with scores)

Set `config.mitigation = "reject_option_classification"` to run post-processing
Reject Option Classification instead of per-group thresholds in
`templates/threshold_mitigate.py`. ROC fits an uncertainty band around the
decision boundary `0.5` on the held-out validation split (never the evaluation
rows): each group's band is scaled by its validation calibration error, and
predictions inside the band are moved to the favorable label (`1`). The output
keeps the same `mitigation_results.json` contract (`before`, `after`, `delta`,
`seed_range`, `accuracy_cost`, `verdict`, `warnings`) with
`method = "reject_option_classification"` and a nested `roc` object
(`margin`, `thresholds`, `objective`, `reliability`).

## Honest limitations of Mode B

- Cannot show why the model behaves this way (no SHAP).
- Cannot retrain, so reweighting is unavailable.
- Trusts that the uploaded predictions came from the real model on data it did not train on. If predictions come from training rows, gaps are understated. Ask the user to confirm they are held-out predictions, and say so in the report.

## Privacy

In Mode B the user uploads predictions plus a sensitive attribute. Same rules as Mode A: only schema and summaries reach the language models, and files are deleted after the run.

## End-to-End Walkthrough (`data/mode_b_example.csv`)

[`data/mode_b_example.csv`](../data/mode_b_example.csv) is a 240-row synthetic Mode B dataset (`y_true`, `pred`, `score`, `group`) with a planted recall disparity on group `B`.

Run the audit offline in `SANDBOX_MODE=local`:

```bash
# Linux / macOS
export SANDBOX_MODE=local
python scripts/run_audit.py data/mode_b_example.csv \
    --mode predictions --target y_true --sensitive group \
    --pred pred --score score --run-id mode_b_demo

# Windows PowerShell
$env:SANDBOX_MODE="local"
python scripts/run_audit.py data/mode_b_example.csv `
    --mode predictions --target y_true --sensitive group `
    --pred pred --score score --run-id mode_b_demo
```

Inspect `outputs/mode_b_demo/report.md`:

- **Subgroup Results:** Overall accuracy **87.1%** (AUROC **94.3%**); Group `A` (`n = 120`) recall **100.0%** vs. Group `B` (`n = 120`) recall **52.6%** → **equal-opportunity gap `0.474` (HIGH)** and **demographic-parity gap `0.292` (HIGH)**.
- **Mitigation (`threshold_adjustment`):** Shrinks equal-opportunity gap `0.357 → 0.019` on the untouched 70% evaluation split, while `fpr_difference` widens `0.043 → 0.304` (verdict: `mixed`).
- **Scope of this audit:** Explicitly notes that SHAP explanation and reweighting mitigation were skipped because the model itself was not available for inspection.
