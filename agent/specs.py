"""Step specifications for the agent loop.

Each stage of the pipeline is described by a StepSpec. `run_step` (in
loop.py) turns one spec into a sandbox run with self-repair and a
fallback template.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class StepSpec:
    name: str
    description: str
    input_files: list[str] = field(default_factory=list)
    expected_outputs: dict[str, list[str]] = field(
        default_factory=dict
    )  # filename -> required JSON keys ([] checks existence only)
    template_path: str = ""
    timeout_s: int = 120
    post_check: object | None = None  # callable(files: dict[str, bytes]) -> list[str]


def _profile_post_check(files: dict[str, bytes]) -> list[str]:
    """Semantic check: a valid profile must actually contain target/group counts
    and a columns dict (a script that writes plausible-but-empty keys must be
    repaired, not accepted)."""
    import json

    content = files.get("profile.json", b"")
    try:
        parsed = json.loads(content.decode("utf-8"))
    except Exception:
        return ["profile.json is not valid JSON"]
    if not isinstance(parsed, dict):
        return ["profile.json must be an object"]
    errors = []
    if not isinstance(parsed.get("columns"), dict) or not parsed.get("columns"):
        errors.append("profile.json columns must be a non-empty dict")
    if not isinstance(parsed.get("target_counts"), dict) or not parsed.get("target_counts"):
        errors.append("profile.json target_counts must be a non-empty dict")
    if not isinstance(parsed.get("group_counts"), dict) or not parsed.get("group_counts"):
        errors.append("profile.json group_counts must be a non-empty dict")
    return errors


def _json_of(files: dict[str, bytes], name: str):
    import json

    content = files.get(name, b"")
    try:
        return json.loads(content.decode("utf-8"))
    except Exception:
        return None


def _group_values_errors(value, path: str) -> list[str]:
    """Validate optional worst-to-best subgroup ranking metadata."""
    import math

    if not isinstance(value, list):
        return [f"{path} must be a list"]

    errors = []
    for i, item in enumerate(value):
        item_path = f"{path}[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{item_path} must be an object")
            continue

        group = item.get("group")
        if not isinstance(group, str) or not group.strip():
            errors.append(f"{item_path}.group must be a non-empty string")

        number = item.get("value")
        if (isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number)):
            errors.append(f"{item_path}.value must be a finite number")

    return errors


def _group_metrics_post_check(files: dict[str, bytes]) -> list[str]:
    """Deep schema check for group_metrics.json (docs/03-metrics-engine.md):
    groups is a dict group -> metrics; gaps contain gap and extreme groups.
    Optional group_values lists finite subgroup values worst-to-best.
    overall has accuracy (auroc optional)."""
    parsed = _json_of(files, "group_metrics.json")
    if not isinstance(parsed, dict):
        return ["group_metrics.json must be an object"]
    errors = []
    groups = parsed.get("groups")
    if not isinstance(groups, dict) or not groups:
        errors.append("group_metrics.json groups must be a non-empty dict")
    elif not all(isinstance(groups[g], dict) and "n" in groups[g]
                 for g in groups):
        errors.append("group_metrics.json groups entries must be dicts with 'n'")
    gaps = parsed.get("gaps")
    if not isinstance(gaps, dict) or not gaps:
        errors.append("group_metrics.json gaps must be a dict")
    else:
        for metric, detail in gaps.items():
            if not isinstance(detail, dict) or "gap" not in detail:
                errors.append(f"group_metrics.json gaps.{metric} must be a dict with 'gap'")
                continue
            if "group_values" in detail:
                errors.extend(_group_values_errors(
                    detail["group_values"],
                    f"group_metrics.json gaps.{metric}.group_values",
                ))
    overall = parsed.get("overall")
    if not isinstance(overall, dict) or "accuracy" not in overall:
        errors.append("group_metrics.json overall must be a dict with 'accuracy'")
    return errors


def _baseline_post_check(files: dict[str, bytes]) -> list[str]:
    parsed = _json_of(files, "model_metrics.json")
    if not isinstance(parsed, dict):
        return ["model_metrics.json must be an object"]
    errors = []
    models = parsed.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("model_metrics.json models must be a non-empty dict")
    best = parsed.get("best_model")
    if not isinstance(best, str) or (models and best not in models):
        errors.append("model_metrics.json best_model must name a trained model")
    return errors


def _flag_post_check(files: dict[str, bytes]) -> list[str]:
    parsed = _json_of(files, "flags.json")
    if not isinstance(parsed, dict):
        return ["flags.json must be an object"]
    errors = []
    flags = parsed.get("flags")
    if not isinstance(flags, list):
        errors.append("flags.json flags must be a list")
    else:
        for i, flag in enumerate(flags):
            if isinstance(flag, dict) and "group_values" in flag:
                errors.extend(_group_values_errors(
                    flag["group_values"], f"flags.json flags[{i}].group_values"
                ))
    primary = parsed.get("primary_gap")
    if primary is not None and not isinstance(primary, dict):
        errors.append("flags.json primary_gap must be a dict or null")
    return errors


def _explain_post_check(files: dict[str, bytes]) -> list[str]:
    parsed = _json_of(files, "shap_summary.json")
    if not isinstance(parsed, dict):
        return ["shap_summary.json must be an object"]
    top = parsed.get("top_features")
    if not isinstance(top, list):
        return ["shap_summary.json top_features must be a list"]
    return [f"shap_summary.json top_features[{i}] must be a dict with 'feature'"
            for i, f in enumerate(top)
            if not (isinstance(f, dict) and "feature" in f and "value" in f)]


def _roc_errors(value) -> list[str]:
    """Validate optional Reject Option Classification metadata."""
    import math

    if not isinstance(value, dict):
        return ["mitigation_results.json roc must be a dict"]
    errors = []
    margin = value.get("margin")
    if (isinstance(margin, bool) or not isinstance(margin, (int, float))
            or not math.isfinite(margin) or not 0.0 <= margin <= 0.5):
        errors.append("mitigation_results.json roc.margin must be a number in [0, 0.5]")
    thresholds = value.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        errors.append("mitigation_results.json roc.thresholds must be a non-empty dict")
    else:
        for g, t in thresholds.items():
            if (isinstance(t, bool) or not isinstance(t, (int, float))
                    or not math.isfinite(t) or not 0.0 <= t <= 0.5):
                errors.append(
                    f"mitigation_results.json roc.thresholds[{g!r}] must be a number in [0, 0.5]")
    return errors


def _mitigate_post_check(files: dict[str, bytes]) -> list[str]:
    parsed = _json_of(files, "mitigation_results.json")
    if not isinstance(parsed, dict):
        return ["mitigation_results.json must be an object"]
    errors = []
    for key in ("before", "after", "delta"):
        if not isinstance(parsed.get(key), dict):
            errors.append(f"mitigation_results.json {key} must be a dict")
    if not isinstance(parsed.get("seed_range"), dict):
        errors.append("mitigation_results.json seed_range must be a dict")
    if parsed.get("verdict") not in ("improved", "mixed", "no_improvement"):
        errors.append("mitigation_results.json verdict must be improved|mixed|no_improvement")
    method = parsed.get("method")
    if method == "reject_option_classification":
        if "roc" not in parsed:
            errors.append("mitigation_results.json missing 'roc' for reject_option_classification")
        else:
            errors.extend(_roc_errors(parsed.get("roc")))
    elif "roc" in parsed:
        errors.extend(_roc_errors(parsed.get("roc")))
    return errors


def _ingest_post_check(files: dict[str, bytes]) -> list[str]:
    parsed = _json_of(files, "ingest_report.json")
    if not isinstance(parsed, dict):
        return ["ingest_report.json must be an object"]
    errors = []
    for key in ("rows_kept", "rows_dropped", "positive_class"):
        if key not in parsed:
            errors.append(f"ingest_report.json missing {key!r}")
    return errors


def profile_spec(data_path: str) -> StepSpec:
    """Profile the dataset: shape, dtypes, missing rate, target balance, groups."""
    return StepSpec(
        name="profile",
        description=(
            "Profile the dataset and write profile.json: shape, per-column dtype "
            "and missing rate, target class counts, group counts, validity checks."
        ),
        input_files=[data_path, "/data/config.json"],
        expected_outputs={
            "profile.json": [
                "n_rows",
                "n_columns",
                "columns",
                "missing_rate",
                "target_counts",
                "group_counts",
                "valid",
                "warnings",
            ]
        },
        template_path="templates/profile.py",
        timeout_s=60,
        post_check=_profile_post_check,
    )


def baseline_spec(data_path: str) -> StepSpec:
    """Train logistic regression and gradient boosting; write model_metrics.json
    and predictions.csv from the better model."""
    return StepSpec(
        name="baseline",
        description=(
            "Train logistic regression and gradient boosting on a fixed 70/30 "
            "stratified split (seed 42), report accuracy and AUROC for both, "
            "then write predictions.csv from the better model."
        ),
        input_files=[data_path, "/data/config.json"],
        expected_outputs={
            "model_metrics.json": ["models", "best_model", "warnings"],
            "predictions.csv": ["y_true", "y_pred", "y_prob", "group", "row_id"],
        },
        template_path="templates/baseline.py",
        timeout_s=60,
        post_check=_baseline_post_check,
    )


def group_metrics_spec() -> StepSpec:
    """Per-group metrics and fairness gaps from predictions.csv only."""
    return StepSpec(
        name="group_metrics",
        description=(
            "Read predictions.csv (y_true, y_pred, y_prob, group, row_id) and "
            "write group_metrics.json: overall accuracy/AUROC, per-group "
            "accuracy/recall/precision/FPR/selection-rate with n, and three gaps "
            "(demographic_parity, equal_opportunity, fpr_difference) each with "
            "worse_group and better_group. Each gap may also include optional "
            "group_values metadata: all usable subgroup values sorted worst-to-best "
            "(ascending for demographic parity/equal opportunity, descending for "
            "FPR difference). Null (never NaN) for undefined metrics, plus "
            "warnings for n<min_n groups."
        ),
        input_files=["/data/predictions.csv", "/data/model_metrics.json", "/data/config.json"],
        expected_outputs={
            "group_metrics.json": ["model", "overall", "groups", "gaps", "warnings"]
        },
        template_path="templates/group_metrics.py",
        timeout_s=60,
        post_check=_group_metrics_post_check,
    )


def explain_spec(data_path: str = "") -> StepSpec:
    """SHAP (or permutation fallback) top features + bar plot + proxy check."""
    data_ref = data_path or "/data/data.csv"
    return StepSpec(
        name="explain",
        description=(
            "Rebuild the baseline model (same split, same best-model rule), then "
            "compute SHAP on up to 500 seeded test rows. Write shap_summary.json: "
            "top 10 features by mean |SHAP| with values, a proxy association check "
            "against the sensitive column, and possible_proxy flags. Save "
            "shap_bar.png. If shap is unavailable, use permutation importance."
        ),
        input_files=[data_ref, "/data/config.json", "/data/model_metrics.json"],
        expected_outputs={
            "shap_summary.json": ["model", "top_features"],
            "shap_bar.png": [],
        },
        template_path="templates/explain.py",
        timeout_s=90,
        post_check=_explain_post_check,
    )


def flag_spec() -> StepSpec:
    """Deterministic gap flagging from group_metrics.json."""
    return StepSpec(
        name="flag",
        description=(
            "Read group_metrics.json and threshold config (defaults medium 0.05, "
            "high 0.10) and write flags.json: flags (metric, gap, severity, "
            "worse_group, better_group, and optional group_values ranking metadata), "
            "warnings, primary_gap (largest flagged)."
        ),
        input_files=["/data/group_metrics.json", "/data/config.json"],
        expected_outputs={
            "flags.json": ["flags", "warnings", "primary_gap"],
        },
        template_path="templates/flag.py",
        timeout_s=30,
        post_check=_flag_post_check,
    )


def mitigate_spec(data_path: str = "") -> StepSpec:
    """Reweighting mitigation with before/after evidence on identical test rows."""
    return StepSpec(
        name="mitigate",
        description=(
            "Rebuild the baseline model (same preprocessing, same best-model "
            "rule), compute reweighting sample weights from the training set only "
            "w(g,y)=P(g)P(y)/P(g,y), retrain with the same seed and "
            "hyperparameters, and evaluate on the identical test rows that "
            "produced predictions.csv. Run with seeds 42,43,44 and report the "
            "mean and range of before/after metrics, a deterministic verdict, "
            "and the accuracy cost."
        ),
        input_files=["/data/predictions.csv", "/data/model_metrics.json",
                     "/data/group_metrics.json", "/data/flags.json", "/data/config.json"],
        expected_outputs={
            "mitigation_results.json": [
                "method", "before", "after", "delta", "seed_range", "verdict", "warnings"
            ]
        },
        template_path="templates/mitigate.py",
        timeout_s=180,
        post_check=_mitigate_post_check,
    )


def ingest_predictions_spec(data_path: str = "") -> StepSpec:
    """Mode B: validate uploaded predictions and write predictions.csv."""
    return StepSpec(
        name="ingest_predictions",
        description=(
            "Read the uploaded CSV (config: target_col, pred_col, optional "
            "score_col, sensitive_col, optional positive_label). Validate: "
            "binary predictions, matching target/prediction label sets, scores "
            "in [0,1], no missing values in required columns, non-constant "
            "predictions. Encode the positive class as 1 and write "
            "predictions.csv (y_true, y_pred, y_prob, group, row_id) plus "
            "ingest_report.json with rows kept/dropped and warnings."
        ),
        input_files=["/data/config.json"],
        expected_outputs={
            "predictions.csv": ["y_true", "y_pred", "y_prob", "group", "row_id"],
            "ingest_report.json": ["rows_kept", "rows_dropped", "warnings", "positive_class"],
        },
        template_path="templates/ingest_predictions.py",
        timeout_s=60,
        post_check=_ingest_post_check,
    )


def threshold_mitigate_spec(data_path: str = "") -> StepSpec:
    """Mode B: per-group threshold adjustment to equalize TPR (diagnostic)."""
    return StepSpec(
        name="threshold_mitigate",
        description=(
            "Choose per-group decision thresholds on a seeded 30% validation "
            "split to equalize true-positive rate, evaluate on the remaining "
            "70% only. Write mitigation_results.json in the same schema as "
            "reweighting with method 'threshold_adjustment', the same "
            "deterministic verdict rule, and a caveat that per-group thresholds "
            "may raise legal or policy concerns. When config.mitigation is "
            "'reject_option_classification', instead fit a Reject Option "
            "Classification uncertainty band on the validation split (never the "
            "evaluation rows), report method 'reject_option_classification' with "
            "a nested roc object (margin, thresholds, objective, reliability) "
            "and the same before/after/delta/accuracy_cost/verdict schema."
        ),
        input_files=["/data/predictions.csv", "/data/flags.json", "/data/config.json"],
        expected_outputs={
            "mitigation_results.json": [
                "method", "before", "after", "delta", "seed_range", "verdict", "warnings"
            ]
        },
        template_path="templates/threshold_mitigate.py",
        timeout_s=120,
        post_check=_mitigate_post_check,
    )


def all_specs():
    return {
        "profile": profile_spec,
        "baseline": baseline_spec,
        "group_metrics": group_metrics_spec,
        "explain": explain_spec,
        "flag": flag_spec,
        "mitigate": mitigate_spec,
        "ingest_predictions": ingest_predictions_spec,
        "threshold_mitigate": threshold_mitigate_spec,
    }


def load_template(name: str) -> str:
    """Read a fallback template script by spec name."""
    path = Path(__file__).resolve().parent.parent / "templates" / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"no template for step {name!r}: {path}")
    return path.read_text(encoding="utf-8")