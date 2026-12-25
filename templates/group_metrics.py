"""Per-group metrics and fairness gaps computed from predictions.csv only.

Reads /data/predictions.csv (y_true, y_pred, y_prob, group, row_id) — the same
file Mode A (baseline) and Mode B (ingest_predictions) produce — so this step
never needs a trained model object. Pure deterministic Python; no randomness.

Binary targets keep the exact two-class metrics. For multi-class targets each
class is evaluated one-vs-rest and subgroup recall, precision, and FPR are
macro-averaged over the usable classes; demographic parity reports the largest
per-class selection-rate gap. Never emits NaN: undefined metrics get null plus a
warning. JSON output matches docs/03-metrics-engine.md.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

DEFAULTS = {"min_n": 30, "n_bins": 10, "n_bootstrap": 500, "random_state": 42}


def _ci_bounds(values: np.ndarray | None) -> dict[str, float] | None:
    """Return 95% percentile CI bounds {'low', 'high'} from finite samples."""
    if values is None:
        return None
    valid = values[np.isfinite(values)]
    if len(valid) < 2:
        return None
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {"low": _as_float(lo), "high": _as_float(hi)}


def _bootstrap_group_arrays(
    yt_arr: np.ndarray,
    yp_arr: np.ndarray,
    classes: list[int],
    is_multiclass: bool,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray]]:
    """Draw `n_bootstrap` resamples for one group and compute vectorized metric arrays."""
    n = len(yt_arr)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    yt_b = yt_arr[idx]
    yp_b = yp_arr[idx]
    acc_b = (yt_b == yp_b).mean(axis=1).astype(float)

    if not is_multiclass:
        tp = ((yt_b == 1) & (yp_b == 1)).sum(axis=1)
        fp = ((yt_b == 0) & (yp_b == 1)).sum(axis=1)
        fn = ((yt_b == 1) & (yp_b == 0)).sum(axis=1)
        tn = ((yt_b == 0) & (yp_b == 0)).sum(axis=1)

        rec_denom = tp + fn
        prec_denom = tp + fp
        fpr_denom = fp + tn
        rec_b = np.where(rec_denom > 0, tp / np.where(rec_denom > 0, rec_denom, 1), np.nan)
        prec_b = np.where(prec_denom > 0, tp / np.where(prec_denom > 0, prec_denom, 1), np.nan)
        fpr_b = np.where(fpr_denom > 0, fp / np.where(fpr_denom > 0, fpr_denom, 1), np.nan)
        sel_b = (yp_b == 1).mean(axis=1).astype(float)
        return {
            "accuracy": acc_b,
            "recall": rec_b,
            "precision": prec_b,
            "fpr": fpr_b,
            "selection_rate": sel_b,
        }, {}

    rec_list: list[np.ndarray] = []
    prec_list: list[np.ndarray] = []
    fpr_list: list[np.ndarray] = []
    per_class_sel_b: dict[int, np.ndarray] = {}
    for cls in classes:
        tp = ((yt_b == cls) & (yp_b == cls)).sum(axis=1)
        fp = ((yt_b != cls) & (yp_b == cls)).sum(axis=1)
        fn = ((yt_b == cls) & (yp_b != cls)).sum(axis=1)
        tn = ((yt_b != cls) & (yp_b != cls)).sum(axis=1)

        rec_d = tp + fn
        prec_d = tp + fp
        fpr_d = fp + tn
        rec_list.append(np.where(rec_d > 0, tp / np.where(rec_d > 0, rec_d, 1), np.nan))
        prec_list.append(np.where(prec_d > 0, tp / np.where(prec_d > 0, prec_d, 1), np.nan))
        fpr_list.append(np.where(fpr_d > 0, fp / np.where(fpr_d > 0, fpr_d, 1), np.nan))
        per_class_sel_b[cls] = (yp_b == cls).mean(axis=1).astype(float)

    def _nanmean_stack(arrs: list[np.ndarray]) -> np.ndarray:
        stacked = np.vstack(arrs)
        valid_counts = np.isfinite(stacked).sum(axis=0)
        sums = np.nansum(stacked, axis=0)
        return np.where(valid_counts > 0, sums / np.where(valid_counts > 0, valid_counts, 1), np.nan)

    sel_max = np.vstack(list(per_class_sel_b.values())).max(axis=0)
    return {
        "accuracy": acc_b,
        "recall": _nanmean_stack(rec_list),
        "precision": _nanmean_stack(prec_list),
        "fpr": _nanmean_stack(fpr_list),
        "selection_rate": sel_max,
    }, per_class_sel_b


def _bootstrap_gap_ci(series_by_group: dict[str, np.ndarray]) -> dict[str, float] | None:
    """Compute 95% CI for max-minus-min gap across groups from stratified bootstrap arrays."""
    if len(series_by_group) < 2:
        return None
    stacked = np.vstack(list(series_by_group.values()))
    valid_counts = np.isfinite(stacked).sum(axis=0)
    # Suppress all-NaN slice warnings by masking columns with <2 finite groups.
    usable = valid_counts >= 2
    if usable.sum() < 2:
        return None
    sub = stacked[:, usable]
    hi = np.nanmax(sub, axis=0)
    lo = np.nanmin(sub, axis=0)
    return _ci_bounds(hi - lo)


def _bootstrap_multiclass_dp_ci(
    per_class_boot: dict[str, dict[int, np.ndarray]],
    classes: list[int],
) -> dict[str, float] | None:
    """Compute 95% CI for max per-class OvR selection-rate gap across groups."""
    if len(per_class_boot) < 2:
        return None
    cls_gaps: list[np.ndarray] = []
    for cls in classes:
        arrs = [sels[cls] for sels in per_class_boot.values() if cls in sels]
        if len(arrs) < 2:
            continue
        stacked = np.vstack(arrs)
        cls_gaps.append(np.nanmax(stacked, axis=0) - np.nanmin(stacked, axis=0))
    if not cls_gaps:
        return None
    return _ci_bounds(np.vstack(cls_gaps).max(axis=0))


def _as_float(value):
    """float(value) but null-safe; never NaN/Infinity."""
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _compute_calibration(
    y_true: pd.Series,
    y_prob: pd.Series,
    n_bins: int = 10,
) -> tuple[float | None, float | None, list[dict], str | None]:
    """Compute Brier score, equal-width ECE, and non-empty calibration curve bins."""
    prob = pd.to_numeric(y_prob, errors="coerce")
    mask = prob.notna() & prob.map(lambda v: math.isfinite(float(v)))
    if not mask.any():
        return None, None, [], "calibration unavailable: no finite probabilities"

    yt = y_true[mask].astype(int).tolist()
    yp = [float(v) for v in prob[mask].tolist()]
    if any(p < 0.0 or p > 1.0 for p in yp):
        return None, None, [], "calibration unavailable: probabilities outside [0, 1]"
    if any(y not in (0, 1) for y in yt):
        return None, None, [], "calibration unavailable: non-binary target labels"

    brier = _as_float(brier_score_loss(yt, yp))

    bins: list[list[tuple[int, float]]] = [[] for _ in range(n_bins)]
    for y_val, p_val in zip(yt, yp):
        idx = min(int(p_val * n_bins), n_bins - 1)
        bins[idx].append((y_val, p_val))

    total = len(yt)
    ece_sum = 0.0
    curve: list[dict] = []
    for i, bucket in enumerate(bins):
        if not bucket:
            continue
        count = len(bucket)
        mean_pred = sum(p for _, p in bucket) / count
        frac_pos = sum(y for y, _ in bucket) / count
        ece_sum += (count / total) * abs(frac_pos - mean_pred)
        curve.append({
            "bin_lower": _as_float(i / n_bins),
            "bin_upper": _as_float((i + 1) / n_bins),
            "count": count,
            "mean_predicted": _as_float(mean_pred),
            "fraction_positive": _as_float(frac_pos),
        })

    return brier, _as_float(ece_sum), curve, None


def compute_group_metrics(
    preds: pd.DataFrame,
    min_n: int = 30,
    n_bins: int = 10,
    n_bootstrap: int = 500,
    random_state: int = 42,
) -> dict:
    """Compute overall + per-group metrics and three fairness gaps.

    `preds` must have columns: y_true, y_pred, group, row_id and optionally
    y_prob. Binary targets encode the positive class as 1; multi-class targets
    use contiguous integer class labels.
    """
    warnings: list[str] = []
    for col in ("y_true", "y_pred", "group"):
        if col not in preds.columns:
            raise ValueError(
                f"predictions.csv missing required column {col!r}; "
                "expected y_true, y_pred, y_prob, group, row_id"
            )

    y_true = preds["y_true"].astype(int)
    y_pred = preds["y_pred"].astype(int)

    overall_acc = float((y_true == y_pred).mean())

    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    is_multiclass = len(classes) > 2
    has_y_prob = "y_prob" in preds.columns and preds["y_prob"].notna().any()

    auroc = None
    if has_y_prob:
        prob = preds["y_prob"].astype(float)
        mask = prob.notna()
        n_present = len(pd.unique(y_true[mask]))
        if mask.sum() >= 2 and n_present == 2:
            try:
                auroc = float(roc_auc_score(y_true[mask], prob[mask]))
            except ValueError as exc:
                warnings.append(f"auroc unavailable: {exc}")
        elif n_present > 2:
            warnings.append(
                "auroc unavailable: multi-class predictions.csv does not carry "
                "per-class probabilities"
            )
        else:
            warnings.append("auroc unavailable: too few rows with valid probabilities")

    overall_brier = None
    overall_ece = None
    if has_y_prob and not is_multiclass:
        overall_brier, overall_ece, _, cal_warn = _compute_calibration(
            y_true, preds["y_prob"], n_bins=n_bins
        )
        if cal_warn:
            warnings.append(f"overall {cal_warn}")

    overall = {
        "accuracy": _as_float(overall_acc),
        "auroc": auroc,
        "brier_score": overall_brier,
        "ece": overall_ece,
        "calibration_disparity": None,
        "ci_level": 0.95 if n_bootstrap > 0 else None,
    }

    if is_multiclass:
        warnings.append(
            "multiclass target: per-group recall, precision, and fpr are "
            "one-vs-rest macro averages; demographic parity uses the largest "
            "per-class selection-rate gap"
        )

    groups: dict[str, dict] = {}
    per_class_sel: dict[str, dict[int, float]] = {}
    rng = np.random.default_rng(random_state) if n_bootstrap > 0 else None
    boot_by_group: dict[str, dict[str, np.ndarray]] = {}
    per_class_boot: dict[str, dict[int, np.ndarray]] = {}
    for group, df in preds.groupby("group", sort=True):
        g = str(group)
        n = int(len(df))
        yt = df["y_true"].astype(int)
        yp = df["y_pred"].astype(int)

        if not is_multiclass:
            tp = int(((yt == 1) & (yp == 1)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            tn = int(((yt == 0) & (yp == 0)).sum())

            accuracy = _as_float((tp + tn) / n) if n else None
            recall = _as_float(tp / (tp + fn)) if (tp + fn) else None
            precision = _as_float(tp / (tp + fp)) if (tp + fp) else None
            fpr = _as_float(fp / (fp + tn)) if (fp + tn) else None
            selection_rate = _as_float((tp + fp) / n) if n else None

            if n < min_n:
                warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
            if recall is None:
                warnings.append(f"group {g!r} has no positives; recall is null")
            if fpr is None:
                warnings.append(f"group {g!r} has no negatives; fpr is null")
        else:
            accuracy = _as_float((yt == yp).mean()) if n else None
            recalls: list[float] = []
            precisions: list[float] = []
            fprs: list[float] = []
            sels: dict[int, float] = {}
            for cls in classes:
                tp = int(((yt == cls) & (yp == cls)).sum())
                fp = int(((yt != cls) & (yp == cls)).sum())
                fn = int(((yt == cls) & (yp != cls)).sum())
                tn = int(((yt != cls) & (yp != cls)).sum())
                if (tp + fn) > 0:
                    recalls.append(tp / (tp + fn))
                if (tp + fp) > 0:
                    precisions.append(tp / (tp + fp))
                if (fp + tn) > 0:
                    fprs.append(fp / (fp + tn))
                if n > 0:
                    sels[cls] = (tp + fp) / n

            recall = _as_float(sum(recalls) / len(recalls)) if recalls else None
            precision = _as_float(sum(precisions) / len(precisions)) if precisions else None
            fpr = _as_float(sum(fprs) / len(fprs)) if fprs else None
            selection_rate = _as_float(max(sels.values())) if sels else None
            per_class_sel[g] = sels

            if n < min_n:
                warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
            if recall is None:
                warnings.append(f"group {g!r} has no positives; recall is null")
            if fpr is None:
                warnings.append(f"group {g!r} has no negatives; fpr is null")

        brier_score = None
        ece = None
        calibration_curve: list[dict] = []
        if has_y_prob and not is_multiclass:
            brier_score, ece, calibration_curve, g_cal_warn = _compute_calibration(
                yt, df["y_prob"], n_bins=n_bins
            )
            if g_cal_warn:
                warnings.append(f"group {g!r} {g_cal_warn}")

        boot_metrics: dict[str, np.ndarray] = {}
        if rng is not None and n > 0:
            boot_metrics, g_cls_boot = _bootstrap_group_arrays(
                yt.to_numpy(dtype=int),
                yp.to_numpy(dtype=int),
                classes,
                is_multiclass,
                n_bootstrap,
                rng,
            )
            boot_by_group[g] = boot_metrics
            if g_cls_boot:
                per_class_boot[g] = g_cls_boot

        groups[g] = {
            "n": n,
            "accuracy": accuracy,
            "accuracy_ci": _ci_bounds(boot_metrics.get("accuracy")),
            "recall": recall,
            "recall_ci": _ci_bounds(boot_metrics.get("recall")),
            "precision": precision,
            "precision_ci": _ci_bounds(boot_metrics.get("precision")),
            "fpr": fpr,
            "fpr_ci": _ci_bounds(boot_metrics.get("fpr")),
            "selection_rate": selection_rate,
            "selection_rate_ci": _ci_bounds(boot_metrics.get("selection_rate")),
            "brier_score": brier_score,
            "ece": ece,
            "calibration_curve": calibration_curve,
        }

    # Direction of "worse": for selection rate and recall, higher is better, so
    # worse = min side. For FPR, higher is worse, so worse = max side.
    _worse_is_higher = {"demographic_parity": False, "equal_opportunity": False, "fpr_difference": True}

    def _gap(key: str, label: str, worse_is_higher: bool) -> dict:
        vals = {g: m[key] for g, m in groups.items() if m[key] is not None}
        group_values = [
            {"group": group, "value": _as_float(value)}
            for group, value in sorted(
                vals.items(),
                key=lambda item: (
                    -item[1] if worse_is_higher else item[1],
                    item[0],
                ),
            )
        ]

        if len(vals) < 2:
            warnings.append(f"{label}: not computed ({len(vals)} usable group(s))")
            return {
                "gap": None,
                "gap_ci": None,
                "worse_group": None,
                "better_group": None,
                "group_values": group_values,
            }

        higher = max(vals, key=vals.get)
        lower = min(vals, key=vals.get)
        if worse_is_higher:
            worse, better = higher, lower
        else:
            worse, better = lower, higher
        gap = vals[higher] - vals[lower]
        gap_ci = (
            _bootstrap_gap_ci({g: boot_by_group[g][key] for g in vals if g in boot_by_group})
            if rng is not None
            else None
        )
        return {
            "gap": _as_float(gap),
            "gap_ci": gap_ci,
            "worse_group": worse,
            "better_group": better,
            "group_values": group_values,
        }

    if not is_multiclass:
        dp_gap = _gap("selection_rate", "demographic parity (selection rate)",
                      _worse_is_higher["demographic_parity"])
    else:
        # Worst-case one-vs-rest selection-rate disparity across all classes.
        if len(per_class_sel) < 2:
            warnings.append(
                f"demographic parity (selection rate): not computed ({len(per_class_sel)} usable group(s))"
            )
            dp_gap = {"gap": None, "gap_ci": None, "worse_group": None, "better_group": None,
                      "group_values": []}
        else:
            best_dp: tuple[float, str, str, dict[str, float]] | None = None
            for cls in classes:
                vals = {g: sels[cls] for g, sels in per_class_sel.items() if cls in sels}
                if len(vals) < 2:
                    continue
                higher = max(vals, key=vals.get)
                lower = min(vals, key=vals.get)
                g_val = vals[higher] - vals[lower]
                if best_dp is None or g_val > best_dp[0]:
                    best_dp = (g_val, lower, higher, vals)
            if best_dp is None:
                dp_gap = {"gap": None, "gap_ci": None, "worse_group": None, "better_group": None,
                          "group_values": []}
            else:
                g_val, lower, higher, vals = best_dp
                group_values = [
                    {"group": group, "value": _as_float(value)}
                    for group, value in sorted(
                        vals.items(),
                        key=lambda item: (item[1], item[0]),
                    )
                ]
                dp_gap = {
                    "gap": _as_float(g_val),
                    "gap_ci": (
                        _bootstrap_multiclass_dp_ci(per_class_boot, classes)
                        if rng is not None
                        else None
                    ),
                    "worse_group": lower,
                    "better_group": higher,
                    "group_values": group_values,
                }

    gaps = {
        "demographic_parity": dp_gap,
        "equal_opportunity": _gap("recall", "equal opportunity (recall)",
                                  _worse_is_higher["equal_opportunity"]),
        "fpr_difference": _gap("fpr", "false-positive rate",
                               _worse_is_higher["fpr_difference"]),
    }

    brier_vals = {g: m["brier_score"] for g, m in groups.items() if m["brier_score"] is not None}
    ece_vals = {g: m["ece"] for g, m in groups.items() if m["ece"] is not None}
    if len(brier_vals) >= 2 or len(ece_vals) >= 2:
        disp: dict[str, float | str | None] = {
            "brier_score_gap": None,
            "worse_brier_group": None,
            "better_brier_group": None,
            "ece_gap": None,
            "worse_ece_group": None,
            "better_ece_group": None,
        }
        if len(brier_vals) >= 2:
            wb = max(brier_vals, key=brier_vals.get)
            bb = min(brier_vals, key=brier_vals.get)
            disp["brier_score_gap"] = _as_float(brier_vals[wb] - brier_vals[bb])
            disp["worse_brier_group"] = wb
            disp["better_brier_group"] = bb
        if len(ece_vals) >= 2:
            we = max(ece_vals, key=ece_vals.get)
            be = min(ece_vals, key=ece_vals.get)
            disp["ece_gap"] = _as_float(ece_vals[we] - ece_vals[be])
            disp["worse_ece_group"] = we
            disp["better_ece_group"] = be
        overall["calibration_disparity"] = disp

    return {"overall": overall, "groups": groups, "gaps": gaps, "warnings": warnings}


def _load_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def main() -> None:
    config = _load_json("/data/config.json") or {}
    min_n = int(config.get("min_n", DEFAULTS["min_n"]) or DEFAULTS["min_n"])
    n_bins = int(config.get("calibration_bins", DEFAULTS["n_bins"]) or DEFAULTS["n_bins"])
    n_bins = max(2, min(n_bins, 50))
    raw_boot = config.get("n_bootstrap", DEFAULTS["n_bootstrap"])
    n_bootstrap = DEFAULTS["n_bootstrap"] if raw_boot is None else max(0, int(raw_boot))
    raw_seed = config.get("random_state", DEFAULTS["random_state"])
    random_state = DEFAULTS["random_state"] if raw_seed is None else int(raw_seed)

    preds = pd.read_csv("/data/predictions.csv")
    metrics = compute_group_metrics(
        preds, min_n=min_n, n_bins=n_bins,
        n_bootstrap=n_bootstrap, random_state=random_state,
    )

    # Model name is a label only: from model_metrics.json (Mode A) if present.
    model = "predictions"
    mm = _load_json("/data/model_metrics.json") or {}
    if isinstance(mm.get("best_model"), str) and mm["best_model"]:
        model = mm["best_model"]

    out = {"model": model, "overall": metrics["overall"], "groups": metrics["groups"],
           "gaps": metrics["gaps"], "warnings": metrics["warnings"]}
    with open("/outputs/group_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    n_groups = len(metrics["groups"])
    eq = metrics["gaps"]["equal_opportunity"]["gap"]
    print(f"group_metrics: {n_groups} groups, equal_opportunity gap={eq}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)