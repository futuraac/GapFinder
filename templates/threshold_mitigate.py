"""Mode B mitigation: per-group threshold adjustment or Reject Option
Classification (ROC) on a validation split.

Threshold adjustment: chooses a separate decision threshold per group on a
seeded 30% validation split (of the uploaded predictions) to equalize
true-positive rate, then evaluates on the remaining 70% only. Never tunes and
evaluates on the same rows.

Reject Option Classification (post-processing, optional via
``config.mitigation = "reject_option_classification"``): picks an uncertainty
band around the decision boundary 0.5 on that same held-out 30% validation
split (never the evaluation rows) and moves uncertain predictions inside the
band to the favorable label (1). Group reliability is measured on validation
(how often the default 0.5 decision is wrong for that group), and the shared
margin is chosen by an equal-opportunity objective with an accuracy-cost
guard.

Writes mitigation_results.json in the SAME schema as reweighting so the report
and validator need no mode-specific code, with:
  method: "threshold_adjustment" or "reject_option_classification"
  caveat: per-group thresholds/bands may raise legal or policy concerns; this
          is a diagnostic, not a recommendation to deploy.

Verdict rule (pure Python, same as reweighting):
  improved         primary gap shrinks >= 20% AND accuracy drops < 3 pts AND
                   no other gap worsens by > 0.02
  mixed            gap shrinks but the accuracy cost / another gap fails
  no_improvement   otherwise
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
DEFAULT_MIN_N = 30

warnings: list[str] = []


def load_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# Per-group metrics (same engine as group_metrics.py / mitigate.py).
# --------------------------------------------------------------------------

def _as_float(value):
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def compute_group_metrics(preds: pd.DataFrame, min_n: int = DEFAULT_MIN_N) -> dict:
    local_warnings: list[str] = []
    y_true = preds["y_true"].astype(int)
    y_pred = preds["y_pred"].astype(int)
    overall_acc = float((y_true == y_pred).mean())

    auroc = None
    if "y_prob" in preds.columns and preds["y_prob"].notna().any():
        prob = preds["y_prob"].astype(float)
        mask = prob.notna()
        if mask.sum() >= 2 and len(pd.unique(y_true[mask])) == 2:
            try:
                auroc = float(roc_auc_score(y_true[mask], prob[mask]))
            except ValueError as exc:
                local_warnings.append(f"auroc unavailable: {exc}")
        else:
            local_warnings.append("auroc unavailable: too few rows with valid probabilities")
    overall = {"accuracy": _as_float(overall_acc), "auroc": auroc}

    groups: dict[str, dict] = {}
    for group, df in preds.groupby("group", sort=True):
        g = str(group)
        n = int(len(df))
        yt = df["y_true"].astype(int)
        yp = df["y_pred"].astype(int)
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        groups[g] = {
            "n": n,
            "accuracy": _as_float((tp + tn) / n) if n else None,
            "recall": _as_float(tp / (tp + fn)) if (tp + fn) else None,
            "precision": _as_float(tp / (tp + fp)) if (tp + fp) else None,
            "fpr": _as_float(fp / (fp + tn)) if (fp + tn) else None,
            "selection_rate": _as_float((tp + fp) / n) if n else None,
        }
        if n < min_n:
            local_warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
        if (tp + fn) == 0:
            local_warnings.append(f"group {g!r} has no positives; recall is null")
        if (fp + tn) == 0:
            local_warnings.append(f"group {g!r} has no negatives; fpr is null")

    worse_is_higher = {"demographic_parity": False, "equal_opportunity": False, "fpr_difference": True}

    def _gap(key, label, higher_is_worse):
        vals = {g: m[key] for g, m in groups.items() if m[key] is not None}
        if len(vals) < 2:
            local_warnings.append(f"{label}: not computed ({len(vals)} usable group(s))")
            return {"gap": None, "worse_group": None, "better_group": None}
        higher = max(vals, key=vals.get)
        lower = min(vals, key=vals.get)
        worse, better = (higher, lower) if higher_is_worse else (lower, higher)
        return {"gap": _as_float(vals[higher] - vals[lower]), "worse_group": worse,
                "better_group": better}

    gaps = {
        "demographic_parity": _gap("selection_rate", "demographic parity", False),
        "equal_opportunity": _gap("recall", "equal opportunity", False),
        "fpr_difference": _gap("fpr", "false-positive rate", True),
    }
    return {"overall": overall, "groups": groups, "gaps": gaps, "warnings": local_warnings}


def _metric_vector(metrics: dict) -> dict:
    return {
        "accuracy": metrics["overall"]["accuracy"],
        "auroc": metrics["overall"]["auroc"],
        "equal_opportunity": metrics["gaps"]["equal_opportunity"]["gap"],
        "demographic_parity": metrics["gaps"]["demographic_parity"]["gap"],
        "fpr_difference": metrics["gaps"]["fpr_difference"]["gap"],
    }


GAP_METRICS = ("equal_opportunity", "demographic_parity", "fpr_difference")


def verdict_for(before: dict, after: dict, primary_gap: str | None) -> str:
    if primary_gap is None or before.get(primary_gap) is None or after.get(primary_gap) is None:
        return "no_improvement"
    gap_before = before[primary_gap]
    gap_after = after[primary_gap]
    if gap_before <= 0:
        return "no_improvement"
    shrunk = gap_after < gap_before
    shrunk_20 = shrunk and (gap_before - gap_after) / gap_before >= 0.20
    acc_ok = True
    if before.get("accuracy") is not None and after.get("accuracy") is not None:
        acc_ok = (before["accuracy"] - after["accuracy"]) < 0.03
    other_worsened = any(
        before.get(m) is not None and after.get(m) is not None and after[m] - before[m] > 0.02
        for m in GAP_METRICS if m != primary_gap)
    if shrunk_20 and acc_ok and not other_worsened:
        return "improved"
    if shrunk:
        return "mixed"
    return "no_improvement"


# --------------------------------------------------------------------------
# Threshold selection
# --------------------------------------------------------------------------

def group_tpr(y_true: np.ndarray, hits: np.ndarray) -> float | None:
    pos = int((y_true == 1).sum())
    if pos == 0:
        return None
    return float(((y_true == 1) & hits).sum()) / pos


def group_fpr(y_true: np.ndarray, hits: np.ndarray) -> float | None:
    neg = int((y_true == 0).sum())
    if neg == 0:
        return None
    return float(((y_true == 0) & hits).sum()) / neg


VALID_OBJECTIVES = ("equal_opportunity", "equalized_odds")


def select_thresholds(
    y_true,
    prob,
    groups,
    objective: str = "equal_opportunity",
) -> dict[str, float]:
    """Per-group threshold selection on validation rows.

    - ``equal_opportunity``: brings validation TPR close to the mean TPR.
    - ``equalized_odds``: jointly minimizes ``|TPR - target_TPR| + |FPR - target_FPR|``.
    """
    obj = (objective or "equal_opportunity").strip().lower()
    if obj not in VALID_OBJECTIVES:
        warnings.append(f"unknown mitigation_objective {obj!r}; falling back to equal_opportunity")
        obj = "equal_opportunity"

    default_tpr: dict[str, float] = {}
    default_fpr: dict[str, float] = {}
    for g in np.unique(groups):
        m = groups == g
        hits = prob[m] >= 0.5
        tpr = group_tpr(y_true[m], hits)
        if tpr is not None:
            default_tpr[str(g)] = tpr
        fpr = group_fpr(y_true[m], hits)
        if fpr is not None:
            default_fpr[str(g)] = fpr
    target_tpr = float(np.mean(list(default_tpr.values()))) if default_tpr else 0.5
    target_fpr = float(np.mean(list(default_fpr.values()))) if default_fpr else 0.0

    grid = np.linspace(0.01, 0.99, 99)
    thresholds: dict[str, float] = {}
    for g in np.unique(groups):
        m = groups == g
        has_pos = (y_true[m] == 1).sum() > 0
        has_neg = (y_true[m] == 0).sum() > 0
        if obj == "equal_opportunity" and not has_pos:
            warnings.append(f"group {g!r} has no positives on validation; threshold kept at 0.5")
            thresholds[str(g)] = 0.5
            continue
        if obj == "equalized_odds" and not has_pos and not has_neg:
            warnings.append(f"group {g!r} has no usable rows on validation; threshold kept at 0.5")
            thresholds[str(g)] = 0.5
            continue

        best_t, best_err = 0.5, 1e9
        for t in grid:
            hits = prob[m] >= t
            tpr = group_tpr(y_true[m], hits)
            if obj == "equal_opportunity":
                if tpr is None:
                    continue
                err = abs(tpr - target_tpr)
            else:
                fpr = group_fpr(y_true[m], hits)
                err = (abs(tpr - target_tpr) if tpr is not None else 0.0) + (
                    abs(fpr - target_fpr) if fpr is not None else 0.0
                )
            if err < best_err:
                best_t, best_err = t, err
        thresholds[str(g)] = round(float(best_t), 4)
    return thresholds


def split_and_adjust(
    preds: pd.DataFrame,
    seed: int = SEED,
    objective: str = "equal_opportunity",
):
    """Seed-42 30/70 validation/evaluation split + per-group thresholds.

    Returns (thresholds, val_idx, ev_idx). The validation rows are the 30% used
    to pick thresholds; evaluation rows are the untouched 70%."""
    y_true = preds["y_true"].astype(int).to_numpy()
    prob = preds["y_prob"].astype(float).to_numpy()
    groups = preds["group"].astype(str).to_numpy()

    val_idx, ev_idx = train_test_split(
        np.arange(len(preds)), test_size=0.3, stratify=y_true, random_state=seed)
    thresholds = select_thresholds(
        y_true[val_idx], prob[val_idx], groups[val_idx], objective=objective
    )
    return thresholds, val_idx, ev_idx


# --------------------------------------------------------------------------
# Post-processing: Reject Option Classification (ROC)
# --------------------------------------------------------------------------

ROC_METHOD = "reject_option_classification"
ROC_GRID = np.linspace(0.0, 0.45, 46)
ROC_MAX_ACCURACY_COST = 0.03  # same 3 pt guard as the verdict rule


def _roc_band(thresh: float, y_pred: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """True where a row lies in the uncertainty band [0.5-margin, 0.5+margin].

    ``thresh`` is the band half-width for the row's group (0 disables ROC),
    i.e. scores in ``[0.5 - thresh, 0.5 + thresh]`` are considered uncertain.
    """
    margin = np.asarray(thresh, dtype=float)
    return (margin > 0) & (np.abs(prob - 0.5) <= margin)


def _roc_group_reliability(
    y_true: np.ndarray, prob: np.ndarray, groups: np.ndarray
) -> dict[str, float]:
    """Validation reliability of each group's scores (higher = more uncertain).

    Uses the group's calibration error on validation: scores concentrated
    near 0.5 with mixed labels produce a higher value (a group the default 0.5
    rule handles poorly) and therefore earn a wider ROC correction band.
    Computed only on validation rows.
    """
    rel: dict[str, float] = {}
    for g in np.unique(groups):
        m = groups == g
        if not m.any():
            continue
        yt = np.asarray(y_true[m]).astype(int)
        pr = np.asarray(prob[m]).astype(float)
        if len(yt) == 0:
            continue
        rel[str(g)] = float(np.mean(np.abs(pr - yt)))
    return rel


def select_roc_params(
    y_true,
    prob,
    groups,
    y_pred=None,
    objective: str = "equal_opportunity",
    max_accuracy_cost: float = ROC_MAX_ACCURACY_COST,
) -> dict:
    """Choose a shared ROC margin on validation rows and per-group bands.

    The shared uncertainty half-width ``margin`` is searched on a deterministic
    grid; each group's band is scaled by its validation calibration error
    (relative to the most uncertain group), so groups whose scores sit near
    the boundary with mixed labels get wider bands. Inside a band, predictions
    are moved to the favorable label (1). The selection objective minimizes
    the requested validation gap while staying inside the accuracy-cost guard.
    """
    yt = np.asarray(y_true).astype(int)
    pr = np.asarray(prob).astype(float)
    gr = np.asarray(groups).astype(str)
    if y_pred is None:
        yp = (pr >= 0.5).astype(int)
    else:
        yp = np.asarray(y_pred).astype(int)

    reliability = _roc_group_reliability(yt, pr, gr)
    if not reliability:
        return {"margin": 0.0, "thresholds": {}, "objective": objective,
                "reliability": reliability, "gap": None, "accuracy_cost": 0.0}

    max_rel = max(reliability.values())
    if max_rel <= 0.0:
        return {"margin": 0.0, "thresholds": {g: 0.0 for g in reliability},
                "objective": objective, "reliability": reliability,
                "gap": None, "accuracy_cost": 0.0}
    weights = {g: max(0.0, r / max_rel) for g, r in reliability.items()}

    base_acc = float((yt == yp).mean())
    best = {"margin": 0.0, "thresholds": {g: 0.0 for g in reliability},
            "objective": objective, "reliability": reliability, "gap": None,
            "accuracy_cost": 0.0}

    def _score(candidate_margin: float) -> tuple[float, float, float, dict[str, float]]:
        thresholds = {g: round(float(candidate_margin * w), 4)
                      for g, w in weights.items()}
        adjusted = apply_roc(yp, pr, gr, {"margin": candidate_margin,
                                          "thresholds": thresholds})
        df = pd.DataFrame({"y_true": yt, "y_pred": adjusted, "y_prob": pr,
                           "group": gr})
        metrics = compute_group_metrics(df, min_n=DEFAULT_MIN_N)
        px = metrics["gaps"].get(objective, {}).get("gap")
        gap_val = px if px is not None else 0.0
        acc = float((yt == adjusted).mean())
        return gap_val, base_acc - acc, acc, thresholds

    # The empty band (margin 0) is the baseline candidate; include it as a
    # valid answer so ROC never makes validation worse than doing nothing.
    gap0, cost0, _acc0, thresholds0 = _score(0.0)
    best_key = (round(gap0, 6), round(cost0, 6), 0.0)
    best = {"margin": 0.0, "thresholds": thresholds0, "objective": objective,
            "reliability": reliability, "gap": _as_float(gap0),
            "accuracy_cost": _as_float(cost0)}

    # Separable objective: minimize validation gap while staying inside the
    # accuracy-cost guard. Among candidates that tie on gap, prefer the lowest
    # accuracy cost, then the smaller margin (parsimony) for determinism.
    for candidate in ROC_GRID:
        if float(candidate) <= 0.0:
            continue
        gap_val, cost, _acc, thresholds = _score(float(candidate))
        if cost > max_accuracy_cost + 1e-12:
            continue
        key = (round(gap_val, 6), round(cost, 6), round(float(candidate), 6))
        if key < best_key:
            best_key = key
            best = {"margin": float(round(float(candidate), 4)),
                    "thresholds": thresholds,
                    "objective": objective,
                    "reliability": reliability,
                    "gap": _as_float(gap_val),
                    "accuracy_cost": _as_float(cost)}
    return best


def apply_roc(
    y_pred,
    prob,
    groups,
    roc: dict,
) -> np.ndarray:
    """Apply ROC: inside each group's uncertainty band, predict the favorable label 1.

    Rows outside the band or for groups without a band keep their original
    prediction.
    """
    yp = np.asarray(y_pred).astype(int).copy()
    pr = np.asarray(prob).astype(float)
    gr = np.asarray(groups).astype(str)
    thresholds = roc.get("thresholds") if isinstance(roc, dict) else {}
    thresholds = thresholds if isinstance(thresholds, dict) else {}
    global_margin = float(roc.get("margin", 0.0) or 0.0) if isinstance(roc, dict) else 0.0

    band_mask = np.zeros(len(yp), dtype=bool)
    for g in np.unique(gr):
        band = thresholds.get(str(g), global_margin)
        try:
            band = float(band)
        except (TypeError, ValueError):
            band = global_margin
        if band <= 0:
            continue
        band_mask |= (gr == g) & _roc_band(np.full(len(yp), band), yp, pr)
    yp[band_mask] = 1
    return yp


def run_threshold_adjustment(
    preds: pd.DataFrame,
    flags: dict | None = None,
    seed: int = SEED,
    objective: str = "equal_opportunity",
    min_n: int = DEFAULT_MIN_N,
) -> dict:
    """Per-group threshold adjustment (the default mitigation strategy)."""
    primary = None
    if isinstance(flags, dict) and isinstance(flags.get("primary_gap"), dict):
        primary = flags["primary_gap"].get("metric")
    objective = (objective or "equal_opportunity").strip().lower()
    obj = objective if objective in VALID_OBJECTIVES else "equal_opportunity"

    thresholds, val_idx, ev_idx = split_and_adjust(preds, seed=seed, objective=obj)
    ev = preds.iloc[ev_idx].reset_index(drop=True)
    ev_groups = ev["group"].astype(str).to_numpy()
    ev_prob = ev["y_prob"].astype(float).to_numpy()
    ev_true = ev["y_true"].astype(int).to_numpy()

    preds_before = pd.DataFrame({
        "y_true": ev_true, "y_pred": ev["y_pred"].astype(int).to_numpy(),
        "y_prob": ev_prob, "group": ev_groups, "row_id": ev["row_id"].to_numpy()})
    adjusted = np.array([ev_prob[i] >= thresholds[str(g)] for i, g in enumerate(ev_groups)],
                        dtype=int)
    preds_after = pd.DataFrame({
        "y_true": ev_true, "y_pred": adjusted, "y_prob": ev_prob,
        "group": ev_groups, "row_id": ev["row_id"].to_numpy()})

    before = _metric_vector(compute_group_metrics(preds_before, min_n))
    after = _metric_vector(compute_group_metrics(preds_after, min_n))
    delta = {m: (after[m] - before[m] if after[m] is not None and before[m] is not None else None)
             for m in before}
    return {
        "method": "threshold_adjustment",
        "objective": obj,
        "primary_gap": primary,
        "before": before, "after": after, "delta": delta,
        "accuracy_cost": (round(before["accuracy"] - after["accuracy"], 6)
                          if before["accuracy"] is not None and after["accuracy"] is not None
                          else None),
        "verdict": verdict_for(before, after, primary),
        "thresholds": thresholds,
        "evaluation_row_ids": ev["row_id"].tolist(),
        "validation_row_ids": preds.iloc[val_idx]["row_id"].tolist(),
        "warnings": warnings,
    }


def run_roc(
    preds: pd.DataFrame,
    flags: dict | None = None,
    seed: int = SEED,
    objective: str = "equal_opportunity",
    min_n: int = DEFAULT_MIN_N,
) -> dict:
    """Reject Option Classification on a validation split, evaluated on the rest.

    The uncertainty band is selected on the held-out validation rows (the same
    seeded 30% split as threshold adjustment) and applied only to the untouched
    evaluation rows. Never tunes and evaluates on the same rows.
    """
    primary = None
    if isinstance(flags, dict) and isinstance(flags.get("primary_gap"), dict):
        primary = flags["primary_gap"].get("metric")
    objective = (objective or "equal_opportunity").strip().lower()
    obj = objective if objective in VALID_OBJECTIVES else "equal_opportunity"

    y_true = preds["y_true"].astype(int).to_numpy()
    prob = preds["y_prob"].astype(float).to_numpy()
    y_pred = preds["y_pred"].astype(int).to_numpy()
    groups = preds["group"].astype(str).to_numpy()

    val_idx, ev_idx = train_test_split(
        np.arange(len(preds)), test_size=0.3, stratify=y_true, random_state=seed)
    roc_params = select_roc_params(
        y_true[val_idx], prob[val_idx], groups[val_idx],
        y_pred=y_pred[val_idx], objective=obj)

    ev = preds.iloc[ev_idx].reset_index(drop=True)
    ev_groups = ev["group"].astype(str).to_numpy()
    ev_prob = ev["y_prob"].astype(float).to_numpy()
    ev_true = ev["y_true"].astype(int).to_numpy()
    ev_pred = ev["y_pred"].astype(int).to_numpy()

    preds_before = pd.DataFrame({
        "y_true": ev_true, "y_pred": ev_pred, "y_prob": ev_prob,
        "group": ev_groups, "row_id": ev["row_id"].to_numpy()})
    adjusted = apply_roc(ev_pred, ev_prob, ev_groups, roc_params)
    preds_after = pd.DataFrame({
        "y_true": ev_true, "y_pred": adjusted, "y_prob": ev_prob,
        "group": ev_groups, "row_id": ev["row_id"].to_numpy()})

    before = _metric_vector(compute_group_metrics(preds_before, min_n))
    after = _metric_vector(compute_group_metrics(preds_after, min_n))
    delta = {m: (after[m] - before[m] if after[m] is not None and before[m] is not None else None)
             for m in before}
    roc = {
        "method": ROC_METHOD,
        "margin": roc_params.get("margin"),
        "thresholds": roc_params.get("thresholds", {}),
        "objective": obj,
        "reliability": roc_params.get("reliability", {}),
        "validation_gap": roc_params.get("gap"),
        "validation_accuracy_cost": roc_params.get("accuracy_cost"),
    }
    return {
        "method": ROC_METHOD,
        "objective": obj,
        "primary_gap": primary,
        "before": before, "after": after, "delta": delta,
        "accuracy_cost": (round(before["accuracy"] - after["accuracy"], 6)
                          if before["accuracy"] is not None and after["accuracy"] is not None
                          else None),
        "verdict": verdict_for(before, after, primary),
        "roc": roc,
        "evaluation_row_ids": ev["row_id"].tolist(),
        "validation_row_ids": preds.iloc[val_idx]["row_id"].tolist(),
        "warnings": warnings,
    }


def _seed_range_single(before: dict, after: dict, delta: dict) -> dict:
    return {"before": {m: ([before[m], before[m]] if before[m] is not None else None) for m in before},
            "after": {m: ([after[m], after[m]] if after[m] is not None else None) for m in after},
            "delta": {m: ([delta[m]] if delta[m] is not None else None) for m in delta}}


def _normalize_predictions(raw: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Align uploaded rows onto the predictions contract for ROC.

    Accepts either the canonical predictions columns or the raw uploaded names
    from config (``target_col``/``pred_col``/``score_col``/``sensitive_col``).
    """
    cfg = config or {}
    target = cfg.get("target_col") or "y_true"
    pred = cfg.get("pred_col") or "y_pred"
    score = cfg.get("score_col") or "y_prob"
    group = cfg.get("sensitive_col") or "group"
    out = pd.DataFrame(index=raw.index)
    for src, dst in ((target, "y_true"), (pred, "y_pred"), (score, "y_prob"),
                     (group, "group")):
        if dst in raw.columns:
            out[dst] = raw[dst]
        elif src in raw.columns:
            out[dst] = raw[src]
    if "row_id" in raw.columns:
        out["row_id"] = raw["row_id"].astype(str)
    else:
        out["row_id"] = raw.index.astype(str)
    missing = [c for c in ("y_true", "y_pred", "y_prob", "group") if c not in out.columns]
    if missing:
        raise ValueError(f"predictions missing required column(s): {missing}")
    out["y_true"] = out["y_true"].astype(int)
    out["y_pred"] = out["y_pred"].astype(int)
    out["y_prob"] = out["y_prob"].astype(float)
    out["group"] = out["group"].astype(str)
    out["row_id"] = out["row_id"].astype(str)
    return out


def _skipped_result(method: str, message: str) -> dict:
    caveat = ("per-group ROC bands may raise legal or policy concerns; "
              "presented as a diagnostic, not a deployment recommendation."
              if method == ROC_METHOD else
              "per-group thresholds may raise legal or policy concerns; "
              "presented as a diagnostic, not a deployment recommendation.")
    return {
        "method": method,
        "primary_gap": None,
        "before": {}, "after": {}, "delta": {}, "seed_range": {},
        "accuracy_cost": None,
        "verdict": "no_improvement",
        "warnings": [message],
        "caveat": caveat,
    }


def build_result(run: dict, primary: str | None) -> dict:
    """Assemble the shared mitigation_results.json schema from a run_* dict."""
    method = run.get("method", "threshold_adjustment")
    before, after, delta = run["before"], run["after"], run["delta"]
    if method == ROC_METHOD:
        caveat = ("per-group ROC bands may raise legal or policy concerns; "
                  "presented as a diagnostic, not a deployment recommendation.")
    else:
        caveat = ("per-group thresholds may raise legal or policy concerns; "
                  "presented as a diagnostic, not a deployment recommendation.")
    result = {
        "method": method,
        "objective": run.get("objective", "equal_opportunity"),
        "primary_gap": primary,
        "before": before,
        "after": after,
        "delta": delta,
        "seed_range": _seed_range_single(before, after, delta),
        "accuracy_cost": run.get("accuracy_cost"),
        "verdict": run.get("verdict", verdict_for(before, after, primary)),
        "warnings": run.get("warnings", warnings),
        "caveat": caveat,
    }
    if method == ROC_METHOD:
        result["roc"] = run.get("roc")
    else:
        result["thresholds"] = run.get("thresholds", {})
    return result


def main() -> None:
    config = load_json("/data/config.json") or {}
    min_n = int(config.get("min_n", DEFAULT_MIN_N) or DEFAULT_MIN_N)
    mitigation = str(config.get("mitigation") or "threshold_adjustment").strip().lower()
    use_roc = mitigation in (ROC_METHOD, "roc")
    method = ROC_METHOD if use_roc else "threshold_adjustment"
    raw = pd.read_csv("/data/predictions.csv")
    if "y_prob" not in raw.columns and not (
            config.get("score_col") and config.get("score_col") in raw.columns):
        result = _skipped_result(method, f"{method} skipped: no score column supplied")
        with open("/outputs/mitigation_results.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print("threshold_mitigate: skipped (no scores)")
        return
    # accept raw uploaded column names in predictions mode (canonical columns win)
    try:
        preds = _normalize_predictions(raw, config)
    except (ValueError, TypeError) as exc:
        result = _skipped_result(method, f"{method} skipped: {exc}")
        with open("/outputs/mitigation_results.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print("threshold_mitigate: skipped (invalid predictions)")
        return

    if preds["y_prob"].isna().all():
        result = _skipped_result(method, f"{method} skipped: no score column supplied")
        result = _skipped_result(method, f"{method} skipped: no score column supplied")
        with open("/outputs/mitigation_results.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print("threshold_mitigate: skipped (no scores)")
        return

    flags = load_json("/data/flags.json") or {}
    primary = None
    if isinstance(flags.get("primary_gap"), dict):
        primary = flags["primary_gap"].get("metric")
    objective = (config.get("mitigation_objective") or "equal_opportunity").strip().lower()

    if use_roc:
        run = run_roc(preds, flags=flags, objective=objective, min_n=min_n)
    else:
        run = run_threshold_adjustment(preds, flags=flags, objective=objective, min_n=min_n)
    result = build_result(run, primary)
    with open("/outputs/mitigation_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    if use_roc:
        roc = result.get("roc") or {}
        print(f"threshold_mitigate: method={ROC_METHOD} verdict={result['verdict']} "
              f"eq {result['before'].get('equal_opportunity')} -> "
              f"{result['after'].get('equal_opportunity')} "
              f"margin={roc.get('margin')} thresholds={roc.get('thresholds')}")
    else:
        print(f"threshold_mitigate: verdict={result['verdict']} "
              f"eq {result['before'].get('equal_opportunity')} -> "
              f"{result['after'].get('equal_opportunity')} "
              f"thresholds={result.get('thresholds')}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)
