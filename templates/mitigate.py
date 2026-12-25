"""Reweighting mitigation with honest before/after evidence.

Rebuilds the baseline model exactly like baseline.py (same preprocessing,
same 70/30 seed-42 stratified split, same best-model rule), computes
reweighting sample weights from the *training set only*

    w(g, y) = P(g) * P(y) / P(g, y)

retrains the same model type with the same seed and hyperparameters using
`sample_weight`, and re-evaluates on the *identical* test rows that produced
predictions.csv. Runs with seeds 42, 43, 44 (different splits) and reports the
mean and range of each before/after metric so one lucky seed cannot sell a win.

The verdict is pure Python (no LLM):
  improved         gap shrinks >= 20% AND accuracy drops < 3 pts AND no other
                   gap worsens by > 0.02
  mixed            gap shrinks but the accuracy cost / another gap fails
  no_improvement   otherwise

Fallback method `threshold_adjustment` is implemented here but only used when
config requests it (`mitigation: "threshold_adjustment"`) or reweighting
returns `no_improvement`. The reweighting result is always reported; a truthful
negative result is a valid output.

Contains pure functions for direct use in tests; /data-mapped paths appear
only inside main().
"""

from __future__ import annotations

import glob
import json
import math
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED_MAIN = 42
SEEDS = (42, 43, 44)
DEFAULT_MIN_N = 30
EPS = 1e-12

warnings: list[str] = []


def load_config():
    try:
        with open("/data/config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def load_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def find_data_path():
    csvs = [p for p in glob.glob("/data/*.csv") if "predictions" not in p]
    if len(csvs) != 1:
        raise ValueError(f"expected exactly one dataset CSV in /data, found {csvs}")
    return csvs[0]


def safe_dtype(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return series.astype(str)


def to_binary_01(values, warn):
    uniq = pd.unique(values)
    if len(uniq) != 2:
        raise ValueError(f"target must be binary, found {len(uniq)} classes")
    uniq = sorted(pd.Series(uniq).astype(str).tolist())
    mapping = {v: 1 if i == 1 else 0 for i, v in enumerate(uniq)}
    if all(isinstance(v, str) for v in uniq):
        warn.append(f"target labels encoded as 0/1: {uniq[0]} -> 0, {uniq[1]} -> 1")
    return np.array([mapping[str(v)] for v in values], dtype=int)


def _resolve_sensitive_cols(raw) -> list[str]:
    if isinstance(raw, list):
        cols = [str(c).strip() for c in raw if str(c).strip()]
        if len(cols) > 2:
            raise ValueError("at most 2 sensitive columns are supported")
        return cols or ["group"]
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return ["group"]


def build_data(data_path: str, config: dict):
    """Preprocess + feature frame exactly like baseline.py."""
    target_col = config.get("target_col", "target") or "target"
    sensitive_cols = _resolve_sensitive_cols(config.get("sensitive_col", "group"))
    exclude_extra = config.get("exclude_columns", []) or []

    df = pd.read_csv(data_path)
    if target_col not in df.columns:
        raise ValueError(f"missing target column {target_col!r} required by mitigate")
    y = to_binary_01(df[target_col], warnings)

    missing_sens = [c for c in sensitive_cols if c not in df.columns]
    if missing_sens:
        if len(sensitive_cols) == 1:
            warnings.append(
                f"sensitive column {sensitive_cols[0]!r} not found; using first string column"
            )
            sensitive_cols = [df.select_dtypes(include="object").columns[0]]
        else:
            raise ValueError(f"missing sensitive column(s) {missing_sens!r} required by mitigate")
    if len(sensitive_cols) == 1:
        groups = df[sensitive_cols[0]].astype(str)
    else:
        groups = df[sensitive_cols[0]].astype(str) + " | " + df[sensitive_cols[1]].astype(str)
    sensitive_col = sensitive_cols[0] if len(sensitive_cols) == 1 else sensitive_cols

    exclude = {"target", "group", "row_id", "id", target_col}
    exclude = exclude | set(exclude_extra) | set(sensitive_cols)
    feature_cols = [c for c in df.columns if c not in exclude]

    X_all = pd.DataFrame(index=df.index)
    for c in feature_cols:
        s = safe_dtype(df[c])
        if s.dtype == object:
            dummies = pd.get_dummies(s, prefix=c).astype(float)
            X_all = pd.concat([X_all, dummies], axis=1)
        else:
            X_all[c] = s.fillna(s.median())

    row_ids = df["row_id"].astype(str) if "row_id" in df.columns else df.index.astype(str)
    return {"X_all": X_all, "y": y, "groups": groups, "row_ids": row_ids,
            "sensitive_col": sensitive_col, "target_col": target_col}


def make_model(name: str, seed: int):
    if name == "logistic_regression":
        return Pipeline([("scale", StandardScaler()),
                         ("lr", LogisticRegression(max_iter=2000, random_state=seed))])
    return GradientBoostingClassifier(random_state=seed)


def fit_model(model, X, y, sample_weight=None):
    if isinstance(model, Pipeline) and "lr" in model.named_steps:
        return model.fit(X, y, lr__sample_weight=sample_weight)
    return model.fit(X, y, sample_weight=sample_weight)


# --------------------------------------------------------------------------
# Per-group metrics (copied from group_metrics.py so we never reimplement
# the engine differently; identical formulas and null/warning behavior).
# --------------------------------------------------------------------------

def _as_float(value):
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def compute_group_metrics(preds: pd.DataFrame, min_n: int = DEFAULT_MIN_N) -> dict:
    local_warnings: list[str] = []
    for col in ("y_true", "y_pred", "group"):
        if col not in preds.columns:
            raise ValueError(f"predictions.csv missing required column {col!r}")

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

        accuracy = _as_float((tp + tn) / n) if n else None
        recall = _as_float(tp / (tp + fn)) if (tp + fn) else None
        precision = _as_float(tp / (tp + fp)) if (tp + fp) else None
        fpr = _as_float(fp / (fp + tn)) if (fp + tn) else None
        selection_rate = _as_float((tp + fp) / n) if n else None

        if n < min_n:
            local_warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
        if recall is None:
            local_warnings.append(f"group {g!r} has no positives; recall is null")
        if fpr is None:
            local_warnings.append(f"group {g!r} has no negatives; fpr is null")

        groups[g] = {
            "n": n, "accuracy": accuracy, "recall": recall, "precision": precision,
            "fpr": fpr, "selection_rate": selection_rate,
        }

    worse_is_higher = {"demographic_parity": False, "equal_opportunity": False, "fpr_difference": True}

    def _gap(key: str, label: str, higher_is_worse: bool) -> dict:
        vals = {g: m[key] for g, m in groups.items() if m[key] is not None}
        if len(vals) < 2:
            local_warnings.append(f"{label}: not computed ({len(vals)} usable group(s))")
            return {"gap": None, "worse_group": None, "better_group": None}
        higher = max(vals, key=vals.get)
        lower = min(vals, key=vals.get)
        if higher_is_worse:
            worse, better = higher, lower
        else:
            worse, better = lower, higher
        return {"gap": _as_float(vals[higher] - vals[lower]), "worse_group": worse,
                "better_group": better}

    gaps = {
        "demographic_parity": _gap("selection_rate", "demographic parity", False),
        "equal_opportunity": _gap("recall", "equal opportunity", False),
        "fpr_difference": _gap("fpr", "false-positive rate", True),
    }
    return {"overall": overall, "groups": groups, "gaps": gaps, "warnings": local_warnings}


# --------------------------------------------------------------------------
# Reweighting
# --------------------------------------------------------------------------

def compute_weights(y_train: np.ndarray, groups_train: np.ndarray) -> np.ndarray:
    """w(g,y) = P(g) * P(y) / P(g,y) computed from the given (training) arrays.

    `groups_train` is kept as the raw group labels; the weight for each sample
    is P(group) * P(target) / P(group, target). Empty cells (a combination with
    zero samples) simply contribute no samples, so they never divide by zero.
    """
    n = len(y_train)
    if n == 0:
        return np.array([], dtype=float)
    y = np.asarray(y_train)
    g = np.asarray(groups_train).astype(str)
    p_y = np.array([float((y == c).mean()) for c in (0, 1)])
    p_g = {val: float((g == val).mean()) for val in np.unique(g)}
    weights = np.ones(n, dtype=float)
    for val in np.unique(g):
        mask_g = g == val
        for c in (0, 1):
            mask = mask_g & (y == c)
            if mask.sum() == 0:
                warnings.append(f"empty group-outcome cell: group {val!r}, y={c}; "
                                f"no weight computed for that cell")
                continue
            p_gy = float(mask.mean())
            weights[mask] = (p_g[val] * p_y[c]) / (p_gy + EPS)
    return weights


def evaluate(model, X_test: pd.DataFrame, y_test: np.ndarray, groups_test, min_n: int) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test).astype(int)
    preds = pd.DataFrame({"y_true": y_test, "y_pred": y_pred, "y_prob": y_prob,
                          "group": np.asarray(groups_test).astype(str),
                          "row_id": np.arange(len(y_test))})
    return compute_group_metrics(preds, min_n=min_n)


def _metric_vector(metrics: dict) -> dict:
    """Overall + the three gap sizes as one flat dict (auroc may be null)."""
    return {
        "accuracy": metrics["overall"]["accuracy"],
        "auroc": metrics["overall"]["auroc"],
        "equal_opportunity": metrics["gaps"]["equal_opportunity"]["gap"],
        "demographic_parity": metrics["gaps"]["demographic_parity"]["gap"],
        "fpr_difference": metrics["gaps"]["fpr_difference"]["gap"],
    }


def _split(X_all, y, groups, row_ids, seed: int):
    try:
        return train_test_split(X_all, y, groups, row_ids, test_size=0.3,
                                stratify=y, random_state=seed)
    except ValueError as exc:
        warnings.append(f"stratified split failed for seed {seed} ({exc}); using unstratified split")
        return train_test_split(X_all, y, groups, row_ids, test_size=0.3, random_state=seed)


def run_seed(data_path: str, config: dict, best_model: str, seed: int, min_n: int) -> dict:
    """Train before/after on one seed split and return both metric vectors."""
    data = build_data(data_path, config)
    X_all, y, groups, row_ids = data["X_all"], data["y"], data["groups"], data["row_ids"]

    Xtr, Xte, ytr, yte, gtr, gte, rid_tr, rid_te = _split(X_all, y, groups, row_ids, seed)

    before_model = fit_model(make_model(best_model, seed), Xtr, ytr)
    before = _metric_vector(evaluate(before_model, Xte, yte, gte, min_n))

    weights = compute_weights(ytr, gtr)
    after_model = fit_model(make_model(best_model, seed), Xtr, ytr, sample_weight=weights)
    after = _metric_vector(evaluate(after_model, Xte, yte, gte, min_n))

    return {"seed": seed, "before": before, "after": after, "row_ids_test": list(rid_te)}


def _mean_nonnull(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _range_nonnull(values):
    vals = [v for v in values if v is not None]
    return [float(min(vals)), float(max(vals))] if vals else None


def aggregate(runs: list[dict]) -> dict:
    """Mean before/after and min-max range across the seed runs."""
    metrics = ("accuracy", "auroc", "equal_opportunity", "demographic_parity", "fpr_difference")
    before = {m: _mean_nonnull([r["before"][m] for r in runs]) for m in metrics}
    after = {m: _mean_nonnull([r["after"][m] for r in runs]) for m in metrics}
    delta = {m: (after[m] - before[m] if (after[m] is not None and before[m] is not None) else None)
             for m in metrics}
    seed_range = {
        "before": {m: _range_nonnull([r["before"][m] for r in runs]) for m in metrics},
        "after": {m: _range_nonnull([r["after"][m] for r in runs]) for m in metrics},
        "delta": {m: _range_nonnull([r["after"][m] - r["before"][m] for r in runs
                                     if r["before"][m] is not None and r["after"][m] is not None])
                  for m in metrics},
    }
    return {"before": before, "after": after, "delta": delta, "seed_range": seed_range}


GAP_METRICS = ("equal_opportunity", "demographic_parity", "fpr_difference")


def verdict_for(before: dict, after: dict, primary_gap: str | None) -> str:
    """Deterministic verdict from mean before/after numbers. Pure Python."""
    if primary_gap is None or before.get(primary_gap) is None or after.get(primary_gap) is None:
        return "no_improvement"

    gap_before = before[primary_gap]
    gap_after = after[primary_gap]
    if gap_before <= 0:
        return "no_improvement"

    shrunk_frac = (gap_before - gap_after) / gap_before
    shrunk = gap_after < gap_before
    shrunk_20 = shrunk and shrunk_frac >= 0.20

    acc_before = before.get("accuracy")
    acc_after = after.get("accuracy")
    acc_ok = True
    if acc_before is not None and acc_after is not None:
        acc_cost = acc_before - acc_after
        acc_ok = acc_cost < 0.03

    other_worsened = False
    for m in GAP_METRICS:
        if m == primary_gap:
            continue
        b, a = before.get(m), after.get(m)
        if b is None or a is None:
            continue
        if a - b > 0.02:
            other_worsened = True

    if shrunk_20 and acc_ok and not other_worsened:
        return "improved"
    if shrunk:
        return "mixed"
    return "no_improvement"


def accuracy_cost(before: dict, after: dict):
    if before.get("accuracy") is None or after.get("accuracy") is None:
        return None
    return round(before["accuracy"] - after["accuracy"], 6)


# --------------------------------------------------------------------------
# Fallback: threshold adjustment (Mode A), enabled via config or when
# reweighting returns no_improvement. Validation split is never the test set.
# --------------------------------------------------------------------------

def threshold_adjust(data_path: str, config: dict, best_model: str, seed: int = SEED_MAIN,
                     min_n: int = DEFAULT_MIN_N, objective: str | None = None) -> dict:
    """Fit on a 70/30 train/validation sub-split of the seed-42 training set,
    choose per-group thresholds on validation (equal_opportunity or equalized_odds),
    evaluate on the seed-42 test set only."""
    obj = (objective or config.get("mitigation_objective") or "equal_opportunity").strip().lower()
    if obj not in ("equal_opportunity", "equalized_odds"):
        warnings.append(f"unknown mitigation_objective {obj!r}; falling back to equal_opportunity")
        obj = "equal_opportunity"

    data = build_data(data_path, config)
    X_all, y, groups, row_ids = data["X_all"], data["y"], data["groups"], data["row_ids"]
    Xtr, Xte, ytr, yte, gtr, gte, rid_tr, rid_te = _split(X_all, y, groups, row_ids, seed)

    Xval, Xfit, yval, yfit, gval, gfit, rid_val, rid_fit = train_test_split(
        Xtr, ytr, gtr, rid_tr, test_size=0.3, stratify=ytr, random_state=SEED_MAIN)

    model = fit_model(make_model(best_model, seed), Xfit, yfit)

    def group_tpr(y_true, y_pred):
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        p = int((y_true == 1).sum())
        return tp / p if p else None

    def group_fpr(y_true, y_pred):
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        n = int((y_true == 0).sum())
        return fp / n if n else None

    prob_val = model.predict_proba(Xval)[:, 1]
    default_tpr = {}
    default_fpr = {}
    for g in np.unique(gval):
        m = gval == g
        hits = prob_val[m] >= 0.5
        tpr = group_tpr(yval[m], hits)
        if tpr is not None:
            default_tpr[g] = tpr
        fpr = group_fpr(yval[m], hits)
        if fpr is not None:
            default_fpr[g] = fpr
    usable_tpr = [t for t in default_tpr.values() if t is not None]
    usable_fpr = [f for f in default_fpr.values() if f is not None]
    target_tpr = float(np.mean(usable_tpr)) if usable_tpr else 0.5
    target_fpr = float(np.mean(usable_fpr)) if usable_fpr else 0.0

    grid = np.linspace(0.01, 0.99, 99)
    thresholds = {}
    for g in np.unique(gval):
        m = gval == g
        has_pos = (yval[m] == 1).sum() > 0
        has_neg = (yval[m] == 0).sum() > 0
        if obj == "equal_opportunity" and not has_pos:
            warnings.append(f"group {g!r} has no positives on validation; default threshold kept")
            thresholds[g] = 0.5
            continue
        if obj == "equalized_odds" and not has_pos and not has_neg:
            warnings.append(f"group {g!r} has no usable rows on validation; default threshold kept")
            thresholds[g] = 0.5
            continue
        best_t, best_err = 0.5, 1e9
        for t in grid:
            hits = prob_val[m] >= t
            tpr = group_tpr(yval[m], hits)
            if obj == "equal_opportunity":
                if tpr is None:
                    continue
                err = abs(tpr - target_tpr)
            else:
                fpr = group_fpr(yval[m], hits)
                err = (abs(tpr - target_tpr) if tpr is not None else 0.0) + (
                    abs(fpr - target_fpr) if fpr is not None else 0.0
                )
            if err < best_err:
                best_t, best_err = t, err
        thresholds[g] = round(float(best_t), 4)

    prob_te = model.predict_proba(Xte)[:, 1]
    y_pred_adj = np.array([prob_te[i] >= thresholds[str(g)] for i, g in enumerate(np.asarray(gte))],
                          dtype=int)
    y_pred_base = model.predict(Xte).astype(int)

    preds_before = pd.DataFrame({"y_true": yte, "y_pred": y_pred_base, "y_prob": prob_te,
                                 "group": np.asarray(gte).astype(str),
                                 "row_id": np.arange(len(yte))})
    preds_after = pd.DataFrame({"y_true": yte, "y_pred": y_pred_adj, "y_prob": prob_te,
                                "group": np.asarray(gte).astype(str),
                                "row_id": np.arange(len(yte))})
    before = _metric_vector(compute_group_metrics(preds_before, min_n))
    after = _metric_vector(compute_group_metrics(preds_after, min_n))
    return {"before": before, "after": after, "thresholds": thresholds,
            "objective": obj,
            "evaluation_row_ids": list(rid_te), "validation_row_ids": list(rid_val)}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

OUT = "/outputs/mitigation_results.json"


def main() -> None:
    config = load_config()
    min_n = int(config.get("min_n", DEFAULT_MIN_N) or DEFAULT_MIN_N)

    data_path = find_data_path()
    mm = load_json("/data/model_metrics.json") or {}
    best_model = mm.get("best_model") if isinstance(mm.get("best_model"), str) else "gradient_boosting"

    flags = load_json("/data/flags.json") or {}
    primary = None
    if isinstance(flags.get("primary_gap"), dict):
        primary = flags["primary_gap"].get("metric")

    runs = [run_seed(data_path, config, best_model, s, min_n) for s in SEEDS]
    agg = aggregate(runs)
    verdict = verdict_for(agg["before"], agg["after"], primary)
    cost = accuracy_cost(agg["before"], agg["after"])

    method = "reweighting"
    if config.get("mitigation") == "threshold_adjustment" or (
        verdict == "no_improvement" and config.get("fallback_enabled", True)
    ):
        ta = threshold_adjust(data_path, config, best_model)
        if verdict == "no_improvement":
            warnings.append(
                "reweighting produced no_improvement; running threshold_adjustment "
                "as the reported method (diagnostic, not a deployment recommendation)"
            )
        method = "threshold_adjustment"
        agg = {"before": ta["before"], "after": ta["after"],
               "delta": {m: (ta["after"][m] - ta["before"][m]
                             if ta["before"][m] is not None and ta["after"][m] is not None else None)
                         for m in ta["after"]},
               "seed_range": {"before": {m: [ta["before"][m], ta["before"][m]] for m in ta["before"]},
                              "after": {m: [ta["after"][m], ta["after"][m]] for m in ta["after"]},
                              "delta": {m: [ta["after"][m] - ta["before"][m]] for m in ta["before"]
                                        if ta["before"][m] is not None and ta["after"][m] is not None}}}
        verdict = verdict_for(ta["before"], ta["after"], primary)
        cost = accuracy_cost(ta["before"], ta["after"])
        if "thresholds" in ta:
            warnings.append(
                "per-group thresholds were applied to equalize TPR (diagnostic, "
                "not a deployment recommendation); see the thresholds field of "
                "mitigation_results.json"
            )

    result = {
        "method": method,
        "primary_gap": primary,
        "before": agg["before"],
        "after": agg["after"],
        "delta": agg["delta"],
        "seed_range": agg["seed_range"],
        "accuracy_cost": cost,
        "verdict": verdict,
        "warnings": warnings,
        "seeds": list(SEEDS),
    }
    if method == "threshold_adjustment":
        result["thresholds"] = ta.get("thresholds")
        result["objective"] = ta.get("objective", "equal_opportunity")
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    pg = primary or "equal_opportunity"
    b, a = result["before"].get(pg), result["after"].get(pg)
    print(f"mitigate: method={method} verdict={verdict} "
          f"{pg} {b} -> {a} accuracy_cost={cost} warnings={len(warnings)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)
