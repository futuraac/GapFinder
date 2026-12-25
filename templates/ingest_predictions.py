"""Mode B: ingest uploaded predictions and write the shared predictions.csv.

The uploaded CSV contains the true labels, the model's predictions, and
optionally a score column. This step validates the inputs, encodes the positive
class as 1, and writes the SAME contract file the baseline step produces:

    /outputs/predictions.csv  (y_true, y_pred, y_prob, group, row_id)

plus /outputs/ingest_report.json (rows kept/dropped, warnings, positive class).

Fatal validation failures raise with a clear message and a machine-readable
`GAPFINDER_ERROR: <key>` line on stderr so the pipeline can surface a friendly
error (prediction_not_binary, label_mismatch, scores_out_of_range,
missing_columns).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

DEFAULT_MIN_N = 30


def fail(key: str, message: str):
    print(f"GAPFINDER_ERROR: {key}", file=sys.stderr)
    raise ValueError(message)


def load_config():
    try:
        with open("/data/config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _norm(value) -> str:
    """Normalize a label value to its canonical string (1.0 -> '1')."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def multiclass_label_mapping(labels):
    """Return ({label: 0..K-1}, sorted_labels) for >2 distinct labels."""
    uniq = sorted({_norm(v) for v in labels})
    if len(uniq) < 2:
        return None, uniq
    return {v: i for i, v in enumerate(uniq)}, uniq


def label_mapping(labels, positive_label):
    """Return {label: 0/1} for a binary label set. `labels` is a list of the
    distinct values (as strings) from the prediction column."""
    uniq = sorted({_norm(v) for v in labels})
    if len(uniq) != 2:
        return None, uniq
    if positive_label is not None:
        pos = _norm(positive_label)
        if pos not in uniq:
            raise ValueError(
                f"positive_label {positive_label!r} is not one of the prediction "
                f"labels {uniq}")
        other = [u for u in uniq if u != pos][0]
        return {pos: 1, other: 0}, uniq
    # numeric-looking labels: 0/1 (or 1/2) map naturally; otherwise default to
    # the alphabetically-last label as the positive class with a warning flag.
    if uniq == ["0", "1"]:
        return {"0": 0, "1": 1}, uniq
    return {uniq[1]: 1, uniq[0]: 0}, uniq


def _resolve_sensitive_cols(raw) -> list[str]:
    if isinstance(raw, list):
        cols = [str(c).strip() for c in raw if str(c).strip()]
        if len(cols) > 2:
            fail("missing_columns", "config supports at most 2 sensitive columns")
        return cols
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return []


def main() -> None:
    config = load_config()
    target_col = config.get("target_col")
    pred_col = config.get("pred_col")
    sensitive_cols = _resolve_sensitive_cols(config.get("sensitive_col"))
    score_col = config.get("score_col")
    positive_label = config.get("positive_label")
    min_n = int(config.get("min_n", DEFAULT_MIN_N) or DEFAULT_MIN_N)

    warnings: list[str] = []
    missing = [c for c in (target_col, pred_col) if not c]
    if not sensitive_cols:
        missing.append(None)
    if missing:
        fail("missing_columns", f"config is missing required columns: {missing}")

    csvs = [p for p in __import__("glob").glob("/data/*.csv") if "predictions" not in p]
    if len(csvs) != 1:
        fail("missing_columns", f"expected exactly one CSV in /data, found {csvs}")
    df = pd.read_csv(csvs[0])

    required = [target_col, pred_col, *sensitive_cols]
    not_in = [c for c in required if c not in df.columns]
    if not_in:
        fail("missing_columns", f"columns not found in the CSV: {not_in}")

    if score_col:
        if score_col not in df.columns:
            fail("missing_columns", f"score column {score_col!r} not found in the CSV")
        if not pd.api.types.is_numeric_dtype(df[score_col]):
            fail("scores_out_of_range", f"score column {score_col!r} must be numeric")
        s = df[score_col].astype(float)
        if s.min() < 0.0 - 1e-9 or s.max() > 1.0 + 1e-9:
            fail("scores_out_of_range",
                 f"score column {score_col!r} must contain values in [0, 1]")

    before = len(df)
    drop = df[required].isna().any(axis=1)
    dropped = int(drop.sum())
    if dropped:
        df = df[~drop].copy()
        warnings.append(f"dropped {dropped} row(s) with missing values in required columns")
    if len(df) == 0:
        fail("missing_columns", "no rows remain after dropping missing values")

    target_uniq = sorted({_norm(v) for v in df[target_col].unique()})
    if len(target_uniq) < 2:
        fail("target_not_binary",
             f"target column {target_col!r} must have at least 2 classes, found {target_uniq}")

    pred_uniq = sorted({_norm(v) for v in df[pred_col].unique()})
    if len(target_uniq) > 2:
        if not set(pred_uniq).issubset(set(target_uniq)):
            fail("label_mismatch",
                 f"prediction labels {pred_uniq} are not a subset of target labels {target_uniq}")
        mapping, _ = multiclass_label_mapping(target_uniq)
        positive = None
        warnings.append(
            f"multiclass target ({len(target_uniq)} classes) encoded as 0..{len(target_uniq) - 1}"
        )
        if len(pred_uniq) == 1:
            warnings.append("predictions are constant (all the same class); "
                            "per-group metrics will be degenerate")
    else:
        constant = len(pred_uniq) == 1
        if constant:
            # All predictions the same class: degenerate but allowed. The label must
            # be one of the target's labels so the encoding stays consistent.
            if pred_uniq[0] not in target_uniq:
                fail("label_mismatch",
                     f"prediction labels {pred_uniq} do not match target labels {target_uniq}")
            mapping, _ = label_mapping(target_uniq, positive_label)
            warnings.append("predictions are constant (all the same class); "
                            "per-group metrics will be degenerate")
        elif len(pred_uniq) != 2:
            fail("prediction_not_binary",
                 f"prediction column {pred_col!r} must be binary, found labels {pred_uniq}")
        else:
            mapping, _ = label_mapping(pred_uniq, positive_label)
            if set(target_uniq) != set(pred_uniq):
                fail("label_mismatch",
                     f"target labels {target_uniq} do not match prediction labels {pred_uniq}")

        positive = [k for k, v in mapping.items() if v == 1][0]
        if positive_label is None and target_uniq != ["0", "1"]:
            warnings.append(
                f"no positive_label given; assumed positive class is {positive!r} "
                "(alphabetically-last label)")

    y_true = np.array([mapping[_norm(v)] for v in df[target_col]], dtype=int)
    y_pred = np.array([mapping[_norm(v)] for v in df[pred_col]], dtype=int)

    y_prob = pd.Series([np.nan] * len(df), dtype=float)
    has_scores = False
    if score_col:
        y_prob = df[score_col].astype(float).reset_index(drop=True)
        has_scores = True
        n_out = int(((y_prob < 0.0) | (y_prob > 1.0)).sum())
        if n_out:
            warnings.append(f"clipped/ignored {n_out} score(s) outside [0, 1]")
        y_prob = y_prob.clip(0.0, 1.0)

    if len(sensitive_cols) == 1:
        groups = df[sensitive_cols[0]].astype(str)
    else:
        groups = df[sensitive_cols[0]].astype(str) + " | " + df[sensitive_cols[1]].astype(str)
    sensitive_col = sensitive_cols[0] if len(sensitive_cols) == 1 else sensitive_cols
    for g, c in groups.value_counts().items():
        if c < min_n:
            warnings.append(f"unreliable_group: group {g!r} has n={c} (<{min_n})")

    row_ids = df["row_id"].astype(str) if "row_id" in df.columns else df.index.astype(str)

    out = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob.to_numpy(),
        "group": groups.to_numpy(),
        "row_id": row_ids.to_numpy(),
    })
    out.to_csv("/outputs/predictions.csv", index=False)

    report = {
        "rows_kept": int(len(out)),
        "rows_dropped": dropped,
        "warnings": warnings,
        "positive_class": positive,
        "target_col": target_col,
        "pred_col": pred_col,
        "score_col": score_col,
        "has_scores": has_scores,
        "sensitive_col": sensitive_col,
    }
    with open("/outputs/ingest_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"ingest_predictions: kept={len(out)} dropped={dropped} "
          f"positive={positive!r} has_scores={has_scores}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)
