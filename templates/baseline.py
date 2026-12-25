import csv as _csv
import glob
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT_METRICS = "/outputs/model_metrics.json"
OUT_PREDS = "/outputs/predictions.csv"

np.random.seed(SEED)
warnings = []


def find_data_path():
    csvs = [p for p in glob.glob("/data/*.csv") if "predictions" not in p]
    if len(csvs) != 1:
        raise ValueError(f"expected exactly one dataset CSV in /data, found {csvs}")
    return csvs[0]


def load_config():
    try:
        with open("/data/config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def safe_dtype(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return series.astype(str)


def to_binary_01(values, warn):
    """Encode a binary target as ints {0, 1}; message for human-readable labels."""
    uniq = pd.unique(values)
    if len(uniq) != 2:
        raise ValueError(f"target must be binary, found {len(uniq)} classes")
    uniq = sorted(pd.Series(uniq).astype(str).tolist())
    mapping = {v: 1 if i == 1 else 0 for i, v in enumerate(uniq)}
    if all(isinstance(v, str) for v in uniq):
        warn.append(f"target labels encoded as 0/1: {uniq[0]} -> 0, {uniq[1]} -> 1")
    return np.array([mapping[str(v)] for v in values], dtype=int)


def encode_target(values, warn):
    """Encode binary or multi-class target values as contiguous ints 0..K-1."""
    uniq = pd.unique(values)
    if len(uniq) < 2:
        raise ValueError(f"target must have at least 2 classes, found {len(uniq)}")
    if len(uniq) == 2:
        return to_binary_01(values, warn)
    labels = sorted(pd.Series(uniq).astype(str).tolist())
    mapping = {v: i for i, v in enumerate(labels)}
    warn.append(
        f"multiclass target ({len(labels)} classes) encoded as 0..{len(labels) - 1}: "
        + ", ".join(f"{lbl} -> {i}" for i, lbl in enumerate(labels))
    )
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


def main():
    config = load_config()
    target_col = config.get("target_col", "target") or "target"
    sensitive_cols = _resolve_sensitive_cols(config.get("sensitive_col", "group"))
    exclude_extra = config.get("exclude_columns", []) or []

    DATA = find_data_path()
    df = pd.read_csv(DATA)

    if target_col not in df.columns:
        raise ValueError(f"missing target column {target_col!r} required by baseline")

    with open(DATA, "r", encoding="utf-8", errors="replace") as fh:
        raw_header = next(_csv.reader(fh))
    dup_header = [c for c in raw_header if raw_header.count(c) > 1]
    if dup_header:
        raise ValueError(f"duplicate column names are not supported: {dup_header}")

    y = encode_target(df[target_col], warnings)
    classes = np.unique(y)
    is_multiclass = len(classes) > 2

    missing_sens = [c for c in sensitive_cols if c not in df.columns]
    if missing_sens:
        if len(sensitive_cols) == 1:
            warnings.append(
                f"sensitive column {sensitive_cols[0]!r} not found; using first string column"
            )
            sensitive_cols = [df.select_dtypes(include="object").columns[0]]
        else:
            raise ValueError(f"missing sensitive column(s) {missing_sens!r} required by baseline")

    if len(sensitive_cols) == 1:
        groups = df[sensitive_cols[0]].astype(str)
    else:
        groups = df[sensitive_cols[0]].astype(str) + " | " + df[sensitive_cols[1]].astype(str)
    sensitive_col = sensitive_cols[0] if len(sensitive_cols) == 1 else sensitive_cols

    # Sensitive column(s) (and identifiers) excluded from features, kept for
    # evaluation. Exclusions are configurable via /data/config.json.
    exclude = {"target", "group", "row_id", "id", target_col}
    exclude = exclude | set(exclude_extra) | set(sensitive_cols)
    feature_cols = [c for c in df.columns if c not in exclude]

    miss_total = int(df[feature_cols].isna().sum().sum())
    if miss_total:
        warnings.append(
            "missing values in numeric columns were imputed with the column median")

    X_all = pd.DataFrame(index=df.index)
    for c in feature_cols:
        s = safe_dtype(df[c])
        if s.dtype == object:  # categorical -> one-hot
            dummies = pd.get_dummies(s, prefix=c)
            dummies = dummies.astype(float)
            X_all = pd.concat([X_all, dummies], axis=1)
        else:
            num = s.fillna(s.median())
            if num.isna().all():  # entirely-missing numeric column
                warnings.append(f"dropped column {c!r}: all values are missing")
                continue
            X_all[c] = num

    row_ids = df["row_id"].astype(str) if "row_id" in df.columns else df.index.astype(str)

    try:
        X_train, X_test, y_train, y_test, grp_train, grp_test, rid_train, rid_test = (
            train_test_split(X_all, y, groups, row_ids, test_size=0.3,
                             stratify=y, random_state=SEED)
        )
    except ValueError as exc:
        # Not enough samples of one class to stratify; fall back to a plain split.
        warnings.append(f"stratified split failed ({exc}); using unstratified split")
        X_train, X_test, y_train, y_test, grp_train, grp_test, rid_train, rid_test = (
            train_test_split(X_all, y, groups, row_ids, test_size=0.3, random_state=SEED)
        )

    def _auroc(model):
        try:
            probs = model.predict_proba(X_test)
            if is_multiclass:
                return float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
            return float(roc_auc_score(y_test, probs[:, 1]))
        except ValueError as exc:
            return exc

    models = {}
    lr = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, random_state=SEED))])
    lr.fit(X_train, y_train)
    acc_lr = accuracy_score(y_test, lr.predict(X_test))
    arr_lr = _auroc(lr)
    if isinstance(arr_lr, ValueError):
        warnings.append(f"AUROC for logistic_regression unavailable: {arr_lr}")
        arr_lr = None

    gb = GradientBoostingClassifier(random_state=SEED)
    gb.fit(X_train, y_train)
    acc_gb = accuracy_score(y_test, gb.predict(X_test))
    arr_gb = _auroc(gb)
    if isinstance(arr_gb, ValueError):
        warnings.append(f"AUROC for gradient_boosting unavailable: {arr_gb}")
        arr_gb = None

    models["logistic_regression"] = {"accuracy": float(acc_lr), "auroc": arr_lr}
    models["gradient_boosting"] = {"accuracy": float(acc_gb), "auroc": arr_gb}

    def score_val(m):
        return m["auroc"] if m["auroc"] is not None else m["accuracy"]

    best = max(models, key=lambda k: score_val(models[k]))

    # Predict on the held-out test split using the model that was fit on the
    # train split only; the test rows were never seen during fitting.
    pipeline = {"logistic_regression": lr, "gradient_boosting": gb}[best]
    proba_test = pipeline.predict_proba(X_test)
    y_prob_full = proba_test.max(axis=1) if is_multiclass else proba_test[:, 1]
    y_pred_test = pipeline.predict(X_test)
    y_true_test = y_test

    preds = pd.DataFrame({
        "y_true": y_true_test,
        "y_pred": y_pred_test.astype(int),
        "y_prob": y_prob_full.astype(float),
        "group": grp_test.values,
        "row_id": rid_test.values,
    })
    preds.to_csv(OUT_PREDS, index=False)

    best_model = models[best]
    metrics = {
        "models": models,
        "best_model": best,
        "warnings": warnings,
        "n_test": int(len(y_test)),
        "n_imputed": miss_total,
        "target_col": target_col,
        "sensitive_col": sensitive_col,
    }
    with open(OUT_METRICS, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"best={best} acc={best_model['accuracy']:.4f} auroc={best_model['auroc']} sensitive={sensitive_col}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)