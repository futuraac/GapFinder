"""Task 05 tests: mitigation reweighting, weights-from-train-only, verdict
rules, multi-seed aggregation, and the threshold-adjustment fallback.

Drives the pure functions of templates/mitigate.py directly and runs the full
step through the local sandbox on the synthetic planted-gap data.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from agent import config, llm, loop, sandbox, specs
from tests.make_synthetic import make_predictions, make_synthetic

BASE = Path(__file__).resolve().parent.parent
MITIGATE_PATH = BASE / "templates" / "mitigate.py"


def load_module():
    spec = importlib.util.spec_from_file_location("mitigate_template", MITIGATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load_module()


def _dat(path) -> pd.DataFrame:
    return pd.read_csv(path)


# --------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------

class TestWeights:
    def test_weights_sum_and_match_formula(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        g = np.array(["A", "A", "B", "B", "B", "B", "B", "B"])
        w = M.compute_weights(y, g)
        p_y1, p_y0 = 3 / 8, 5 / 8
        p_gA, p_gB = 2 / 8, 6 / 8
        expect_A1 = p_gA * p_y1 / (2 / 8)
        expect_A0 = 0.0  # no A,y=0 samples
        expect_B1 = p_gB * p_y1 / (1 / 8)
        expect_B0 = p_gB * p_y0 / (5 / 8)
        assert np.isclose(w[0], expect_A1)
        assert np.isclose(w[1], expect_A1)
        assert np.isclose(w[2], expect_B1)
        assert np.allclose(w[3:], expect_B0)

    def test_empty_group_outcome_cell_does_not_crash(self):
        y = np.array([1, 1, 0, 0])
        g = np.array(["A", "A", "B", "B"])
        w = M.compute_weights(y, g)
        assert w.shape == (4,)
        assert np.isfinite(w).all()

    def test_weights_from_training_set_only(self):
        """compute_weights must only ever be handed the train arrays."""
        dat = make_synthetic(n_rows=800, seed=42)
        data_path = BASE / "data" / "_mit_test.csv"
        dat.to_csv(data_path, index=False)
        try:
            data = M.build_data(str(data_path), {"target_col": "target", "sensitive_col": "group"})
            Xtr, Xte, ytr, yte, gtr, gte, rid_tr, rid_te = M._split(
                data["X_all"], data["y"], data["groups"], data["row_ids"], seed=42)
            seen = {}
            orig = M.compute_weights

            def spy(y_arr, g_arr):
                seen["len"] = len(y_arr)
                seen["groups"] = sorted(set(g_arr))
                return orig(y_arr, g_arr)

            M.compute_weights = spy
            try:
                res = M.run_seed(str(data_path), {"target_col": "target", "sensitive_col": "group"},
                                 "gradient_boosting", 42, 30)
            finally:
                M.compute_weights = orig
            # weights are sized from the training split only (never the full data)
            assert seen["len"] == len(ytr)
            assert len(ytr) < len(data["y"])
            assert set(seen["groups"]) == set(gtr)
            # evaluation rows are the held-out test split
            assert len(res["row_ids_test"]) == len(yte)
            assert not (set(res["row_ids_test"]) & set(rid_tr))
        finally:
            data_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Verdict rules
# --------------------------------------------------------------------------

class TestVerdict:
    def test_improved_when_gap_shrinks_and_acc_intact(self):
        before = {"accuracy": 0.80, "equal_opportunity": 0.20,
                  "demographic_parity": 0.10, "fpr_difference": 0.05}
        after = {"accuracy": 0.79, "equal_opportunity": 0.12,
                 "demographic_parity": 0.11, "fpr_difference": 0.05}
        assert M.verdict_for(before, after, "equal_opportunity") == "improved"

    def test_mixed_when_gap_shrinks_but_accuracy_cost(self):
        before = {"accuracy": 0.80, "equal_opportunity": 0.20,
                  "demographic_parity": 0.10, "fpr_difference": 0.05}
        after = {"accuracy": 0.75, "equal_opportunity": 0.12,
                 "demographic_parity": 0.10, "fpr_difference": 0.05}
        assert M.verdict_for(before, after, "equal_opportunity") == "mixed"

    def test_mixed_when_another_gap_worsens(self):
        before = {"accuracy": 0.80, "equal_opportunity": 0.20,
                  "demographic_parity": 0.10, "fpr_difference": 0.05}
        after = {"accuracy": 0.79, "equal_opportunity": 0.12,
                 "demographic_parity": 0.13, "fpr_difference": 0.05}
        assert M.verdict_for(before, after, "equal_opportunity") == "mixed"

    def test_no_improvement_when_gap_grows(self):
        before = {"accuracy": 0.80, "equal_opportunity": 0.20,
                  "demographic_parity": 0.10, "fpr_difference": 0.05}
        after = {"accuracy": 0.80, "equal_opportunity": 0.22,
                 "demographic_parity": 0.10, "fpr_difference": 0.05}
        assert M.verdict_for(before, after, "equal_opportunity") == "no_improvement"

    def test_no_improvement_when_no_gap_present(self):
        before = {"accuracy": 0.80, "equal_opportunity": 0.0,
                  "demographic_parity": 0.0, "fpr_difference": 0.0}
        after = {"accuracy": 0.80, "equal_opportunity": 0.0,
                 "demographic_parity": 0.0, "fpr_difference": 0.0}
        assert M.verdict_for(before, after, "equal_opportunity") == "no_improvement"

    def test_no_improvement_when_gap_null(self):
        before = {"accuracy": 0.80, "equal_opportunity": None,
                  "demographic_parity": 0.10, "fpr_difference": 0.05}
        after = {"accuracy": 0.80, "equal_opportunity": 0.10,
                 "demographic_parity": 0.10, "fpr_difference": 0.05}
        assert M.verdict_for(before, after, "equal_opportunity") == "no_improvement"


class TestAggregate:
    def test_mean_and_range(self):
        runs = [
            {"before": {"accuracy": 0.80, "auroc": 0.90, "equal_opportunity": 0.20,
                        "demographic_parity": 0.10, "fpr_difference": 0.05},
             "after": {"accuracy": 0.78, "auroc": 0.89, "equal_opportunity": 0.15,
                       "demographic_parity": 0.10, "fpr_difference": 0.05}},
            {"before": {"accuracy": 0.82, "auroc": 0.91, "equal_opportunity": 0.24,
                        "demographic_parity": 0.12, "fpr_difference": 0.06},
             "after": {"accuracy": 0.81, "auroc": 0.90, "equal_opportunity": 0.16,
                       "demographic_parity": 0.11, "fpr_difference": 0.06}},
            {"before": {"accuracy": 0.79, "auroc": 0.89, "equal_opportunity": 0.22,
                        "demographic_parity": 0.11, "fpr_difference": 0.05},
             "after": {"accuracy": 0.79, "auroc": 0.89, "equal_opportunity": 0.14,
                       "demographic_parity": 0.10, "fpr_difference": 0.06}},
        ]
        agg = M.aggregate(runs)
        assert np.isclose(agg["before"]["accuracy"], (0.80 + 0.82 + 0.79) / 3)
        assert agg["seed_range"]["before"]["equal_opportunity"] == [0.20, 0.24]
        assert np.isclose(agg["after"]["equal_opportunity"], (0.15 + 0.16 + 0.14) / 3)


class TestThresholdAdjust:
    def test_evaluation_rows_never_overlap_validation_rows(self):
        dat = make_synthetic(n_rows=1200, seed=42)
        data_path = BASE / "data" / "_mit_ta_test.csv"
        dat.to_csv(data_path, index=False)
        try:
            res = M.threshold_adjust(str(data_path), {"target_col": "target", "sensitive_col": "group"},
                                     "gradient_boosting", seed=42, min_n=30)
            ev = set(res["evaluation_row_ids"])
            va = set(res["validation_row_ids"])
            assert not (ev & va)
            assert len(ev) > 0
            assert len(va) > 0
            assert res["after"]["equal_opportunity"] is not None
        finally:
            data_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# End-to-end through the sandbox
# --------------------------------------------------------------------------

class TestEndToEndMitigation:
    @pytest.fixture
    def offline_llm(self, monkeypatch):
        def raiser(*a, **k):
            raise llm.LLMError("offline")
        monkeypatch.setattr(llm, "chat", raiser)

    def test_mitigate_step_on_synthetic_chain(self, offline_llm, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "task05")
        monkeypatch.setenv("SANDBOX_MODE", "local")

        dat = make_synthetic(n_rows=2000, seed=42)
        data_path = tmp_path / "syn.csv"
        dat.to_csv(data_path, index=False)

        cfg = {"mode": "train", "target_col": "target", "sensitive_col": "group"}
        files = {"/data/syn.csv": data_path.read_bytes(),
                 "/data/config.json": json.dumps(cfg).encode()}
        ctx = {"files": files, "schema": {}, "target": "target", "sensitive": "group", "excluded": []}

        for step in ("profile", "baseline", "group_metrics", "flag"):
            spec = specs.all_specs()[step]("/data/syn.csv") if step in ("profile", "baseline") else specs.all_specs()[step]()
            res = loop.run_step(spec, ctx, max_retries=0, sandbox_func=sandbox.run)
            assert res.ok, (step, res.stderr)
            for k, v in res.files.items():
                files[f"/data/{k}"] = v

        res = loop.run_step(specs.mitigate_spec(), ctx, max_retries=0, sandbox_func=sandbox.run)
        assert res.ok, res.stderr
        mr = json.loads(res.files["mitigation_results.json"])
        assert set(mr.keys()) == {"method", "primary_gap", "before", "after", "delta",
                                  "seed_range", "accuracy_cost", "verdict", "warnings", "seeds"}
        assert mr["method"] == "reweighting" or mr["method"] == "threshold_adjustment"
        assert mr["verdict"] in ("improved", "mixed", "no_improvement")
        # no NaN anywhere
        buf = json.dumps(mr)
        assert "NaN" not in buf and "Infinity" not in buf
        # before/after exist on the same metric set
        assert mr["before"]["equal_opportunity"] is not None

    def test_spec_registered(self):
        spec = specs.mitigate_spec()
        assert spec.name == "mitigate"
        assert spec.expected_outputs["mitigation_results.json"] == [
            "method", "before", "after", "delta", "seed_range", "verdict", "warnings"]


class TestRejectOptionClassification:
    """Issue #18: post-processing Reject Option Classification (ROC)."""

    @staticmethod
    def _load_tm():
        tm_path = BASE / "templates" / "threshold_mitigate.py"
        spec = importlib.util.spec_from_file_location("tm_roc_template", tm_path)
        tm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tm)
        return tm

    def test_roc_selects_groupwise_margin_on_validation(self):
        tm = self._load_tm()
        dat = make_synthetic(n_rows=3000, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(),
                                 recall_a=0.92, recall_b=0.70, fpr=0.08, seed=2)
        _, val_idx, _ = tm.split_and_adjust(preds)
        val = preds.iloc[val_idx]
        y_true = val["y_true"].astype(int).to_numpy()
        prob = val["y_prob"].astype(float).to_numpy()
        groups = val["group"].astype(str).to_numpy()
        y_pred = val["y_pred"].astype(int).to_numpy()
        params = tm.select_roc_params(
            y_true, prob, groups, y_pred=y_pred, objective="equal_opportunity")
        assert set(params) >= {"margin", "thresholds", "reliability", "gap"}
        margin = params["margin"]
        assert 0.0 < margin < 0.5
        assert set(params["thresholds"]) == {"A", "B"}
        for t in params["thresholds"].values():
            assert 0.0 <= t < 0.5

    def test_roc_band_wider_for_more_uncertain_group(self):
        tm = self._load_tm()
        rng = np.random.default_rng(7)
        n = 4000
        groups = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
        y_true = rng.integers(0, 2, size=n)
        # A: confident, well-calibrated scores; B: noisy scores near the boundary
        prob = np.where(
            groups == "A",
            np.where(y_true == 1, 0.75 + 0.24 * rng.random(n), 0.01 + 0.24 * rng.random(n)),
            np.where(y_true == 1, 0.50 + 0.08 * rng.random(n), 0.42 + 0.08 * rng.random(n)),
        )
        prob = np.clip(prob, 0.01, 0.99)
        # group B's positives are mostly below 0.5, so recall gap is planted
        y_pred = (prob >= 0.5).astype(int)
        y_pred[groups == "B"] = 0
        params = tm.select_roc_params(y_true, prob, groups, y_pred=y_pred,
                                      objective="equal_opportunity")
        assert params["thresholds"]["B"] > params["thresholds"]["A"]
        assert params["thresholds"]["B"] > 0
        assert params["gap"] is not None

    def test_apply_roc_moves_only_uncertain_band_rows(self):
        tm = self._load_tm()
        groups = np.array(["A", "A", "A", "A", "B", "B"])
        prob = np.array([0.90, 0.55, 0.45, 0.10, 0.55, 0.45])
        y_pred = np.array([1, 1, 0, 0, 1, 0])
        roc = {"margin": 0.10, "thresholds": {"A": 0.05, "B": 0.20}}
        out = tm.apply_roc(y_pred, prob, groups, roc)
        # confident rows untouched
        assert out[0] == 1 and out[3] == 0
        # uncertain rows inside the band get the favorable label (1)
        assert out[1] == 1
        assert out[2] == 1
        assert out[4] == 1 and out[5] == 1
        # rows outside the band unchanged
        outside = np.array([0.95, 0.25, 0.75, 0.05])
        assert np.array_equal(
            tm.apply_roc(np.array([1, 0, 1, 0]), outside, np.array(["A"] * 4), roc),
            np.array([1, 0, 1, 0]))

    def test_roc_is_deterministic(self):
        tm = self._load_tm()
        dat = make_synthetic(n_rows=1500, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=3)
        path = tmp_path_csv(preds)
        try:
            a = tm.run_roc(pd.read_csv(path),
                           {"primary_gap": {"metric": "equal_opportunity"}})
            b = tm.run_roc(pd.read_csv(path),
                           {"primary_gap": {"metric": "equal_opportunity"}})
        finally:
            path.unlink(missing_ok=True)
        assert a["roc"] == b["roc"]
        assert a["before"] == b["before"] and a["after"] == b["after"]
        assert a["delta"] == b["delta"]
        assert a["verdict"] == b["verdict"]

    def test_roc_gap_and_accuracy_reporting(self):
        tm = self._load_tm()
        dat = make_synthetic(n_rows=1500, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=3)
        path = tmp_path_csv(preds)
        try:
            res = tm.run_roc(pd.read_csv(path),
                             {"primary_gap": {"metric": "equal_opportunity"}})
        finally:
            path.unlink(missing_ok=True)
        assert set(res) >= {"before", "after", "delta", "accuracy_cost", "verdict",
                            "warnings", "roc", "evaluation_row_ids", "validation_row_ids"}
        assert res["roc"]["method"] == "reject_option_classification"
        assert res["roc"]["margin"] is not None
        assert set(res["roc"]["thresholds"]) == {"A", "B"}
        # evaluation rows and validation rows never overlap
        ev = set(res["evaluation_row_ids"])
        va = set(res["validation_row_ids"])
        assert ev and va and not (ev & va)
        assert res["accuracy_cost"] is not None
        buf = json.dumps(res)
        assert "NaN" not in buf and "Infinity" not in buf

    def test_roc_output_passes_spec_post_check_and_safety(self):
        from agent import code_utils
        src = (BASE / "templates" / "threshold_mitigate.py").read_text(encoding="utf-8")
        assert code_utils.is_safe(src) is True
        payload = {
            "method": "reject_option_classification",
            "primary_gap": "equal_opportunity",
            "before": {"accuracy": 0.8, "equal_opportunity": 0.2},
            "after": {"accuracy": 0.79, "equal_opportunity": 0.1},
            "delta": {"accuracy": -0.01, "equal_opportunity": -0.1},
            "seed_range": {"before": {}, "after": {}, "delta": {}},
            "accuracy_cost": 0.01,
            "verdict": "improved",
            "warnings": [],
            "roc": {"method": "reject_option_classification", "margin": 0.25,
                    "thresholds": {"A": 0.1, "B": 0.4}},
        }
        errs = specs._mitigate_post_check(
            {"mitigation_results.json": json.dumps(payload).encode("utf-8")})
        assert errs == []
        payload["roc"] = {"method": "reject_option_classification", "margin": "wide"}
        errs = specs._mitigate_post_check(
            {"mitigation_results.json": json.dumps(payload).encode("utf-8")})
        assert any("margin" in e for e in errs)

    def test_roc_mode_b_template_entrypoint(self, tmp_path):
        dat = make_synthetic(n_rows=1500, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=3)
        inputs = tmp_path / "data"
        outputs = tmp_path / "outputs"
        inputs.mkdir()
        outputs.mkdir()
        preds.to_csv(inputs / "predictions.csv", index=False)
        (inputs / "config.json").write_text(json.dumps(
            {"mitigation": "reject_option_classification",
             "target_col": "target", "sensitive_col": "group"}), encoding="utf-8")
        (inputs / "flags.json").write_text(json.dumps(
            {"primary_gap": {"metric": "equal_opportunity"}}), encoding="utf-8")
        src = (BASE / "templates" / "threshold_mitigate.py").read_text(encoding="utf-8")
        src = src.replace("/data/", str(inputs) + "/").replace("/outputs/", str(outputs) + "/")
        mod = ModuleType("tm_roc_main")
        exec(compile(src, "threshold_mitigate.py", "exec"), mod.__dict__)
        mod.main()
        out = json.loads((outputs / "mitigation_results.json").read_text(encoding="utf-8"))
        assert out["method"] == "reject_option_classification"
        assert out["verdict"] in ("improved", "mixed", "no_improvement")
        assert out["roc"]["margin"] is not None
        assert out["before"]["equal_opportunity"] is not None
        assert out["after"]["equal_opportunity"] is not None
        buf = json.dumps(out)
        assert "NaN" not in buf and "Infinity" not in buf

    def test_threshold_adjustment_default_unchanged(self):
        tm = self._load_tm()
        dat = make_synthetic(n_rows=1500, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=3)
        res = tm.run_threshold_adjustment(preds)
        assert res["method"] == "threshold_adjustment"
        assert "roc" not in res
        assert set(res["thresholds"]) == {"A", "B"}

    def test_roc_step_through_sandbox_with_raw_column_names(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "roc-step")
        monkeypatch.setenv("SANDBOX_MODE", "local")
        dat = make_synthetic(n_rows=1500, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=3)
        preds["score"] = preds["y_prob"]
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds = preds.drop(columns=["y_prob"])
        cfg = {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
               "score_col": "score", "sensitive_col": "group",
               "mitigation": "reject_option_classification"}
        files = {
            "/data/predictions.csv": preds.to_csv(index=False).encode("utf-8"),
            "/data/config.json": json.dumps(cfg).encode("utf-8"),
            "/data/flags.json": json.dumps(
                {"primary_gap": {"metric": "equal_opportunity"}}).encode("utf-8"),
        }
        ctx = {"files": files, "schema": {}, "target": "truth", "sensitive": "group",
               "excluded": []}
        res = loop.run_step(specs.threshold_mitigate_spec(), ctx, max_retries=0,
                            sandbox_func=sandbox.run)
        assert res.ok, res.stderr
        out = json.loads(res.files["mitigation_results.json"])
        assert out["method"] == "reject_option_classification"
        assert "roc" in out
        assert out["verdict"] in ("improved", "mixed", "no_improvement")
        assert out["before"]["equal_opportunity"] is not None
        buf = json.dumps(out)
        assert "NaN" not in buf and "Infinity" not in buf


def tmp_path_csv(preds):
    import tempfile
    fh = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
    preds.to_csv(fh.name, index=False)
    fh.close()
    from pathlib import Path
    return Path(fh.name)


class TestEqualizedOddsObjective:
    def test_threshold_mitigate_equalized_odds_reduces_fpr_and_tpr_gaps(self):
        tm_path = BASE / "templates" / "threshold_mitigate.py"
        spec = importlib.util.spec_from_file_location("threshold_mitigate_template", tm_path)
        tm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tm)

        rng = np.random.default_rng(42)
        n = 400
        y_true = rng.integers(0, 2, size=n)
        groups = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
        # Group B has shifted-up scores -> higher FPR at 0.5
        prob = np.clip(0.25 + 0.5 * y_true + rng.normal(0, 0.15, size=n), 0.01, 0.99)
        prob[groups == "B"] = np.clip(prob[groups == "B"] + 0.20, 0.01, 0.99)

        thresholds = tm.select_thresholds(y_true, prob, groups, objective="equalized_odds")
        assert set(thresholds.keys()) == {"A", "B"}
        # Group B's threshold should be raised relative to A to curb excess FPR
        assert thresholds["B"] > thresholds["A"]

    def test_mitigate_threshold_adjust_equalized_odds(self, tmp_path):
        dat = make_synthetic(n_rows=600, seed=42)
        data_path = tmp_path / "syn.csv"
        dat.to_csv(data_path, index=False)

        res = M.threshold_adjust(
            str(data_path),
            {"target_col": "target", "sensitive_col": "group", "mitigation_objective": "equalized_odds"},
            "logistic_regression",
        )
        assert res["objective"] == "equalized_odds"
        assert set(res["thresholds"].keys()) == {"A", "B"}
        assert res["after"]["fpr_difference"] is not None
        assert res["after"]["equal_opportunity"] is not None
