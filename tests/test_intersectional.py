"""Tests for intersectional subgroup auditing (Issue #21)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import config, pipeline
from scripts import run_audit
from ui import data_utils

BASE = Path(__file__).resolve().parent.parent


def _make_intersectional_df(
    *,
    small_cell_n: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    # Three large cells (>= 80 each) + one small intersectional cell (< 30).
    cells = [
        ("Female", "young", 100, 0.70),
        ("Female", "senior", small_cell_n, 0.25),
        ("Male", "young", 100, 0.75),
        ("Male", "senior", 100, 0.55),
    ]
    for sex, age_group, count, pos_rate in cells:
        for i in range(count):
            score = float(rng.normal(loc=0.7 if rng.random() < pos_rate else 0.3, scale=0.15))
            y = int(score >= 0.5)
            rows.append(
                {
                    "sex": sex,
                    "age_group": age_group,
                    "feature_x": score + float(rng.normal(0, 0.05)),
                    "feature_y": float(rng.normal(0, 1)),
                    "target": y,
                    "pred": int(score >= 0.5),
                    "score": float(np.clip(score, 0.0, 1.0)),
                }
            )
    return pd.DataFrame(rows)


class TestIntersectionalAuditing:
    @pytest.fixture
    def offline_env(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path / "outputs")
        monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
        monkeypatch.setenv("SANDBOX_MODE", "local")

    def test_pipeline_mode_a_composite_groups_and_small_cell_guard(
        self, offline_env, tmp_path
    ):
        df = _make_intersectional_df(small_cell_n=12, seed=7)
        csv_path = tmp_path / "intersectional.csv"
        df.drop(columns=["pred", "score"]).to_csv(csv_path, index=False)

        res = pipeline.run_audit(
            csv_path,
            {
                "mode": "train",
                "target_col": "target",
                "sensitive_col": ["sex", "age_group"],
            },
            run_id="intersectional_a",
        )
        assert res.ok, res.error
        assert res.run_dir is not None

        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert set(gm["groups"]) == {
            "Female | young",
            "Female | senior",
            "Male | young",
            "Male | senior",
        }
        assert 0 < gm["groups"]["Female | senior"]["n"] < 30
        assert any(
            "unreliable_group" in w and "Female | senior" in w
            for w in gm.get("warnings", [])
        )

    def test_pipeline_mode_b_composite_groups(self, offline_env, tmp_path):
        df = _make_intersectional_df(small_cell_n=15, seed=11)
        csv_path = tmp_path / "intersectional_b.csv"
        df.to_csv(csv_path, index=False)

        res = pipeline.run_audit(
            csv_path,
            {
                "mode": "predictions",
                "target_col": "target",
                "pred_col": "pred",
                "score_col": "score",
                "sensitive_col": ["sex", "age_group"],
            },
            run_id="intersectional_b",
        )
        assert res.ok, res.error
        assert res.run_dir is not None

        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert "Female | senior" in gm["groups"]
        assert gm["groups"]["Female | senior"]["n"] == 15
        assert any(
            "unreliable_group" in w and "Female | senior" in w
            for w in gm.get("warnings", [])
        )

    def test_cli_sensitive_accepts_one_or_two_columns(self, tmp_path, monkeypatch):
        seen_cfgs = []

        def fake_run_audit(data, cfg, **kwargs):
            seen_cfgs.append(cfg)
            return pipeline.RunResult(run_id="cli_test", ok=True, run_dir=tmp_path)

        monkeypatch.setattr(pipeline, "run_audit", fake_run_audit)
        (tmp_path / "flags.json").write_text("{}", encoding="utf-8")

        rc1 = run_audit.main(
            [str(tmp_path / "d.csv"), "--target", "target", "--sensitive", "sex"]
        )
        assert rc1 == 0
        assert seen_cfgs[0]["sensitive_col"] == "sex"

        rc2 = run_audit.main(
            [str(tmp_path / "d.csv"), "--target", "target", "--sensitive", "sex", "age_group"]
        )
        assert rc2 == 0
        assert seen_cfgs[1]["sensitive_col"] == ["sex", "age_group"]

        with pytest.raises(SystemExit):
            run_audit.main(
                [str(tmp_path / "d.csv"), "--target", "target", "--sensitive", "a", "b", "c"]
            )
        with pytest.raises(SystemExit):
            run_audit.main(
                [str(tmp_path / "d.csv"), "--target", "target", "--sensitive", "sex", "sex"]
            )

    def test_ui_collect_config_secondary_sensitive(self):
        cols = ["target", "sex", "age_group", "income"]
        cfg1, err1 = data_utils.collect_config(
            "train", cols, target_col="target", sensitive_col="sex"
        )
        assert err1 is None
        assert cfg1["sensitive_col"] == "sex"

        cfg2, err2 = data_utils.collect_config(
            "train",
            cols,
            target_col="target",
            sensitive_col="sex",
            secondary_sensitive_col="age_group",
        )
        assert err2 is None
        assert cfg2["sensitive_col"] == ["sex", "age_group"]

        _, err_dup = data_utils.collect_config(
            "train",
            cols,
            target_col="target",
            sensitive_col="sex",
            secondary_sensitive_col="sex",
        )
        assert err_dup is not None

        _, err_three = data_utils.collect_config(
            "train",
            cols,
            target_col="target",
            sensitive_col=["sex", "age_group", "income"],
        )
        assert err_three is not None

    def test_ui_html_has_secondary_sensitive_selector(self):
        html = (BASE / "ui_server" / "static" / "index.html").read_text(encoding="utf-8")
        assert 'id="sensitive-secondary"' in html
