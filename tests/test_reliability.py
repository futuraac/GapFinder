"""Unit tests for scripts/reliability.py (--agentic, --datasets, and summary table)."""

from __future__ import annotations

import os
from pathlib import Path

from agent import pipeline
from reporting import number_validator
from reporting import report as report_mod
from scripts import reliability


def test_parse_dataset_spec_handles_plain_and_colon_specs():
    assert reliability._parse_dataset_spec("data/toy.csv", "target", "group") == (
        "data/toy.csv",
        "target",
        "group",
    )
    assert reliability._parse_dataset_spec(
        "data/credit.csv:default:sex", "target", "group"
    ) == ("data/credit.csv", "default", "sex")
    assert reliability._parse_dataset_spec(
        r"C:\tmp\toy.csv", "target", "group"
    ) == (r"C:\tmp\toy.csv", "target", "group")


def test_agentic_and_datasets_summary_table(tmp_path: Path, monkeypatch, capsys):
    seen_calls: list[dict] = []

    def fake_run_audit(data_path, cfg, *, run_id=None, template_mode=None, **kwargs):
        seen_calls.append(
            {
                "data_path": str(data_path),
                "cfg": dict(cfg),
                "run_id": run_id,
                "template_mode": template_mode,
            }
        )
        run_dir = tmp_path / (run_id or "run")
        run_dir.mkdir(parents=True, exist_ok=True)
        return pipeline.RunResult(
            run_id=run_id or "run",
            ok=True,
            run_dir=run_dir,
            steps=[
                {"step": "profile", "ok": True, "source": "generated"},
                {"step": "baseline", "ok": True, "source": "repaired"},
                {"step": "group_metrics", "ok": True, "source": "template"},
            ],
            report_md="# Report",
            report_source="template",
            token_usage={"calls": 2, "prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
        )

    monkeypatch.setenv("NEBIUS_API_KEY", "dummy-key-for-test")
    monkeypatch.setattr(pipeline, "run_audit", fake_run_audit)
    monkeypatch.setattr(report_mod, "load_facts", lambda rd: {})
    monkeypatch.setattr(number_validator, "validate", lambda md, merged: [])

    out_md = tmp_path / "reliability.md"
    rc = reliability.main(
        [
            "--agentic",
            "--runs",
            "2",
            "--datasets",
            "data/toy.csv:target:group",
            "data/credit.csv:default:sex",
            "--out",
            str(out_md),
        ]
    )
    assert rc == 0
    # --agentic must not strip NEBIUS_API_KEY and must pass template_mode=False
    assert os.environ.get("NEBIUS_API_KEY") == "dummy-key-for-test"
    assert len(seen_calls) == 4
    assert all(c["template_mode"] is False for c in seen_calls)
    assert seen_calls[0]["cfg"]["target_col"] == "target"
    assert seen_calls[2]["cfg"]["target_col"] == "default"
    assert seen_calls[2]["cfg"]["sensitive_col"] == "sex"

    stdout = capsys.readouterr().out
    assert "Generated (pass@1)" in stdout
    assert "Repaired (pass@3)" in stdout
    assert "Validator pass rate" in stdout
    assert "toy.csv" in stdout
    assert "credit.csv" in stdout

    written = out_md.read_text(encoding="utf-8")
    assert "Generated (pass@1)" in written
    assert "Running the live `--agentic` benchmark" in written


def test_offline_default_uses_template_mode_true(tmp_path: Path, monkeypatch):
    seen_template_modes: list[bool | None] = []

    def fake_run_audit(data_path, cfg, *, run_id=None, template_mode=None, **kwargs):
        seen_template_modes.append(template_mode)
        run_dir = tmp_path / (run_id or "run")
        run_dir.mkdir(parents=True, exist_ok=True)
        return pipeline.RunResult(
            run_id=run_id or "run",
            ok=True,
            run_dir=run_dir,
            steps=[{"step": "profile", "ok": True, "source": "template"}],
            report_md="# Report",
            report_source="template",
            token_usage={"calls": 0, "total_tokens": 0},
        )

    monkeypatch.setenv("NEBIUS_API_KEY", "should-be-cleared")
    monkeypatch.setattr(pipeline, "run_audit", fake_run_audit)
    monkeypatch.setattr(report_mod, "load_facts", lambda rd: {})
    monkeypatch.setattr(number_validator, "validate", lambda md, merged: [])

    rc = reliability.main(["--runs", "1", "--out", str(tmp_path / "rel.md")])
    assert rc == 0
    assert "NEBIUS_API_KEY" not in os.environ
    assert seen_template_modes == [True]
