"""Run a full GapFinder audit from the command line.

Usage:
    python scripts/run_audit.py <data.csv> --target income --sensitive sex \
        [--mode train|predictions] [--pred pred_col] [--score score_col] \
        [--positive_label yes] [--exclude fnlwgt native-country] \
        [--run-id my_run] [--format summary|json|markdown] [--fail-on-high-gap] \
        [--no-cache]

Prints the report summary (default), machine-readable JSON, or full markdown
to stdout. Exit codes: 0 = success, 1 = audit failure, 2 = HIGH severity gap
detected when --fail-on-high-gap is set (or CLI usage error). The audit always
runs the sandbox loop; set SANDBOX_MODE=local to use the local emulator (no
remote credentials needed), remote otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import pipeline  # noqa: E402


def _load_json(path: Path) -> dict | None:
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _has_high_gap(flags_data: dict | None) -> bool:
    if not isinstance(flags_data, dict):
        return False
    flags = flags_data.get("flags")
    if not isinstance(flags, list):
        return False
    return any(
        isinstance(item, dict) and str(item.get("severity", "")).upper() == "HIGH"
        for item in flags
    )


def _build_json_payload(res, flags_data: dict | None) -> dict:
    flags_list = (
        flags_data["flags"]
        if isinstance(flags_data, dict) and isinstance(flags_data.get("flags"), list)
        else []
    )
    warnings_list = (
        flags_data["warnings"]
        if isinstance(flags_data, dict) and isinstance(flags_data.get("warnings"), list)
        else []
    )
    primary_gap = flags_data.get("primary_gap") if isinstance(flags_data, dict) else None
    return {
        "run_id": res.run_id,
        "ok": bool(res.ok),
        "report_path": str(res.run_dir / "report.md") if res.run_dir is not None else None,
        "report_source": res.report_source,
        "duration_s": round(float(res.duration_s), 3),
        "token_usage": res.token_usage,
        "has_high_gap": _has_high_gap(flags_data),
        "primary_gap": primary_gap,
        "flags": flags_list,
        "warnings": warnings_list,
    }


def _read_markdown_report(res) -> str:
    if res.report_md:
        return res.report_md
    if res.run_dir is not None:
        report_path = res.run_dir / "report.md"
        if report_path.exists():
            return report_path.read_text(encoding="utf-8")
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="path to the dataset CSV")
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--sensitive",
        nargs="+",
        required=True,
        help="1 or 2 sensitive attribute columns (2 columns create composite 'A | B' groups)",
    )
    parser.add_argument("--mode", choices=["train", "predictions"], default="train")
    parser.add_argument("--pred", default=None)
    parser.add_argument("--score", default=None)
    parser.add_argument("--positive_label", default=None)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--demo", action="store_true", help="save report to outputs/demo_latest")
    parser.add_argument("--agentic", action="store_true",
                        help="run the generate->repair->template loop per step "
                             "(default is the fast, deterministic template path)")
    parser.add_argument(
        "--format",
        choices=["summary", "json", "markdown"],
        default="summary",
        help="output format written to stdout (default: summary)",
    )
    parser.add_argument(
        "--fail-on-high-gap",
        action="store_true",
        help="exit with code 2 if flags.json contains any HIGH severity gap",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass the profile/baseline content-addressed cache",
    )
    args = parser.parse_args(argv)

    if len(args.sensitive) > 2:
        parser.error("--sensitive accepts at most 2 columns")
    if len(args.sensitive) == 2 and args.sensitive[0] == args.sensitive[1]:
        parser.error("--sensitive columns must be distinct")

    sensitive_val = args.sensitive[0] if len(args.sensitive) == 1 else list(args.sensitive)

    cfg = {
        "mode": args.mode,
        "target_col": args.target,
        "sensitive_col": sensitive_val,
        "exclude_columns": list(args.exclude),
    }
    if args.mode == "predictions":
        cfg.update({"pred_col": args.pred, "score_col": args.score,
                    "positive_label": args.positive_label})

    res = pipeline.run_audit(args.data, cfg, run_id=args.run_id,
                             template_mode=not args.agentic,
                             use_cache=not args.no_cache)
    if not res.ok:
        print(f"audit failed: {res.error}", file=sys.stderr)
        return 1

    flags_data = _load_json(res.run_dir / "flags.json") if res.run_dir is not None else None

    if args.format == "json":
        print(json.dumps(_build_json_payload(res, flags_data), indent=2, allow_nan=False))
    elif args.format == "markdown":
        md = _read_markdown_report(res)
        print(md, end="" if md.endswith("\n") else "\n")
    else:
        print(f"run_id:   {res.run_id}")
        print(f"report:   {res.run_dir / 'report.md'}")
        print(f"source:   {res.report_source}")
        print(f"duration: {res.duration_s:.1f}s")
        print(f"tokens:   {res.token_usage}")

    if args.fail_on_high_gap and _has_high_gap(flags_data):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())