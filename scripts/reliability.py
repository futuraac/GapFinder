"""Reliability measurement: run the full pipeline N times and record how often
each safety net engages.

By default this runs offline in template mode (`SANDBOX_MODE=local`,
`template_mode=True`), exercising the guaranteed template fallback path.
Pass `--agentic` with live LLM credentials to benchmark real-world
`generated` (pass@1), `repaired` (pass@3), and `template` fallback rates.

Usage:
    python scripts/reliability.py [--runs 10] [--data data/toy.csv] \
        [--target target] [--sensitive group] \
        [--datasets data/toy.csv:target:group data/credit.csv:default:sex] \
        [--agentic] [--out docs/reliability.md]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("SANDBOX_MODE", "local")

from agent import pipeline  # noqa: E402


def _parse_dataset_spec(
    spec: str, default_target: str, default_sensitive: str
) -> tuple[str, str, str]:
    """Parse 'path' or 'path:target:sensitive' (preserving Windows drive prefixes)."""
    parts = spec.rsplit(":", 2)
    if len(parts) == 3 and parts[0] and not (len(parts[0]) == 1 and parts[0].isalpha()):
        return parts[0], parts[1] or default_target, parts[2] or default_sensitive
    return spec, default_target, default_sensitive


def _format_summary_table(per_dataset: list[dict], totals: dict) -> str:
    lines = [
        "| Dataset | Runs | Generated (pass@1) | Repaired (pass@3) | Template | Mean tokens | Validator pass rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds in per_dataset:
        sc = ds["source_counts"]
        lines.append(
            f"| `{ds['dataset']}` | {ds['runs_succeeded']} / {ds['runs']} | "
            f"{sc['generated']} | {sc['repaired']} | {sc['template']} | "
            f"{ds['mean_tokens']} | {ds['validator_pass_rate']:.0%} |"
        )
    if len(per_dataset) > 1:
        sc = totals["source_counts"]
        lines.append(
            f"| **Total** | **{totals['runs_succeeded']} / {totals['runs']}** | "
            f"**{sc['generated']}** | **{sc['repaired']}** | **{sc['template']}** | "
            f"**{totals['mean_tokens']}** | **{totals['validator_pass_rate']:.0%}** |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--data", default=str(ROOT / "data" / "toy.csv"))
    parser.add_argument("--target", default="target")
    parser.add_argument("--sensitive", default="group")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="one or more dataset specs ('path' or 'path:target:sensitive')",
    )
    parser.add_argument(
        "--agentic",
        action="store_true",
        help="run the live LLM generate->repair->template loop (template_mode=False)",
    )
    parser.add_argument("--out", default=str(ROOT / "docs" / "reliability.md"))
    args = parser.parse_args(argv)

    if not args.agentic:
        os.environ.pop("NEBIUS_API_KEY", None)

    raw_specs = args.datasets if args.datasets else [args.data]
    datasets = [_parse_dataset_spec(s, args.target, args.sensitive) for s in raw_specs]

    from reporting import number_validator
    from reporting import report as report_mod

    per_dataset: list[dict] = []
    all_sources = {"generated": 0, "repaired": 0, "template": 0}
    all_durations: list[float] = []
    all_run_ids: list[str] = []
    all_success = 0
    all_runs = 0
    all_steps = 0
    all_tokens = 0
    all_token_calls = 0
    all_valid = 0

    for ds_idx, (data_path, target_col, sensitive_col) in enumerate(datasets, start=1):
        cfg = {"mode": "train", "target_col": target_col, "sensitive_col": sensitive_col}
        ds_sources = {"generated": 0, "repaired": 0, "template": 0}
        ds_success = 0
        ds_tokens = 0
        ds_valid = 0
        ds_steps = 0

        for i in range(args.runs):
            prefix = f"rel_d{ds_idx}_" if len(datasets) > 1 else "rel_"
            rid = f"{prefix}{i + 1:02d}"
            t0 = time.monotonic()
            res = pipeline.run_audit(
                data_path,
                cfg,
                run_id=rid,
                template_mode=not args.agentic,
            )
            dur = time.monotonic() - t0
            all_durations.append(dur)
            all_run_ids.append(rid)
            all_runs += 1
            if res.ok:
                ds_success += 1
                all_success += 1
                for step in res.steps:
                    src = step.get("source", "generated")
                    if src not in ds_sources:
                        ds_sources[src] = 0
                        all_sources[src] = all_sources.get(src, 0)
                    ds_sources[src] += 1
                    all_sources[src] += 1
                    ds_steps += 1
                    all_steps += 1
                ds_tokens += res.token_usage.get("total_tokens", 0)
                all_tokens += res.token_usage.get("total_tokens", 0)
                all_token_calls += res.token_usage.get("calls", 0)
                facts = report_mod.load_facts(res.run_dir)
                merged = {"config": cfg, **facts}
                if not number_validator.validate(res.report_md, merged):
                    ds_valid += 1
                    all_valid += 1
            else:
                print(f"run {rid} FAILED: {res.error}", file=sys.stderr)

        per_dataset.append(
            {
                "dataset": Path(data_path).name,
                "runs": args.runs,
                "runs_succeeded": ds_success,
                "source_counts": ds_sources,
                "mean_tokens": round(ds_tokens / args.runs, 1) if args.runs else 0.0,
                "validator_pass_rate": round(ds_valid / args.runs, 4) if args.runs else 0.0,
            }
        )

    mean_dur = sum(all_durations) / len(all_durations) if all_durations else 0.0
    repair_rate = all_sources["repaired"] / all_steps if all_steps else 0.0
    fallback_rate = all_sources["template"] / all_steps if all_steps else 0.0
    generated_rate = all_sources["generated"] / all_steps if all_steps else 0.0
    validator_pass_rate = all_valid / all_runs if all_runs else 0.0
    mean_tokens = round(all_tokens / all_runs, 1) if all_runs else 0.0

    rows = {
        "mode": "agentic" if args.agentic else "offline",
        "runs": all_runs,
        "success_rate": all_success / all_runs if all_runs else 0.0,
        "runs_succeeded": all_success,
        "source_counts": all_sources,
        "repair_rate": round(repair_rate, 4),
        "template_fallback_rate": round(fallback_rate, 4),
        "generated_rate": round(generated_rate, 4),
        "validator_pass_rate": round(validator_pass_rate, 4),
        "mean_runtime_s": round(mean_dur, 1),
        "min_runtime_s": round(min(all_durations), 1) if all_durations else 0,
        "max_runtime_s": round(max(all_durations), 1) if all_durations else 0,
        "mean_tokens": mean_tokens,
        "mean_token_cost": round(all_tokens / all_token_calls, 1) if all_token_calls else 0,
        "reports_passing_validator": all_valid,
        "per_dataset": per_dataset,
        "run_ids": all_run_ids,
        "note": (
            "Agentic run (live LLM codegen + repair + template fallback)."
            if args.agentic
            else "Offline run (no NEBIUS_API_KEY): every step uses the known-good "
            "template fallback, which is the demo-day guarantee. Repair rate is "
            "measured against a live model; this run measures the fallback path."
        ),
    }

    summary_table = _format_summary_table(per_dataset, rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_markdown(rows, summary_table), encoding="utf-8")
    print(summary_table)
    print()
    print(json.dumps({k: v for k, v in rows.items() if k != "run_ids"}, indent=2))
    print(f"\nwrote {out}")
    return 0


def _markdown(r: dict, summary_table: str = "") -> str:
    mode_label = (
        "agentic, live LLM path" if r.get("mode") == "agentic" else "offline, template-fallback path"
    )
    table = summary_table or _format_summary_table(r.get("per_dataset") or [], r)
    return f"""# Reliability ({mode_label})

Measured: {r['runs']} full pipeline runs in local sandbox mode ({r.get('mode', 'offline')}).

## Summary by dataset

{table}

## Overall metrics

| Metric | Value |
|---|---|
| Runs completed | {r['runs_succeeded']} / {r['runs']} |
| Success rate | {r['success_rate']:.0%} |
| Generated-code rate (pass@1) | {r['generated_rate']:.0%} |
| Repair rate (pass@3) | {r['repair_rate']:.0%} |
| Template fallback rate | {r['template_fallback_rate']:.0%} |
| Mean runtime | {r['mean_runtime_s']} s |
| Runtime range | {r['min_runtime_s']}–{r['max_runtime_s']} s |
| Reports passing the number validator | {r['reports_passing_validator']} / {r['runs']} ({r['validator_pass_rate']:.0%}) |
| Mean tokens per run | {r['mean_tokens']} |

{r['note']}

## Running the live `--agentic` benchmark

To measure real-world `generated` (pass@1), `repaired` (pass@3), and `template`
fallback rates against live LLM credentials:

```bash
export LLM_API_KEY="your-api-key"   # or NEBIUS_API_KEY / provider-specific key
export SANDBOX_MODE="local"
python scripts/reliability.py --agentic --runs 5 \\
  --datasets data/toy.csv:target:group data/credit.csv:default:sex
```

Run ids: {', '.join(r['run_ids'])}.
"""


if __name__ == "__main__":
    sys.exit(main())
