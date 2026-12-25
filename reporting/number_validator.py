"""Number validator: guarantees every number in a report is traceable to the
JSON files produced by executed code.

How it works
------------
1. `extract_numbers(report)` pulls every numeric token out of the report text
   (plain numbers and percentages; thousands separators are normalized).
2. `allowed_set(data)` builds the allowed values from all input JSON: every
   number itself, every number rounded to 3 decimals, and the percentage
   equivalent (value * 100). All three are checked with a small tolerance so a
   report may round "0.8672626" to "0.867" or "86.7%".
3. A small, explicit allowlist covers structural (non-measured) numbers:
   section numbers, years, seed values, and split proportions. It stays tiny on
   purpose: the reporter is told to quote only JSON facts, and if it cannot, the
   template report is used instead.

Return value: `unmatched` is a list of the numbers that appear in the report but
in no JSON file and are not on the allowlist. An empty list means the report is
valid.
"""

from __future__ import annotations

import math
import re

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_COMMA_NUM = re.compile(r"\d{1,3}(?:,\d{3})+")

# Explicit structural allowlist (kept deliberately small).
_STRUCTURAL = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,  # section numbers
    42, 43, 44,                     # seeds
    70, 30,                         # split proportions
    500, 1000,                      # sampling caps mentioned in the report
    0.05, 0.10,                     # flagging thresholds (design constants)
}
# days of month so a run date like "2026-09-26" is not flagged
_STRUCTURAL.update(range(1, 32))
_YEARS = set(range(2000, 2101))

RAW_TOL = 0.001
PCT_TOL = 0.06

COST_HEADING = "## Reproducibility & Cost"
COST_HEADER = "| Stage | Model tiers | Prompt tokens | Completion tokens | Est. cost (USD) | Duration (s) |"


def cost_rows(data: dict) -> list[str]:
    """Canonical display values read from persisted per-stage measurements."""
    stages = {}
    for entry in data.get("run_log") or []:
        if entry.get("step") and isinstance(entry.get("stage_totals"), dict):
            stages[entry["step"]] = entry["stage_totals"]
    rows = []
    for stage, values in stages.items():
        cost = values.get("estimated_cost_usd")
        cost_text = "unknown" if cost is None else f"{cost:.6f}"
        tiers = ", ".join(values.get("tiers") or []) or "template"
        prompt = str(values["prompt_tokens"]) if values.get("usage_complete", True) else "unknown"
        completion = str(values["completion_tokens"]) if values.get("usage_complete", True) else "unknown"
        rows.append(f"| {stage} | {tiers} | {prompt} | "
                    f"{completion} | {cost_text} | {values['duration_s']:.3f} |")
    return rows


def _validate_cost_table(text: str, data: dict) -> list[str]:
    if COST_HEADING not in text:
        return []
    if text.count(COST_HEADING) != 1:
        return ["duplicate stage cost table"]
    section = text.split(COST_HEADING, 1)[1].split("\n## ", 1)[0]
    actual = [line.strip() for line in section.splitlines() if line.strip().startswith("|")]
    expected = cost_rows(data)
    # Exact column/stage matching prevents the generic structural allowlist or
    # percentage tolerance from accepting fake counts or sub-cent cost figures.
    if expected and actual == [COST_HEADER, "|---|---|---:|---:|---:|---:|", *expected]:
        return []
    return ["untraceable stage cost table"] if actual or expected else []


def extract_numbers(text: str) -> list[tuple[str, float, bool]]:
    """Return [(token, value, is_percent), ...] for every number in `text`."""
    if not text:
        return []
    text = _COMMA_NUM.sub(lambda m: m.group(0).replace(",", ""), text)
    found: list[tuple[str, float, bool]] = []
    for m in _NUM.finditer(text):
        token = m.group(0)
        start, end = m.span()
        # a number immediately followed by a letter is part of a label or unit
        # token (">50K", "1e5px", "v2") — not a measured number
        if end < len(text) and text[end].isalpha():
            continue
        value = float(token)
        if not math.isfinite(value):
            continue
        is_pct = end < len(text) and text[end] == "%"
        if is_pct and re.match(r"%\s*ci\b", text[end:], re.IGNORECASE):
            # "95% CI" is a confidence-interval label, not a measured percentage.
            continue
        found.append((token, value, is_pct))
    return found


def _walk(value, out: set[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            out.add(float(value))
        return
    if isinstance(value, dict):
        for v in value.values():
            _walk(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _walk(v, out)


def allowed_set(data: dict) -> set[float]:
    """All numeric values from the JSON facts, plus 3-decimal rounding and the
    percentage equivalent (value * 100)."""
    out: set[float] = set()
    _walk(data, out)
    base = list(out)
    for v in base:
        out.add(round(v, 3))
        out.add(round(v * 100.0, 3))
        if v == int(v):
            out.add(float(int(v)))
    return out


def is_structural(value: float) -> bool:
    if int(value) == value:
        # integer structural values (section numbers, seeds, years, split) must
        # match exactly so a fake like 0.9999 is never absorbed by "1".
        return int(value) in _STRUCTURAL or int(value) in _YEARS
    return any(abs(value - s) <= RAW_TOL for s in _STRUCTURAL
               if int(s) != s)


def validate(report_text: str, data: dict) -> list[str]:
    """Return the list of report numbers that are not traceable to `data`.

    `data` should be a dict merging every JSON output of the run (profile,
    model_metrics, group_metrics, shap_summary, flags, mitigation_results,
    config, ingest_report).
    """
    allowed = allowed_set(data)
    unmatched: list[str] = _validate_cost_table(report_text, data)
    for token, value, is_pct in extract_numbers(report_text):
        if is_pct:
            # percentages must always be traceable to a JSON value; the
            # structural allowlist does not apply (that would let a fabricated
            # "accuracy 30%" pass).
            tol = PCT_TOL
            ok = any(abs(value - a) <= PCT_TOL for a in allowed)
        else:
            if is_structural(value):
                continue
            tol = RAW_TOL
            ok = any(abs(value - a) <= tol for a in allowed)
        if not ok:
            unmatched.append(token + ("%" if is_pct else ""))
    return unmatched
