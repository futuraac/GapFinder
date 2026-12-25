# Reliability (offline, template-fallback path)

Measured: 10 full pipeline runs on `data/toy.csv` in local sandbox
mode with no LLM credentials, so every step uses the guaranteed fallback.

| Metric | Value |
|---|---|
| Runs completed | 10 / 10 |
| Success rate | 100% |
| Template fallback rate | 100% |
| Repair rate (live-model measure; offline run reports fallback) | 0% |
| Generated-code rate (offline: 0) | 0% |
| Mean runtime | 23.2 s |
| Runtime range | 22.8–23.7 s |
| Reports passing the number validator | 10 / 10 |
| Mean token cost per run (offline: 0) | 0 |

Offline run (no NEBIUS_API_KEY): every step uses the known-good template fallback, which is the demo-day guarantee. Repair rate is measured against a live model; this run measures the fallback path.

## Running the live `--agentic` benchmark

To measure real-world `generated` (pass@1), `repaired` (pass@3), and `template`
fallback rates across datasets against live LLM credentials:

```bash
export LLM_API_KEY="your-api-key"   # or NEBIUS_API_KEY / provider-specific key
export SANDBOX_MODE="local"
python scripts/reliability.py --agentic --runs 5 \
  --datasets data/toy.csv:target:group data/credit.csv:default:sex
```

- `--agentic`: enables the generate -> repair -> template loop (`template_mode=False`).
- `--datasets`: accepts one or more `path` or `path:target:sensitive` specs (defaults to `--data` with `--target` and `--sensitive`).
- Output includes per-dataset and total `generated` / `repaired` / `template` counts, mean tokens per run, and number-validator pass rate.

Run ids: rel_01, rel_02, rel_03, rel_04, rel_05, rel_06, rel_07, rel_08, rel_09, rel_10.
