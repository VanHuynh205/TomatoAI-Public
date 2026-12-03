# Task 5 (Steps 1-4) report

Status: DONE. Steps 5 (build, smoke) not run, per ruling.

## Changes
- docs/progress/2026-11-20-g2-fruit/fruit_colab.py: constants to v2 (RUN_ID/SEED g2-fruit-v2, WORKDIR, BUNDLE_DIR, NOTEBOOK_PATH, REPORT_DIR, classes path fruit-v2, docstring). New top-level `ratio` and `fruit_metrics(records, classes)` (existing keys + macro_group_recall_fruit + per-class test_groups, group_recall). `_EVAL_SCRIPT` is now `_EVAL_SCRIPT_TEMPLATE` with `__FRUIT_METRICS__` replaced by `inspect.getsource(ratio)` + `inspect.getsource(fruit_metrics)`; script starts with `from __future__ import annotations` so annotations stay lazy. Script calls `**fruit_metrics(records, classes)`; old inline block and local ratio removed.
- tests/ai/test_fruit_colab.py: registration test expects v2; new test_eval_group_recall_weights_each_group_once (recall 10/11, group_recall 0.5, test_groups 2, empty class None, macro 0.75).
- group_recall uses prediction == c and status == "ok" (same as recall; uncertain rows have prediction "uncertain").

## TDD
RED: 2 failed, 9 passed (registration test; AttributeError no fruit_metrics). GREEN: 11 passed.

## Checks
ruff check + format --check clean (one import-sort autofix), mypy --follow-imports=silent clean. Rendered script parses (ast), contains fruit_metrics, no leftover placeholder. Notebook compile test passes.

## Concerns
- Rendered eval script not executed on Colab/GPU; only parsed and the shared function unit-tested.
- Embedded source uses `defaultdict` and `Any`/`Sequence` names: defaultdict imported in script (already was); annotations lazy.
- by_source/other values unchanged by construction; no golden-output diff run.
