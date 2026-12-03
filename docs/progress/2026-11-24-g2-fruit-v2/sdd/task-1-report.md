# Task 1 report (code part: Steps 3-6 config)

Status: DONE (Steps 1-2, intake/audit, git commit skipped by ruling).

## Implemented
- `ai/prepare_fruit.py`: `"role"` added to `_ALLOWED_SOURCE_KEYS`; `SourceConfig.role: Required[Literal["train","test"]]`; `load_sources_config` reads `role` (absent => "train"), accepts only exact "train"/"test", otherwise `ValueError("<id>.role must be 'train' or 'test', got ...")`. Non-string (1, None, list) also rejected since only exact string equality passes.
- `tests/ai/test_prepare_fruit.py`: `test_load_sources_config_role` (default, train, test, and bad values "holdout", "", 1, None).
- `infra/data/fruit-v2/classes.json`: byte-identical copy of v1 (`cmp` OK).
- `infra/data/fruit-v2/sources.json`: the 4 v1 sources (tfdd_v3, yongbo_liu_v1, tom2024, leaf_fruit_swtt5wy2pr), each with `"role": "train"`. v1 file round-trips byte-identically through json.dumps(indent=2, ensure_ascii=False)+"\n", so formatting is preserved. Loads OK with `load_sources_config`.

## Paths
`raw_dir`/`review_csv` are resolved against `--base-dir` (default cwd) via `_resolve_under_base`, not against the sources file location. So no adjustment needed. They still point at v1 raw dirs (`.scratch/g2-fruit/raw/...`, immutable reuse) and `infra/data/fruit-v1/tom2024-review.csv`. New v2 sources should use `.scratch/g2-fruit-v2/raw/<id>`.

## TDD evidence
RED: `.venv-dev/Scripts/python.exe -m pytest tests/ai/test_prepare_fruit.py -q -p no:cacheprovider -k role`
-> `KeyError: 'role'` at `assert load()["tfdd_v3"]["role"] == "train"`; `1 failed, 63 deselected`.
GREEN: same command -> `1 passed, 63 deselected`.

## Full suite / lint
- `tests/ai/test_prepare_fruit.py`: 63 passed, 1 skipped.
- ruff check: All checks passed. ruff format --check: 2 files already formatted. mypy: no issues in 1 source file.
- Only that test file was run, not the whole repo suite.

## Concerns
- `role` is `Required` in `SourceConfig`; mypy passes, no other constructors of SourceConfig found.
- Nothing yet consumes `role` (later tasks).
