# Task 2 report: cross-source near-duplicate grouping

Status: DONE

## What changed

- `ai/prepare_fruit.py`
  - New `dhash64(image) -> int`. Pillow only: grayscale, resize to 9×8 (LANCZOS), bit = `pixel[x] > pixel[x+1]`, 64-bit int, row-major.
  - New `cross_source_duplicate_groups(records, *, max_hamming=6) -> dict[str, str]`, placed right after `_cluster_physical_scenes`.
    - Unit of comparison: distinct `(source, scene_image_path)`. Records with `scene_image_path is None` are skipped. Each path is decoded and hashed once (`_open_regular_file` + `_decode_rgb`, same as `_sift_extract`).
    - Candidates: bucket by `hash >> 48` (exact top 16 bits), then different source only, then Hamming `<= max_hamming`, then `_verify_sift_homography(f1, f2, bf, min_inliers=15)` on features from `_sift_extract(path, nfeatures=500)`. These are the same calls and parameters `_cluster_physical_scenes` uses. SIFT features are cached per path. `cv2` is imported only when a candidate pair reaches SIFT.
    - Merge: union-find over group names, transitive. The root is always the `min()` name, so the merged name is `min()` of the component. Iteration is over sorted keys and sorted buckets, so the result is deterministic.
    - Returns only groups whose name changes. Callers apply `remap.get(g, g)`.
    - `# shortcut:` comment on the bucket line states that pairs differing in the top 16 bits are missed.
  - `run_build`: after `if scene_cluster: _cluster_physical_scenes(fruit_records)`, calls `cross_source_duplicate_groups(fruit_records)` and remaps every record's `.group`. This happens before `effective_forced` and row building. The call is unconditional (not gated on `scene_cluster`), because cross-source leakage matters either way.
- `tests/ai/test_prepare_fruit.py`
  - Helper `_textured_scene(seed, mirror=False)`: horizontal gradient (stable dHash under crop/resize) plus 300 random blobs from `random.Random(seed)` (SIFT keypoints).
  - `test_dhash_stable_under_resize_and_jpeg`: 640×640 vs 320×320 JPEG q70 has Hamming `<= 6`; mirrored different-content image has Hamming `> 6`.
  - `test_cross_source_duplicates_share_group`: A in `s_train` (group `s_train:scene:zzz`) and a 90% center crop of A in `s_test` (`s_test:scene:aaa`) end in `s_test:scene:aaa` (the `min()`). B (different blobs, same gradient, so same dHash bucket and Hamming 0) stays `s_train:scene:bbb`, so the SIFT gate is what rejects it. A record with `scene_image_path=None` keeps its group.

Prototype check before writing the test (3 seeds): crop Hamming 0, SIFT pass for crop, SIFT fail for B in all 3.

## TDD evidence

RED (`-k "dhash or cross_source"`, before implementation):
```
E       ImportError: cannot import name 'cross_source_duplicate_groups' from 'ai.prepare_fruit'
FAILED tests/ai/test_prepare_fruit.py::test_dhash_stable_under_resize_and_jpeg
FAILED tests/ai/test_prepare_fruit.py::test_cross_source_duplicates_share_group
2 failed, 64 deselected in 4.43s
```

GREEN:
```
2 passed, 64 deselected in 4.38s
```

Full file: `65 passed, 1 skipped in 5.18s`. The skip is the existing `os.symlink not available` test at line 555, unrelated.

## Lint / types

- `ruff check ai/prepare_fruit.py tests/ai/test_prepare_fruit.py`: All checks passed.
- `ruff format --check` on both: 2 files already formatted.
- `mypy --follow-imports=silent ai/prepare_fruit.py`: Success, no issues.

## Self-review

- Same-source groups are never pre-merged. A single scene path that carries several groups inside one source (possible after per-(source, class) clustering) is only merged when it matches a scene of another source; then all groups of both scenes join one component. That is the intended leak-proof behaviour.
- No class restriction: a cross-source duplicate with different class labels still shares a group. That matches the brief (split unit, not label).
- No new dependency. No git (repo is not a git repo).

## Concerns

- Cost: `run_build` now decodes every distinct scene image once more for dHash, even when `scene_cluster` is False. SIFT runs only on candidate pairs. Within one bucket the comparison is quadratic; a bucket with very many same-top-bits images (e.g. near-uniform backgrounds) could be slow on real data. Not measured on the real v2 raw set.
- Top-16-bit bucketing misses near-duplicates whose hash differs in those bits (documented shortcut).
- No `run_build`-level test with two real sources; the existing `run_build` test passes unchanged. Task 3 is expected to cover the end-to-end split.

## Fix round 1

### Changes

1. Opt-in gating (fixes finding 1, v1 reproducibility).
   - `run_build` takes a new keyword `cross_source_dedupe: bool = False`. `cross_source_duplicate_groups` and the group remap run only when it is True.
   - The CLI `build` subcommand has `--cross-source-dedupe` (store_true), passed through as `cross_source_dedupe=args.cross_source_dedupe`.
   - `test_run_build_writes_atomic_zips_and_hashes` now monkeypatches `cross_source_duplicate_groups` with a spy. With default arguments the spy is never called (`dedupe_calls == []`). A second `run_build` on the same fixture with `cross_source_dedupe=True` calls it exactly once with a non-empty record list. All of the test's earlier assertions on the default bundle still hold.
2. Pigeonhole bucketing (fixes finding 2).
   - Each distinct `(source, scene_image_path)` now goes into 4 buckets keyed `(chunk_index, 16-bit chunk value)`, for chunks 0..3 from the top of the hash. Cross-source pairs from all buckets go into one de-duplicated `set`. Bucket members are appended in sorted key order, so each pair always has the same orientation. Pairs are then processed in sorted order (`source`, `str(path)` for both sides), which keeps the output deterministic. The Hamming and SIFT checks are unchanged and run once per pair.
   - New `# shortcut:` comment: pigeonhole over 4×16-bit chunks finds every pair with Hamming <= 3. Pairs with Hamming 4–6 whose flipped bits touch all 4 chunks are missed.
   - New test `test_cross_source_candidates_found_when_top_chunk_differs`. It monkeypatches `dhash64` so A (640 px) and its 90% crop (576 px) get hashes that differ by exactly bit 60, which is in the top 16 bits. It asserts the two groups merge to the `min()` name: `{"s_train:g2": "s_test:g1"}`. SIFT runs on the real images.

### Evidence that the new test targets the old bug

I temporarily set `for chunk in range(1)`, which buckets on the top 16 bits only, the same as the old behaviour, and ran `-k top_chunk`:
```
E       AssertionError: assert {} == {'s_train:g2': 's_test:g1'}
1 failed, 66 deselected in 4.10s
```
Then I restored `range(4)` and confirmed it with grep (`2236:        for chunk in range(4):`).

### Commands and output

```
.venv-dev/Scripts/python.exe -m pytest tests/ai/test_prepare_fruit.py -q -p no:cacheprovider -k "dhash or cross_source"
3 passed, 64 deselected in 4.38s

.venv-dev/Scripts/python.exe -m pytest tests/ai/test_prepare_fruit.py -q -p no:cacheprovider
66 passed, 1 skipped in 5.09s        (skip = existing os.symlink test, line 555)

.venv-dev/Scripts/python.exe -m ruff check ai/prepare_fruit.py tests/ai/test_prepare_fruit.py
All checks passed!

.venv-dev/Scripts/python.exe -m ruff format --check ai/prepare_fruit.py tests/ai/test_prepare_fruit.py
2 files already formatted

.venv-dev/Scripts/python.exe -m mypy --follow-imports=silent ai/prepare_fruit.py
Success: no issues found in 1 source file
```

### Remaining concerns

- Every scene now appears in 4 buckets. Total candidate work grows with the size of the largest chunk buckets. Images with near-uniform content (many identical chunks) could still create big buckets. Run time on the real v2 raw set has not been measured.
- `--cross-source-dedupe` is off by default. The v2 build command (Task 3 or later) must pass it explicitly, or test-boundary leakage protection is not active.
