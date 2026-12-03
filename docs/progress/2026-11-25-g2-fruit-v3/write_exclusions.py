"""Turn Task 6 visual decisions into exclusion CSVs (plan v3, Task 6).

Usage: .venv-dev\\Scripts\\python.exe -I write_exclusions.py <packs_dir> <decisions.txt> <out_dir>
<packs_dir> is the output of make_review_packs.py (one index.csv per pack).
Decision lines: "<pack> <sheet> | <exclude cells> | <uncertain cells> [| <keep cells>]".
"*" in the exclude field excludes every cell not listed as uncertain/keep.
Mold exclude cells carry a reason code: L=license_unclear, M=multi_fruit, P=not_photo.
Writes one CSV per pack with every reviewed image (keep rows included for audit).
"""
import csv, sys
from collections import Counter
from pathlib import Path

PACKS, DECISIONS, OUT = (Path(a) for a in sys.argv[1:4])
# pack -> (output csv name, default exclude reason, uncertain reason)
CONFIG = {
    "eb-1501": ("eb-1501", "calyx_only", "eb_lesion_unclear"),
    "eb-field": ("eb-tom2024", "not_eb_morphology", "eb_lesion_unclear"),
    "ber-1501": ("ber-1501", None, "ber_secondary_or_unclear"),
    "mold-roboflow": ("mold-roboflow", None, "mold_not_visible"),
    "mold-yongbo": ("mold-yongbo", None, "mold_not_visible"),
}
CODES = {"L": "license_unclear", "M": "multi_fruit", "P": "not_photo"}
# tfdd_v3 cells in eb-field are one rotted fruit repeated; keep a specific reason.
TFDD_UNCERTAIN = "possible_late_blight"

decided: dict[tuple[str, int], dict[int, tuple[str, str]]] = {}
for line in DECISIONS.read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    head, *fields = (f.strip() for f in line.split("|"))
    pack, sheet = head.split()
    if pack not in CONFIG:  # ber-1501-sample is stats only
        continue
    _, ex_reason, unc_reason = CONFIG[pack]
    excl, unc = fields[0], fields[1]
    keep = fields[2] if len(fields) > 2 else ""
    cells: dict[int, tuple[str, str]] = {}
    for tok in unc.split():
        cells[int(tok)] = ("uncertain", unc_reason)
    for tok in keep.split():
        cells[int(tok)] = ("keep", "")
    if excl != "*":
        for tok in excl.split():
            num, _, code = tok.partition(":")
            reason = CODES[code] if code else ex_reason
            assert reason, f"missing reason: {line}"
            assert int(num) not in cells, f"cell listed twice: {line}"
            cells[int(num)] = ("exclude", reason)
    decided[(pack, int(sheet))] = {"*": excl == "*", **cells}  # type: ignore[dict-item]

OUT.mkdir(parents=True, exist_ok=True)
for pack, (name, ex_reason, _) in CONFIG.items():
    rows = list(csv.DictReader(open(PACKS / pack / "index.csv", encoding="utf-8")))
    sheets = {int(r["sheet"]) for r in rows}
    missing = sheets - {s for p, s in decided if p == pack}
    assert not missing, f"{pack}: sheets without decisions {sorted(missing)}"
    counts: Counter[tuple[str, str]] = Counter()
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "original_sha256", "decision", "reason", "sheet", "cell", "reviewer"])
        for r in rows:
            sheet, cell = int(r["sheet"]), int(r["cell"])
            d = decided[(pack, sheet)]
            decision, reason = d.get(cell, ("exclude", ex_reason) if d["*"] else ("keep", ""))
            if pack == "eb-field" and r["source"] == "tfdd_v3" and decision == "uncertain":
                reason = TFDD_UNCERTAIN
            w.writerow([r["source"], r["original_sha256"], decision, reason, sheet, cell, "claude-visual"])
            counts[(r["source"], decision)] += 1
    print(name, len(rows), dict(sorted(counts.items())))
