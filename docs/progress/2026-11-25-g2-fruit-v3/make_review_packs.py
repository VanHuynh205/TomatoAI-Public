"""Build adjudication contact sheets from the v2 bundle (stand-in for Task 5 tool).

Usage: .venv-dev\\Scripts\\python.exe -I make_review_packs.py <out_dir>
One cell per (source, original_sha256); writes <out_dir>/<pack>/sheet-NN.png and <out_dir>/<pack>/index.csv.
"""
import csv, io, random, sys, zipfile
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3] / ".scratch/g2-fruit-v2/colab-bundle"
OUT = Path(sys.argv[1])
CELL, COLS, ROWS = 150, 8, 6
PACKS = {
    "eb-1501": ("fruit_early_blight", {"roboflow_1501_v2"}, None),
    "eb-field": ("fruit_early_blight", {"tom2024", "tfdd_v3"}, None),
    "ber-1501-sample": ("fruit_blossom_end_rot", {"roboflow_1501_v2"}, 120),
    # Full BER pack: sample had 32/120 exclude+uncertain (>10%), so plan Task 6 Step 3 applies.
    "ber-1501": ("fruit_blossom_end_rot", {"roboflow_1501_v2"}, None),
    "mold-roboflow": ("fruit_mold", {"roboflow_ripeness_rotten", "roboflow_tfdd9"}, None),
    "mold-yongbo": ("fruit_mold", {"yongbo_liu_v1"}, None),
}

rows = []
for name, member in (("g2-fruit-data.zip", "manifest.csv"), ("g2-fruit-test.zip", "test.csv")):
    z = zipfile.ZipFile(ROOT / name)
    for r in csv.DictReader(io.TextIOWrapper(z.open(member), encoding="utf-8")):
        r["_zip"] = z
        rows.append(r)

for pack, (cid, sources, sample) in PACKS.items():
    seen, picked = set(), []
    for r in sorted(rows, key=lambda r: (r["source"], r["original_sha256"], r["path"])):
        key = (r["source"], r["original_sha256"])
        if r["class_id"] == cid and r["source"] in sources and key not in seen:
            seen.add(key)
            picked.append(r)
    if sample:
        random.Random("g2-fruit-v3").shuffle(picked)
        picked = picked[:sample]
    d = OUT / pack
    d.mkdir(parents=True, exist_ok=True)
    per = COLS * ROWS
    with open(d / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "cell", "source", "original_sha256", "split", "path"])
        for s in range(0, len(picked), per):
            chunk = picked[s:s + per]
            im = Image.new("RGB", (COLS * CELL, ROWS * (CELL + 14)), "white")
            dr = ImageDraw.Draw(im)
            for i, r in enumerate(chunk):
                t = Image.open(r["_zip"].open(r["path"])).convert("RGB")
                t.thumbnail((CELL - 4, CELL - 4))
                x, y = (i % COLS) * CELL, (i // COLS) * (CELL + 14)
                im.paste(t, (x + 2, y + 2))
                dr.text((x + 3, y + CELL), str(i), fill="red")
                w.writerow([s // per + 1, i, r["source"], r["original_sha256"], r["split"], r["path"]])
            im.save(d / f"sheet-{s // per + 1:02d}.png")
    print(pack, len(picked), "cells", (len(picked) + per - 1) // per, "sheets")
