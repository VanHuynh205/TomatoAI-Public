"""Package and notebook for training G2 (CNN-GRU) on tomato fruit in Colab T4.

Usage (from the repo root):
    .venv-dev/Scripts/python.exe docs/progress/2026-11-20-g2-fruit/fruit_colab.py build

`build` writes registration.json beside this file, the code zip and <=50 MiB upload
parts under .scratch/g2-fruit-v2/colab-bundle/, and ai/notebooks/g2-fruit-v2-colab.ipynb.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import io
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT_DIR = ROOT / "docs/progress/2026-11-24-g2-fruit-v2"
LEAF_REGISTRATION = ROOT / "docs/progress/2026-11-18-cnn-bigru/registration.json"
BUNDLE_DIR = ROOT / ".scratch/g2-fruit-v2/colab-bundle"
NOTEBOOK_PATH = ROOT / "ai/notebooks/g2-fruit-v2-colab.ipynb"
RUN_ID = "g2-fruit-v2"
SEED = "g2-fruit-v2"
WORKDIR = "/content/g2-fruit-v2-run"
EXPERIMENTS = ("F0", "F2")
CODE_ZIP = "g2-fruit-code.zip"
DATA_ZIP = "g2-fruit-data.zip"
TEST_ZIP = "g2-fruit-test.zip"
MAX_PART_BYTES = 52_428_800
BATCH = 32

cells = import_module("docs.progress.2026-11-18-cnn-bigru.colab_cells")
package = import_module("docs.progress.2026-11-18-cnn-bigru.colab_package")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    pending.write_bytes(data)
    os.replace(pending, path)


def build_registration(
    manifest_csv: Path, classes_json: Path, data_zip: Path, test_zip: Path
) -> dict[str, Any]:
    """F0 = G2 without the GRU head (GAP ablation); F2 = G2 with epoch budget scaled to n_train."""
    from ai.cnn_gru_train import cnn_bigru_weights_strict
    from ai.prepare_fruit import load_classes_config

    classes, deferred = load_classes_config(classes_json)
    with manifest_csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    train = [row for row in rows if row["split"] == "train"]
    samples = BATCH * math.floor(1.3 * len(train) / BATCH)
    try:
        # Same check train_cnn_gru runs on Colab; fail here instead of after upload.
        cnn_bigru_weights_strict(train, samples, classes=classes)
    except ValueError as error:
        raise ValueError(
            f"samples_per_epoch={samples} rejected by the sampler (capacity): {error}"
        ) from error

    g2 = json.loads(LEAF_REGISTRATION.read_text(encoding="utf-8"))["experiments"]["G2"]
    steps = samples // BATCH
    f2 = {
        **g2,
        "batch_size": BATCH,
        "samples_per_epoch": samples,
        "steps_per_epoch": steps,
        "total_steps": steps * g2["epochs"],
    }
    f0 = {**f2, "name": "convnext_tiny_gap_baseline", "use_gru_head": False}
    return {
        "schema_version": 1,
        "run_id": RUN_ID,
        "seed": SEED,
        "classes": list(classes),
        "deferred": deferred,
        "target_coverage": 0.85,
        "sampler": "cnn_bigru_weights_strict",
        "counts": dict(sorted(Counter(row["split"] for row in rows).items())),
        "inputs_sha256": {
            "manifest_csv": _sha256(manifest_csv),
            "g2_fruit_data_zip": _sha256(data_zip),
            "g2_fruit_test_zip": _sha256(test_zip),
        },
        "experiments": {"F0": f0, "F2": f2},
    }


def build_code_zip() -> Path:
    """Zip the CNN-GRU runtime files and registration.json with an internal hash list."""
    rels = (*package.BASE_AI_FILES, *package.CNN_GRU_AI_FILES)
    entries = [(ROOT / rel, rel) for rel in rels]
    entries.append((REPORT_DIR / "registration.json", "registration.json"))
    missing = [str(src) for src, _ in entries if not src.is_file()]
    if missing:
        raise FileNotFoundError(f"cannot build code zip, missing: {missing}")
    hashes = {
        "schema_version": 1,
        "files_sha256": {arc: _sha256(src) for src, arc in entries},
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arc)
        zf.writestr("bundle-hashes.json", json.dumps(hashes, indent=2) + "\n")
    target = BUNDLE_DIR / CODE_ZIP
    _write_atomic(target, buffer.getvalue())
    return target


def build_upload_parts() -> dict[str, Any]:
    """Split data/test zips into <=50 MiB parts for files.upload when Drive is not staged."""
    parts_dir = BUNDLE_DIR / "parts"
    archives = []
    for name in (DATA_ZIP, TEST_ZIP):
        src = BUNDLE_DIR / name
        parts = []
        with src.open("rb") as stream:
            for index, chunk in enumerate(
                iter(lambda: stream.read(MAX_PART_BYTES), b"")
            ):
                part_name = f"{Path(name).stem}.part-{index:02d}.bin"
                _write_atomic(parts_dir / part_name, chunk)
                parts.append(
                    {
                        "part_name": part_name,
                        "index": index,
                        "bytes": len(chunk),
                        "sha256": hashlib.sha256(chunk).hexdigest(),
                    }
                )
        archives.append(
            {
                "archive_name": name,
                "total_bytes": src.stat().st_size,
                "sha256": _sha256(src),
                "part_count": len(parts),
                "parts": parts,
            }
        )
    manifest_parts = {
        "schema_version": 1,
        "max_part_bytes": MAX_PART_BYTES,
        "archives": archives,
    }
    _write_atomic(
        parts_dir / "manifest-parts.json",
        (json.dumps(manifest_parts, indent=2) + "\n").encode(),
    )
    return manifest_parts


_HELPERS = """
def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({e.filename for e in entries}), archive.name
        for entry in entries:
            assert not stat.S_ISLNK(entry.external_attr >> 16), entry.filename
            target = (dest / entry.filename).resolve()
            assert target.is_relative_to(dest_resolved), entry.filename
        zf.extractall(dest)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def runtime_env(code_dir: Path) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(WORKDIR / "runtime-deps"), str(code_dir)]) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return env
"""

_TRAIN_BODY = """
CONTENT = Path("/content")
RUN_ID = __RUN_ID__
WORKDIR = Path(__WORKDIR__)
EXPERIMENTS = __EXPERIMENTS__
CNN_GRU_FILES = ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json")
MAX_WEIGHT_BYTES = 256_000_000
__HELPERS__

code_dir = WORKDIR / "code"
safe_unzip(CONTENT / "g2-fruit-code.zip", code_dir)
reg = json.loads((code_dir / "registration.json").read_text(encoding="utf-8"))
bundle_hashes = json.loads((code_dir / "bundle-hashes.json").read_text(encoding="utf-8"))
for rel, expected in bundle_hashes["files_sha256"].items():
    assert sha256_file(code_dir / rel) == expected, rel

data_dir = WORKDIR / "data"
if not (data_dir / ".extracted_ok").is_file():
    assert sha256_file(CONTENT / "g2-fruit-data.zip") == reg["inputs_sha256"]["g2_fruit_data_zip"]
    safe_unzip(CONTENT / "g2-fruit-data.zip", data_dir)
    (data_dir / ".extracted_ok").write_text("ok\\n", encoding="utf-8")
manifest = data_dir / "manifest.csv"
assert sha256_file(manifest) == reg["inputs_sha256"]["manifest_csv"]

env = runtime_env(code_dir)
subprocess.run(
    [sys.executable, "-c", "import importlib.metadata as m; assert m.version('Pillow') == '13.0.0'"],
    env=env,
    check=True,
)

drive_root = Path("/content/drive/MyDrive")
drive_run = drive_root / "TomatoAI" / RUN_ID
runs_dir = WORKDIR / "runs"
runs_dir.mkdir(parents=True, exist_ok=True)
frozen_all = {"status": "frozen_before_holdout_prediction", "run_id": RUN_ID, "experiments": {}}

for exp_id in EXPERIMENTS:
    exp_cfg = reg["experiments"][exp_id]
    out_dir = runs_dir / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_exp = drive_run / exp_id
    frozen_path = out_dir / "frozen-model.json"
    if drive_root.is_dir() and not frozen_path.is_file() and drive_exp.is_dir():
        if (drive_exp / "frozen-model.json").is_file() or (
            (drive_exp / "last.pt").is_file() and not (out_dir / "last.pt").is_file()
        ):
            for item in drive_exp.iterdir():
                if item.is_file():
                    atomic_copy(item, out_dir / item.name)
            if (drive_exp / "model").is_dir():
                for sub in (drive_exp / "model").iterdir():
                    if sub.is_file():
                        atomic_copy(sub, out_dir / "model" / sub.name)
    if frozen_path.is_file():
        frozen_exp = json.loads(frozen_path.read_text(encoding="utf-8"))
        check_frozen_inputs(frozen_exp, exp_id, code_dir / "registration.json", manifest)
        model_dir = out_dir / "model"
        if frozen_exp.get("status") == "frozen_before_holdout_prediction" and all(
            (model_dir / name).is_file()
            and sha256_file(model_dir / name) == frozen_exp.get("sha256", {}).get(name)
            for name in CNN_GRU_FILES
        ):
            frozen_all["experiments"][exp_id] = {"frozen_model_sha256": sha256_file(frozen_path), **frozen_exp}
            print("G2_FRUIT_SKIP_FROZEN", exp_id, flush=True)
            continue
    cmd = [
        sys.executable, "-u", "-m", "ai.cnn_gru_train",
        "--registration", str(code_dir / "registration.json"),
        "--experiment", exp_id,
        "--data", str(data_dir),
        "--manifest", str(manifest),
        "--output", str(out_dir),
    ]
    if drive_root.is_dir():
        cmd.extend(["--drive-dir", str(drive_exp)])
    if (out_dir / "last.pt").is_file():
        cmd.append("--resume")
    with (out_dir / "train.log").open("a", encoding="utf-8") as log:
        with subprocess.Popen(
            cmd, cwd=code_dir, env=env, text=True, bufsize=1,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            rc = proc.wait()
            if rc:
                raise subprocess.CalledProcessError(rc, cmd)
    model_dir = out_dir / "model"
    found = tuple(sorted(p.name for p in model_dir.iterdir() if p.is_file()))
    assert found == tuple(sorted(CNN_GRU_FILES)), found
    assert 0 < (model_dir / "model.safetensors").stat().st_size <= MAX_WEIGHT_BYTES
    meta = json.loads((model_dir / "leaf-classifier.json").read_text(encoding="utf-8"))
    assert meta["class_ids"] == reg["classes"], meta["class_ids"]
    frozen_exp = {
        "status": "frozen_before_holdout_prediction",
        "experiment_id": exp_id,
        "name": exp_cfg["name"],
        "selected_epoch": meta["selected_epoch"],
        "selected_variant": meta["selected_variant"],
        "guardrail_passed": meta["guardrail_passed"],
        "sha256": {name: sha256_file(model_dir / name) for name in CNN_GRU_FILES},
        "registration_sha256": sha256_file(code_dir / "registration.json"),
        "manifest_sha256": sha256_file(manifest),
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp_f = frozen_path.with_suffix(".pending")
    tmp_f.write_text(json.dumps(frozen_exp, indent=2) + "\\n", encoding="utf-8")
    os.replace(tmp_f, frozen_path)
    frozen_all["experiments"][exp_id] = {"frozen_model_sha256": sha256_file(frozen_path), **frozen_exp}
    if drive_root.is_dir():
        for name in CNN_GRU_FILES:
            atomic_copy(model_dir / name, drive_exp / "model" / name)
        for name in ("frozen-model.json", "history.json", "calibration.json", "train.log"):
            if (out_dir / name).is_file():
                atomic_copy(out_dir / name, drive_exp / name)

frozen_root = WORKDIR / "frozen-model.json"
tmp_root = frozen_root.with_suffix(".pending")
tmp_root.write_text(json.dumps(frozen_all, indent=2) + "\\n", encoding="utf-8")
os.replace(tmp_root, frozen_root)

train_zip = CONTENT / "g2-fruit-train-results.zip"
with ZipFile(train_zip.with_suffix(".pending"), "w", ZIP_STORED) as zf:
    zf.write(frozen_root, "frozen-model.json")
    for exp_id in EXPERIMENTS:
        out_dir = runs_dir / exp_id
        for name in CNN_GRU_FILES:
            zf.write(out_dir / "model" / name, f"{exp_id}/model/{name}")
        for name in ("frozen-model.json", "history.json", "calibration.json", "train.log"):
            if (out_dir / name).is_file():
                zf.write(out_dir / name, f"{exp_id}/{name}")
os.replace(train_zip.with_suffix(".pending"), train_zip)
if drive_root.is_dir():
    atomic_copy(train_zip, drive_run / train_zip.name)
print("G2_FRUIT_PHASE1_FROZEN", train_zip.name, sha256_file(train_zip), flush=True)
"""


def ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def fruit_metrics(
    records: list[dict[str, Any]], classes: Sequence[str]
) -> dict[str, Any]:
    """Test metrics; the Colab eval script embeds this exact source."""
    negative = classes[-1]
    per_class = {}
    for c in classes[:-1]:
        support = sum(r["class_id"] == c for r in records)
        tp = sum(r["class_id"] == c and r["prediction"] == c for r in records)
        predicted = sum(r["prediction"] == c for r in records)
        raw_tp = sum(r["class_id"] == c and r["raw_top1"] == c for r in records)
        precision, recall = ratio(tp, predicted), ratio(tp, support)
        f1 = ratio(2 * tp, support + predicted)
        # Each physical scene (group) counts once, so many crops of one scene cannot dominate.
        groups: dict[str, list[bool]] = defaultdict(list)
        for r in records:
            if r["class_id"] == c:
                groups[r["group"]].append(r["prediction"] == c and r["status"] == "ok")
        group_rates = [sum(hits) / len(hits) for hits in groups.values()]
        per_class[c] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "raw_top1_recall": ratio(raw_tp, support),
            "test_groups": len(groups),
            "group_recall": ratio(sum(group_rates), len(group_rates)),
        }
    in_domain = [r for r in records if r["class_id"] != negative]
    neg = [r for r in records if r["class_id"] == negative]
    by_source = {}
    for source in sorted({r["source"] for r in records}):
        sub = [r for r in records if r["source"] == source]
        sub_neg = [r for r in sub if r["class_id"] == negative]
        sub_in = [r for r in sub if r["class_id"] != negative]
        by_source[source] = {
            "rows": len(sub),
            "accuracy_accepted": ratio(
                sum(r["prediction"] == r["class_id"] for r in sub_in), len(sub_in)
            ),
            "coverage": ratio(sum(r["status"] == "ok" for r in sub_in), len(sub_in)),
            "negative_false_accept": ratio(
                sum(r["status"] == "ok" for r in sub_neg), len(sub_neg)
            ),
        }
    f1s = [m["f1"] for m in per_class.values() if m["support"] and m["f1"] is not None]
    group_recalls = [
        m["group_recall"] for m in per_class.values() if m["group_recall"] is not None
    ]
    return {
        "macro_f1_fruit": ratio(sum(f1s), len(f1s)),
        "macro_group_recall_fruit": ratio(sum(group_recalls), len(group_recalls)),
        "coverage_in_domain": ratio(
            sum(r["status"] == "ok" for r in in_domain), len(in_domain)
        ),
        "accuracy_accepted_in_domain": ratio(
            sum(
                r["prediction"] == r["class_id"]
                for r in in_domain
                if r["status"] == "ok"
            ),
            sum(r["status"] == "ok" for r in in_domain),
        ),
        "negative_false_accept": ratio(sum(r["status"] == "ok" for r in neg), len(neg)),
        "per_class": per_class,
        "by_source": by_source,
    }


_EVAL_SCRIPT_TEMPLATE = """from __future__ import annotations
import csv, hashlib, importlib.metadata as meta, json, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image
import torch
from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
from ai.dinov3_inference import prediction_from_logits

__FRUIT_METRICS__

assert meta.version("Pillow") == "13.0.0", meta.version("Pillow")
assert torch.cuda.is_available()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

workdir = Path(sys.argv[1])
experiments = sys.argv[2].split(",")
test_root = workdir / "test"
rows = list(csv.DictReader((test_root / "test.csv").open(encoding="utf-8", newline="")))
assert rows and {r["split"] for r in rows} == {"test"}
for r in rows:
    with (test_root / r["path"]).open("rb") as s:
        assert hashlib.file_digest(s, "sha256").hexdigest() == r["sha256"], r["path"]

# 5 parity PNGs: first row of the 5 largest classes, in a fixed order.
by_class = defaultdict(list)
for r in rows:
    by_class[r["class_id"]].append(r)
picks = [by_class[c][0] for c in sorted(by_class, key=lambda c: (-len(by_class[c]), c))[:5]]


device = torch.device("cuda")
for exp_id in experiments:
    exp_dir = workdir / "runs" / exp_id
    model_dir = exp_dir / "model"
    cfg = validate_cnn_gru_export(model_dir, require_trained=True, class_ids=None)
    classes = cfg["class_ids"]
    cpu_pred = CnnGruPredictor(model_dir, require_trained=True, class_ids=None)
    gpu_model = CnnGruPredictor(model_dir, require_trained=True, class_ids=None)._model.to(device).eval()
    transform = cpu_pred._transform
    ver, temp, thresh = cfg["model_version"], cfg["temperature"], cfg["threshold"]

    records = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            tensors = []
            for r in batch:
                with Image.open(test_root / r["path"]) as im:
                    im.load()
                    tensors.append(transform(im))
            x = torch.stack(tensors).to(device=device, dtype=torch.float32)
            logits = 0.5 * (gpu_model(x).float() + gpu_model(torch.flip(x, dims=[-1])).float())
            for r, row_logits in zip(batch, logits.cpu(), strict=True):
                pred = prediction_from_logits(
                    row_logits.unsqueeze(0), ver, temperature=temp, threshold=thresh, classes=classes
                )
                records.append({
                    **r,
                    "prediction": pred.class_id or "uncertain",
                    "raw_top1": classes[int(row_logits.argmax().item())],
                    "confidence": pred.top_k[0].score,
                    "status": pred.status,
                    "logits": json.dumps([round(float(v), 7) for v in row_logits.tolist()]),
                })
    with (exp_dir / f"{exp_id}-test-predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ("path", "sha256", "class_id", "source", "domain", "group",
                  "prediction", "raw_top1", "confidence", "status", "logits")
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    metrics = {
        "experiment_id": exp_id,
        "model_version": ver,
        "temperature": temp,
        "threshold": thresh,
        "rows": len(records),
        **fruit_metrics(records, classes),
    }
    (exp_dir / "test-metrics.json").write_text(json.dumps(metrics, indent=2) + "\\n", encoding="utf-8")

    parity_dir = exp_dir / "parity-png"
    parity_dir.mkdir(parents=True, exist_ok=True)
    samples, max_abs = [], 0.0
    for index, r in enumerate(picks):
        png = parity_dir / f"parity-{index:02d}.png"
        with Image.open(test_root / r["path"]) as im:
            im.convert("RGB").save(png, format="PNG", compress_level=0)
        with Image.open(png) as im:
            im.load()
            x_cpu = transform(im).unsqueeze(0).to(dtype=torch.float32)
        x_gpu = x_cpu.to(device=device)
        with torch.inference_mode():
            cpu_logits = 0.5 * (cpu_pred._model(x_cpu).float() + cpu_pred._model(torch.flip(x_cpu, dims=[-1])).float())
            gpu_logits = 0.5 * (gpu_model(x_gpu).float() + gpu_model(torch.flip(x_gpu, dims=[-1])).float())
        diff = float((gpu_logits.cpu() - cpu_logits).abs().max().item())
        max_abs = max(max_abs, diff)
        with png.open("rb") as s:
            png_sha = hashlib.file_digest(s, "sha256").hexdigest()
        samples.append({
            "index": index, "png_name": png.name, "png_sha256": png_sha,
            "source_path": r["path"], "true_class_id": r["class_id"],
            "cpu_logits_fp32": cpu_logits.squeeze(0).tolist(),
            "gpu_logits_fp32": gpu_logits.squeeze(0).cpu().tolist(),
            "max_abs_diff_gpu_vs_cpu": diff,
        })
    (exp_dir / "parity-png-fp32.json").write_text(
        json.dumps({"max_abs_diff_gpu_vs_cpu": max_abs, "samples": samples}, indent=2) + "\\n",
        encoding="utf-8",
    )
    del cpu_pred, gpu_model
    torch.cuda.empty_cache()
    print("G2_FRUIT_TEST_OK", exp_id, json.dumps({k: metrics[k] for k in (
        "macro_f1_fruit", "coverage_in_domain", "negative_false_accept")}), "parity", max_abs, flush=True)
"""

_EVAL_SCRIPT = _EVAL_SCRIPT_TEMPLATE.replace(
    "__FRUIT_METRICS__",
    inspect.getsource(ratio) + "\n\n" + inspect.getsource(fruit_metrics),
)

_EVAL_BODY = """
CONTENT = Path("/content")
RUN_ID = __RUN_ID__
WORKDIR = Path(__WORKDIR__)
EXPERIMENTS = __EXPERIMENTS__
__HELPERS__

# Test images are opened only after every experiment's frozen lock matches its inputs.
code_dir = WORKDIR / "code"
manifest = WORKDIR / "data" / "manifest.csv"
reg = json.loads((code_dir / "registration.json").read_text(encoding="utf-8"))
frozen_root = json.loads((WORKDIR / "frozen-model.json").read_text(encoding="utf-8"))
assert frozen_root["status"] == "frozen_before_holdout_prediction"
for exp_id in EXPERIMENTS:
    f_path = WORKDIR / "runs" / exp_id / "frozen-model.json"
    assert sha256_file(f_path) == frozen_root["experiments"][exp_id]["frozen_model_sha256"], exp_id
    f_exp = json.loads(f_path.read_text(encoding="utf-8"))
    check_frozen_inputs(f_exp, exp_id, code_dir / "registration.json", manifest)
    assert f_exp["status"] == "frozen_before_holdout_prediction", exp_id
    for name, expected in f_exp["sha256"].items():
        assert sha256_file(WORKDIR / "runs" / exp_id / "model" / name) == expected, (exp_id, name)

assert sha256_file(CONTENT / "g2-fruit-test.zip") == reg["inputs_sha256"]["g2_fruit_test_zip"]
safe_unzip(CONTENT / "g2-fruit-test.zip", WORKDIR / "test")

eval_path = WORKDIR / "run_fruit_test_eval.py"
eval_path.write_text(__EVAL_SCRIPT__, encoding="utf-8")
subprocess.run(
    [sys.executable, "-u", str(eval_path), str(WORKDIR), ",".join(EXPERIMENTS)],
    env=runtime_env(code_dir),
    check=True,
)

results = CONTENT / "g2-fruit-test-results.zip"
with ZipFile(results.with_suffix(".pending"), "w", ZIP_STORED) as zf:
    zf.write(WORKDIR / "frozen-model.json", "frozen-model.json")
    for exp_id in EXPERIMENTS:
        exp_dir = WORKDIR / "runs" / exp_id
        for item in sorted(exp_dir.glob("*.csv")) + sorted(exp_dir.glob("*.json")):
            zf.write(item, f"{exp_id}/{item.name}")
        for png in sorted((exp_dir / "parity-png").glob("*.png")):
            zf.write(png, f"{exp_id}/parity-png/{png.name}")
os.replace(results.with_suffix(".pending"), results)
drive_run = Path("/content/drive/MyDrive") / "TomatoAI" / RUN_ID
if drive_run.parent.is_dir():
    atomic_copy(results, drive_run / results.name)
print("G2_FRUIT_PHASE2_DONE", results.name, sha256_file(results), flush=True)
"""

_CELL_HEADER = (
    'if not __debug__: raise RuntimeError("Assertions required")\n'
    "import hashlib\nimport json\nimport os\nimport shutil\nimport stat\n"
    "import subprocess\nimport sys\n"
    "from datetime import datetime, timezone\nfrom pathlib import Path\n"
    "from zipfile import ZIP_STORED, ZipFile\n\n"
)


def _phase_cell(body: str, experiments: tuple[str, ...], workdir: str) -> str:
    replacements = {
        "__HELPERS__": _HELPERS,
        "__RUN_ID__": repr(RUN_ID),
        "__WORKDIR__": repr(workdir),
        "__EXPERIMENTS__": repr(tuple(experiments)),
        "__EVAL_SCRIPT__": repr(_EVAL_SCRIPT),
    }
    rendered: str = cells._render(
        _CELL_HEADER, cells._FROZEN_INPUT_CHECK + body, replacements
    )
    return rendered


def train_cell(
    experiments: tuple[str, ...] = EXPERIMENTS, *, workdir: str = WORKDIR
) -> str:
    """Phase 1: verify inputs, train F0 then F2, freeze each model before any test access."""
    return _phase_cell(_TRAIN_BODY, experiments, workdir)


def eval_cell(
    experiments: tuple[str, ...] = EXPERIMENTS, *, workdir: str = WORKDIR
) -> str:
    """Phase 2: refuse stale locks, then score the locked test set and export parity logits."""
    return _phase_cell(_EVAL_BODY, experiments, workdir)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_notebook(path: Path) -> None:
    """Write the 4-cell notebook: preflight, upload, train, eval."""
    code_zip = BUNDLE_DIR / CODE_ZIP
    code_spec = (
        {
            "name": CODE_ZIP,
            "bytes": code_zip.stat().st_size,
            "sha256": _sha256(code_zip),
        }
        if code_zip.is_file()
        else None
    )
    sources = [
        cells.preflight_cell(RUN_ID, workdir=WORKDIR),
        cells.upload_cell(
            _read_json(BUNDLE_DIR / "parts/manifest-parts.json"),
            code_bundle=code_spec or {"name": CODE_ZIP, "bytes": None, "sha256": None},
            run_id=RUN_ID,
        ),
        train_cell(),
        eval_cell(),
    ]
    intro = (
        "# G2-quả: train ConvNeXt-Tiny + Axial-BiGRU-GSA trên Colab T4\n\n"
        "Chạy lần lượt 4 cell: preflight, upload, train, eval. Có thể mount Drive "
        f"(`/content/drive`) và đặt `{CODE_ZIP}`, `{DATA_ZIP}`, `{TEST_ZIP}` vào "
        f"`MyDrive/TomatoAI/{RUN_ID}/` để bỏ qua bước tải từng part.\n\n"
        "Chỉ chạy cell eval sau khi đã chốt gate trong `epic-fruit-model.md`: "
        "cell này mở tập test bị khóa."
    )

    def cell(kind: str, text: str) -> dict[str, Any]:
        lines = text.splitlines(keepends=True)
        if kind == "markdown":
            return {"cell_type": "markdown", "metadata": {}, "source": lines}
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines,
        }

    nb_cells = [cell("markdown", intro), *(cell("code", src) for src in sources)]
    for index, item in enumerate(nb_cells):
        item["id"] = f"g2fruit{index:02d}"
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": nb_cells,
    }
    _write_atomic(
        path, (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode()
    )


def check_parity(model_dir: Path, parity_json: Path) -> float:
    """Max |Δlogit| between this machine's CPU predictor and Colab CPU logits on parity PNGs."""
    import torch
    from PIL import Image

    from ai.cnn_gru_inference import CnnGruPredictor

    samples = json.loads(parity_json.read_text(encoding="utf-8")).get("samples") or []
    if not samples:
        raise ValueError("parity JSON has no samples")
    predictor = CnnGruPredictor(model_dir, class_ids=None)
    worst = 0.0
    for sample in samples:
        raw = (parity_json.parent / "parity-png" / sample["png_name"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sample["png_sha256"]:
            raise ValueError(f"parity PNG sha256 mismatch: {sample['png_name']}")
        with Image.open(io.BytesIO(raw)) as image:
            pixels = predictor._transform(image).unsqueeze(0)
        with torch.inference_mode():
            logits = (
                predictor._model(pixels).float()
                + predictor._model(pixels.flip(-1)).float()
            ) / 2.0
        expected = torch.tensor(sample["cpu_logits_fp32"], dtype=torch.float32)
        if expected.shape != logits.shape[1:]:
            raise ValueError(f"parity logits shape mismatch: {sample['png_name']}")
        worst = max(worst, float((logits[0] - expected).abs().max().item()))
    return worst


def build() -> dict[str, Any]:
    data_zip, test_zip = BUNDLE_DIR / DATA_ZIP, BUNDLE_DIR / TEST_ZIP
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "manifest.csv"
        with ZipFile(data_zip) as zf:
            manifest.write_bytes(zf.read("manifest.csv"))
        reg = build_registration(
            manifest, ROOT / "infra/data/fruit-v2/classes.json", data_zip, test_zip
        )
    _write_atomic(
        REPORT_DIR / "registration.json",
        (json.dumps(reg, indent=2, ensure_ascii=False) + "\n").encode(),
    )
    parts = build_upload_parts()
    code_zip = build_code_zip()
    write_notebook(NOTEBOOK_PATH)
    return {
        "registration_sha256": _sha256(REPORT_DIR / "registration.json"),
        "code_zip_sha256": _sha256(code_zip),
        "parts": {a["archive_name"]: a["part_count"] for a in parts["archives"]},
        "samples_per_epoch": reg["experiments"]["F2"]["samples_per_epoch"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "parity"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--parity-json", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build(), indent=2))
    else:
        if args.model_dir is None or args.parity_json is None:
            parser.error("parity needs --model-dir and --parity-json")
        print(
            f"max_abs_logit_diff={check_parity(args.model_dir, args.parity_json):.3e}"
        )


if __name__ == "__main__":
    main()
