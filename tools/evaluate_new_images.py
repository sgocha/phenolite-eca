#!/usr/bin/env python3
"""Evaluate trained detectors on a small set of new images (own or public) in YOLO format.

The script
  1. reads the image set (a zip or a folder with images/ and labels/, with or without split sub-folders),
  2. checks the class names (flowering, fruiting, vegetative, in this order),
  3. removes every image that is a copy of an image of the training dataset: pixel correlation of
     32x32 grey thumbnails >= --threshold with any of its 8 rotated or flipped versions (darkened copies are
     caught because thumbnails are mean-centred and normalised), or the same IMG number in the file name,
  4. prints image counts, box counts and the median box area (share of the image) per class,
  5. evaluates every model with val.py of a patched YOLOv5 clone and reports mAP@50 per class
     (mean and SD over the weights files given for one model).

Usage (own images, then public images; same command, other zip and name):

  python tools/evaluate_new_images.py \\
      --images Own-image-30.zip --name own \\
      --dataset /path/to/Tomato-dataset26 \\
      --yolov5 ./yolov5 \\
      --model "PhenoLite-ECA=runs/full_gated_s0/weights/best.pt,runs/full_gated_s1/weights/best.pt,runs/full_gated_s2/weights/best.pt" \\
      --model "YOLOv5s=runs/v5s_stock_s0/weights/best.pt"

  python tools/evaluate_new_images.py --images Public-image-30.zip --name public ...  (same options)

--dataset is the folder that holds train/, valid/ and test/ of the training dataset. --yolov5 is a YOLOv5 clone
patched with scripts/patch_yolov5.py. Add --check-only to run the class-name and copy checks without evaluating.

Outputs in --out (default ./new_image_eval): <name>_removed.txt (images dropped as copies),
<name>_per_weights.csv (one row per weights file and class) and <name>_summary.csv (mean and SD per model).
"""
import argparse, csv, re, shutil, subprocess, sys, zipfile
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["flowering", "fruiting", "vegetative"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ROW = re.compile(r"^\s*(all|flowering|fruiting|vegetative)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", re.M)


def is_hidden(path):
    return path.name.startswith("._") or "__MACOSX" in path.parts


def images_in(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT and not is_hidden(p) and p.parent.name == "images")


def label_of(img):
    return img.parent.parent / "labels" / (img.stem + ".txt")


def collect(src, work):
    """Copy all images and labels of the set into work/all/{images,labels}; return the class names found in data.yaml, if any."""
    src = Path(src)
    raw = work / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            z.extractall(raw, members=[m for m in z.namelist() if not m.startswith("__MACOSX") and "/._" not in m and not Path(m).name.startswith("._")])
    else:
        shutil.copytree(src, raw)
    out = work / "all"
    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    for img in images_in(raw):
        shutil.copy(img, out / "images" / img.name)
        if label_of(img).exists():
            shutil.copy(label_of(img), out / "labels" / (img.stem + ".txt"))
    names = None
    for y in raw.rglob("data.yaml"):
        m = re.search(r"names:\s*(\[.*?\]|(?:\n\s*-.*)+)", y.read_text(), re.S)
        if m:
            names = re.findall(r"[A-Za-z_]+", m.group(1))
        break
    return names


def thumb_variants(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    out = []
    if im is None:
        return out
    for k in range(4):
        r = np.rot90(im, k)
        for f in (r, np.fliplr(r)):
            v = cv2.resize(np.ascontiguousarray(f), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            v -= v.mean()
            n = np.linalg.norm(v)
            if n > 0:
                out.append(v / n)
    return out


def img_numbers(name):
    return set(re.findall(r"IMG_(\d+)", name, re.I))


def find_copies(images, dataset_root, threshold, use_name_rule):
    ds = [p for s in ("train", "valid", "test") for p in images_in(Path(dataset_root) / s)]
    base = [(p, thumb_variants(p)[:1]) for p in ds]
    mat = np.stack([v[0] for _, v in base if v])
    paths = [p for p, v in base if v]
    ds_numbers = set().union(*(img_numbers(p.name) for p in paths)) if use_name_rule else set()
    copies = {}
    for img in images:
        variants = thumb_variants(img)
        if not variants:
            continue
        sim = np.max(np.stack([mat @ v for v in variants]), axis=0)
        j = int(sim.argmax())
        shared = sorted(img_numbers(img.name) & ds_numbers)
        if sim[j] >= threshold or shared:
            copies[img] = (paths[j].name, float(sim[j]), shared)
    return copies


def class_summary(labels_dir):
    stats = {c: {"images": 0, "boxes": 0, "areas": []} for c in range(len(CLASSES))}
    for f in Path(labels_dir).glob("*.txt"):
        rows = [l.split() for l in f.read_text().splitlines() if l.strip()]
        for c in {int(r[0]) for r in rows}:
            stats[c]["images"] += 1
        for r in rows:
            stats[int(r[0])]["boxes"] += 1
            stats[int(r[0])]["areas"].append(float(r[3]) * float(r[4]))
    return stats


def evaluate(weights, data_yaml, yolov5, img_size, batch, run_dir):
    cmd = [sys.executable, "val.py", "--weights", str(weights), "--data", str(data_yaml), "--task", "test", "--img", str(img_size),
           "--batch", str(batch), "--project", str(run_dir), "--name", "val", "--exist-ok"]
    p = subprocess.run(cmd, cwd=yolov5, capture_output=True, text=True)
    text = ANSI.sub("", p.stdout + p.stderr)
    rows = {m.group(1): float(m.group(6)) * 100 for m in ROW.finditer(text)}
    if "all" not in rows:
        raise RuntimeError(f"no result for {weights}:\n{text[-1500:]}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="zip or folder with the image set (YOLO format)")
    ap.add_argument("--name", required=True, help="short name of the set, e.g. own or public")
    ap.add_argument("--dataset", required=True, help="training dataset folder with train/, valid/ and test/")
    ap.add_argument("--yolov5", help="patched YOLOv5 clone (needed unless --check-only)")
    ap.add_argument("--model", action="append", default=[], help='"Name=weights1.pt,weights2.pt"; repeat for several models')
    ap.add_argument("--threshold", type=float, default=0.90, help="pixel correlation at or above which an image counts as a copy")
    ap.add_argument("--no-name-rule", action="store_true", help="do not treat a shared IMG number as a copy")
    ap.add_argument("--report-only", action="store_true", help="report copies but keep them in the evaluation")
    ap.add_argument("--check-only", action="store_true", help="run the checks and stop before the evaluation")
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="new_image_eval")
    a = ap.parse_args()

    out = Path(a.out)
    work = out / f"{a.name}_work"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    names = collect(a.images, work)
    print("class names in data.yaml:", names if names else "no data.yaml found")
    if names and names != CLASSES:
        sys.exit(f"class names must be {CLASSES} in this order, found {names}")
    images = images_in(work / "all")
    print(f"images: {len(images)}, label files: {len(list((work / 'all' / 'labels').glob('*.txt')))}")

    copies = find_copies(images, a.dataset, a.threshold, not a.no_name_rule)
    for img, (other, sim, shared) in copies.items():
        print(f"copy of a dataset image: {img.name[:50]} ~ {other[:50]} (correlation {sim:.3f}, shared IMG numbers {shared})")
    (out / f"{a.name}_removed.txt").write_text("".join(f"{i.name}\t{o}\t{s:.3f}\n" for i, (o, s, _) in copies.items()))
    print(f"copies: {len(copies)} of {len(images)}" + (" (kept, --report-only)" if a.report_only else " (removed)"))

    final = work / "final"
    shutil.rmtree(final, ignore_errors=True)
    (final / "images").mkdir(parents=True)
    (final / "labels").mkdir()
    for img in images:
        if img in copies and not a.report_only:
            continue
        shutil.copy(img, final / "images" / img.name)
        shutil.copy(work / "all" / "labels" / (img.stem + ".txt"), final / "labels" / (img.stem + ".txt"))
    stats = class_summary(final / "labels")
    for c, name in enumerate(CLASSES):
        s = stats[c]
        med = f"{np.median(s['areas']):.3f}" if s["areas"] else "n/a"
        print(f"{name:11s} images {s['images']:3d}  boxes {s['boxes']:3d}  median box area {med}")
    if a.check_only:
        return

    if not a.yolov5 or not a.model:
        sys.exit("--yolov5 and at least one --model are required for the evaluation")
    yaml_path = (work / "data.yaml").resolve()
    yaml_path.write_text(f"path: {final.resolve()}\ntrain: images\nval: images\ntest: images\nnc: 3\nnames: {CLASSES}\n")
    per_weights, summary = [], []
    for spec in a.model:
        model, _, files = spec.partition("=")
        scores = []
        for w in [f for f in files.split(",") if f]:
            for cache in final.glob("*.cache"):
                cache.unlink()
            r = evaluate(Path(w).resolve(), yaml_path, a.yolov5, a.img, a.batch, (work / "runs").resolve())
            scores.append(r)
            per_weights.append({"model": model, "weights": w, **{k: round(v, 1) for k, v in r.items()}})
            print(model, Path(w).parent.parent.name, {k: round(v, 1) for k, v in r.items()})
        row = {"model": model, "n_weights": len(scores)}
        for k in ["all"] + CLASSES:
            vals = [s[k] for s in scores if k in s]
            row[k] = f"{np.mean(vals):.1f} +- {np.std(vals, ddof=1):.1f}" if len(vals) > 1 else f"{vals[0]:.1f}"
        summary.append(row)
        print(model, {k: row[k] for k in ["all"] + CLASSES})
    for fname, rows in ((f"{a.name}_per_weights.csv", per_weights), (f"{a.name}_summary.csv", summary)):
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("written:", out / f"{a.name}_summary.csv")


if __name__ == "__main__":
    main()
