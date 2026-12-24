#!/usr/bin/env python3
"""Bootstrap confidence intervals over test images for mAP@50, and a paired comparison of two models.

For every weights file the script runs val.py of a patched YOLOv5 clone with --save-json (confidence threshold 0.001,
the settings of the reported mAP@50) and reads the detections. Detections are matched to the labelled boxes of each image
at IoU 0.5 (greedy by score, one detection per box, same class), which makes the tp/fp flags of every image independent of the
other images. The test images are then resampled with replacement and AP@50 per class (101-point interpolation, as in
YOLOv5) and mAP@50 are recomputed for every resample.

For each model the interval is that of the mean over its weights files (seeds), so it describes the sampling of the test
images, not the variation between training runs, which is reported separately as the SD over seeds. The same resamples are
used for all models, which gives a paired interval for the difference between two models.

Usage:
  python tools/bootstrap_ci.py \\
      --test-images /path/to/Tomato-dataset26/test/images \\
      --yolov5 ./yolov5 \\
      --model "PhenoLite-ECA=runs/full_gated_s0/weights/best.pt,runs/full_gated_s1/weights/best.pt,runs/full_gated_s2/weights/best.pt" \\
      --model "YOLOv5s=runs/v5s_stock_s0/weights/best.pt,runs/v5s_stock_s1/weights/best.pt,runs/v5s_stock_s2/weights/best.pt" \\
      --n-boot 2000 --out bootstrap_test

The labels are read from the folder next to --test-images (images/ and labels/). The same command works for the own and the
public image sets of tools/evaluate_new_images.py (give the folder <out>/<name>_work/final/images).
The point estimate printed beside the value of val.py should agree to about one point; the matching used here is a greedy
one per image, whereas val.py matches over the whole set of detections.

Outputs: <out>_summary.csv (point estimate and 95% interval per model and class), <out>_difference.csv (difference between
the first two models) and <out>_per_weights.csv (point estimates per weights file).
"""
import argparse, csv, json, re, subprocess, sys
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["flowering", "fruiting", "vegetative"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ROW = re.compile(r"^\s*all\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", re.M)


def compute_ap(recall, precision):
    """101-point interpolated AP, as in YOLOv5 utils/metrics.py."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(np.interp(x, mrec, mpre), x))


def iou_xywh(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def load_ground_truth(image_dir):
    """Return {stem: {class: array (n, 4) of boxes as x_min, y_min, w, h in pixels}} and the list of stems."""
    image_dir = Path(image_dir)
    gt, stems = {}, []
    for img in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("._")):
        h, w = cv2.imread(str(img)).shape[:2]
        lab = image_dir.parent / "labels" / (img.stem + ".txt")
        per = {c: [] for c in range(len(CLASSES))}
        if lab.exists():
            for l in lab.read_text().splitlines():
                v = l.split()
                if len(v) >= 5:
                    c, x, y, bw, bh = int(v[0]), *(float(t) for t in v[1:5])
                    per[c].append([(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h])
        gt[img.stem] = {c: np.array(b, dtype=float).reshape(-1, 4) for c, b in per.items()}
        stems.append(img.stem)
    return gt, stems


def match_image(dets, gts, iou_thr=0.5):
    """dets: list of (score, box); gts: array (n, 4). Returns scores and tp flags, greedy by score."""
    if not dets:
        return np.zeros(0), np.zeros(0, dtype=bool)
    dets = sorted(dets, key=lambda d: -d[0])
    used = np.zeros(len(gts), dtype=bool)
    tp = np.zeros(len(dets), dtype=bool)
    for i, (_, box) in enumerate(dets):
        if len(gts):
            ious = iou_xywh(np.asarray(box), gts)
            ious[used] = -1
            j = int(ious.argmax())
            if ious[j] >= iou_thr:
                used[j] = True
                tp[i] = True
    return np.array([d[0] for d in dets]), tp


def prepare(pred_json, gt, stems):
    """Per image and class: scores, tp flags and number of labelled boxes."""
    dets = {s: {c: [] for c in range(len(CLASSES))} for s in stems}
    for d in json.loads(Path(pred_json).read_text()):
        s = str(d["image_id"])
        if s not in dets and s.isdigit():  # val.py turns an all-digit file name into an integer
            s = next((t for t in stems if t.isdigit() and int(t) == int(s)), s)
        if s in dets:
            dets[s][int(d["category_id"])].append((float(d["score"]), d["bbox"]))
    per = []
    for s in stems:
        item = {}
        for c in range(len(CLASSES)):
            sc, tp = match_image(dets[s][c], gt[s][c])
            item[c] = (sc, tp, len(gt[s][c]))
        per.append(item)
    return per


def map_from(per, idx):
    aps = []
    for c in range(len(CLASSES)):
        n_gt = sum(per[i][c][2] for i in idx)
        if n_gt == 0:
            aps.append(np.nan)
            continue
        sc = np.concatenate([per[i][c][0] for i in idx])
        tp = np.concatenate([per[i][c][1] for i in idx]).astype(float)
        if len(sc) == 0:
            aps.append(0.0)
            continue
        order = np.argsort(-sc, kind="stable")
        tpc = np.cumsum(tp[order])
        fpc = np.cumsum(1 - tp[order])
        aps.append(compute_ap(tpc / n_gt, tpc / np.maximum(tpc + fpc, 1e-16)))
    aps = np.array(aps)
    return np.concatenate([[np.nanmean(aps)], aps]) * 100  # all, flowering, fruiting, vegetative


def run_val(weights, yaml_path, yolov5, run_dir, name):
    cmd = [sys.executable, "val.py", "--weights", str(weights), "--data", str(Path(yaml_path).resolve()), "--task", "test", "--img", "640", "--batch", "16",
           "--conf-thres", "0.001", "--iou-thres", "0.6", "--save-json", "--project", str(run_dir), "--name", name, "--exist-ok"]
    p = subprocess.run(cmd, cwd=yolov5, capture_output=True, text=True)
    text = ANSI.sub("", p.stdout + p.stderr)
    m = ROW.search(text)
    js = list((Path(run_dir) / name).glob("*_predictions.json"))
    if not m or not js:
        raise RuntimeError(f"no result for {weights}:\n{text[-1500:]}")
    return js[0], float(m.group(5)) * 100


def interval(x):
    return np.nanpercentile(x, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-images", required=True, help="folder with the test images; labels are read from ../labels")
    ap.add_argument("--yolov5", required=True, help="patched YOLOv5 clone")
    ap.add_argument("--model", action="append", required=True, help='"Name=weights1.pt,weights2.pt"; the first two models are compared')
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bootstrap")
    a = ap.parse_args()

    image_dir = Path(a.test_images).resolve()
    gt, stems = load_ground_truth(image_dir)
    out = Path(a.out)
    work = Path(str(out) + "_work").resolve()
    work.mkdir(parents=True, exist_ok=True)
    yaml_path = work / "data.yaml"
    yaml_path.write_text(f"path: {image_dir.parent}\ntrain: images\nval: images\ntest: images\nnc: 3\nnames: {CLASSES}\n")
    print(f"{len(stems)} test images")

    models, per_weights = {}, []
    for spec in a.model:
        name, _, files = spec.partition("=")
        items = []
        for k, w in enumerate([f for f in files.split(",") if f]):
            js, val_map = run_val(Path(w).resolve(), yaml_path, str(Path(a.yolov5).resolve()), (work / "runs").resolve(), f"{name}_{k}".replace(" ", "_"))
            per = prepare(js, gt, stems)
            est = map_from(per, list(range(len(stems))))
            print(f"{name} weights {k}: mAP@50 here {est[0]:.1f}, val.py {val_map:.1f}")
            per_weights.append({"model": name, "weights": w, "all": round(est[0], 1), **{c: round(est[1 + i], 1) for i, c in enumerate(CLASSES)}, "val_py_all": round(val_map, 1)})
            items.append(per)
        models[name] = items

    rng = np.random.default_rng(a.seed)
    n = len(stems)
    boot = {m: np.zeros((a.n_boot, 4)) for m in models}
    for b in range(a.n_boot):
        idx = rng.integers(0, n, n).tolist()
        for m, items in models.items():
            boot[m][b] = np.mean([map_from(per, idx) for per in items], axis=0)
    cols = ["all"] + CLASSES
    summary, points = [], {}
    for m, items in models.items():
        point = np.mean([map_from(per, list(range(n))) for per in items], axis=0)
        points[m] = point
        row = {"model": m, "n_images": n, "n_weights": len(items), "n_boot": a.n_boot}
        for i, c in enumerate(cols):
            lo, hi = interval(boot[m][:, i])
            row[c] = f"{point[i]:.1f} [{lo:.1f}, {hi:.1f}]"
        summary.append(row)
        print(m, {c: row[c] for c in cols})
    names = list(models)
    diff_rows = []
    if len(names) >= 2:
        d = boot[names[0]] - boot[names[1]]
        row = {"difference": f"{names[0]} minus {names[1]}"}
        for i, c in enumerate(cols):
            lo, hi = interval(d[:, i])
            row[c] = f"{points[names[0]][i] - points[names[1]][i]:+.1f} [{lo:.1f}, {hi:.1f}]"  # point estimate, percentile interval
            row[c + "_share_above_0"] = f"{np.nanmean(d[:, i] > 0):.2f}"
        diff_rows.append(row)
        print(row)
    for fname, rows in ((f"{out}_summary.csv", summary), (f"{out}_difference.csv", diff_rows), (f"{out}_per_weights.csv", per_weights)):
        if rows:
            with open(fname, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print("written:", f"{out}_summary.csv")


if __name__ == "__main__":
    main()
