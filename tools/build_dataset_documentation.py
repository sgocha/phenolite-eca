#!/usr/bin/env python3
"""Write the documentation files of a YOLO-format dataset (train/, valid/, test/ with images/ and labels/).

Usage:
  python tools/build_dataset_documentation.py --dataset /content/dataset/Tomato-dataset26 --out Tomato-dataset26_documentation

Files written to --out:
  dataset.yaml            dataset configuration and class names
  data.yaml               YOLO training configuration
  dataset_audit.csv       image and label-file counts per split
  class_distribution.csv  images per class and split
  label_statistics.csv    bounding-box size statistics per class and split
  split_manifest.csv      image file names and their splits, class, size, photograph key
  augmentation_report.csv original-to-augmented image relationships (copies of one photograph)
  duplicate_report.csv    exact and near-duplicate image pairs (file hash, 32x32 thumbnail correlation)
  annotation_examples/    images of every class with their bounding boxes drawn
  dataset_source.txt      original sources and licences
  validation_script.py    script that verifies image-label consistency
"""
import argparse, csv, hashlib, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "valid", "test")
CLASSES = ["flowering", "fruiting", "vegetative"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PATTERN = re.compile(r"^(?:dark_)?(?:(?:90|180|270)_)?(IMG_\d+)", re.I)
PREFIX = re.compile(r"^((?:dark_)?)((?:(?:90|180|270)_)?)", re.I)

VALIDATION_SCRIPT = r'''#!/usr/bin/env python3
"""Check image-label consistency of a YOLO-format dataset (train/, valid/, test/ with images/ and labels/).

Usage: python validation_script.py /path/to/dataset
Checks, per split: every image has a label file and every label file has an image; every label line has five
numbers; class ids are 0, 1 or 2; box centre, width and height lie in (0, 1] and the box lies inside the image;
no duplicate boxes in one file. Prints the problems found and exits with status 1 if there are any.
"""
import sys
from pathlib import Path

SPLITS = ("train", "valid", "test")
NC = 3
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main(root):
    root = Path(root)
    problems, images_total, empty = [], 0, 0
    for split in SPLITS:
        img_dir, lab_dir = root / split / "images", root / split / "labels"
        if not img_dir.is_dir() or not lab_dir.is_dir():
            problems.append(f"{split}: images/ or labels/ folder missing")
            continue
        images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("._")}
        labels = {p.stem: p for p in lab_dir.glob("*.txt")}
        images_total += len(images)
        problems += [f"{split}: no label file for {s}" for s in sorted(set(images) - set(labels))]
        problems += [f"{split}: no image for label file {s}.txt" for s in sorted(set(labels) - set(images))]
        for stem, path in sorted(labels.items()):
            lines = [l.split() for l in path.read_text().splitlines() if l.strip()]
            if not lines:
                empty += 1
            seen = set()
            for k, v in enumerate(lines, 1):
                where = f"{split}/{path.name} line {k}"
                if len(v) != 5:
                    problems.append(f"{where}: {len(v)} values instead of 5")
                    continue
                try:
                    c, x, y, w, h = int(v[0]), *map(float, v[1:])
                except ValueError:
                    problems.append(f"{where}: not numbers")
                    continue
                if not 0 <= c < NC:
                    problems.append(f"{where}: class id {c}")
                if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
                    problems.append(f"{where}: box values outside (0, 1]")
                elif x - w / 2 < -1e-4 or x + w / 2 > 1 + 1e-4 or y - h / 2 < -1e-4 or y + h / 2 > 1 + 1e-4:
                    problems.append(f"{where}: box leaves the image")
                if tuple(v) in seen:
                    problems.append(f"{where}: duplicate box")
                seen.add(tuple(v))
        print(f"{split}: {len(images)} images, {len(labels)} label files")
    print(f"images {images_total}, images without annotation {empty}")
    for p in problems[:200]:
        print("PROBLEM:", p)
    print(f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
'''

SOURCE_TEXT = """Dataset sources

Own images
Tomato plants photographed in greenhouses in Bhutan with a DSLR camera, March to October 2025, by several people
of the research project.

Public images
Public images were selected from four public datasets according to similarity in plant morphology, background
complexity and lighting, and annotated for the three growth stages (flowering, fruiting, vegetative).

| Dataset | Source | Licence |
| Tomato Maturity Detection and Quality Grading Dataset (Khatun et al., 2023) | Mendeley Data, https://doi.org/10.17632/s42kpg8h37.1 | CC BY 4.0 |
| Real-world Tomato Image Dataset (Math, 2020) | Mendeley Data, https://doi.org/10.17632/9zyvdgp83m.1 | CC BY 4.0 |
| Tomato Flower 3-Class Dataset (Karim, 2024) | Kaggle, jawadulkarim117/tomato-flower-3-class | MIT |
| Tomato Plant Stages Dataset (Sudheer, 2024) | Kaggle, arjunsudheer326/tomato-plant-stages-dataset | CC BY-NC-SA 4.0 |

Classes: 0 flowering, 1 fruiting, 2 vegetative. Each annotated image contains one class; plants with flowers and fruit
are labelled fruiting. Background-only images have an empty label file.

Subsets (Tomato-dataset26): {counts}.
File names: the prefixes 90_, 180_, 270_ and dark_ mark rotated and darkened copies of a photograph, and the suffix
.rf.<hash> is the export suffix. The photograph key is the file name without the export suffix and without these
prefixes (IMG_<number> for the camera files).
"""


def images_of(root, split):
    d = root / split / "images"
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("._")) if d.is_dir() else []


def read_labels(path):
    rows = []
    if path.exists():
        for l in path.read_text().splitlines():
            v = l.split()
            if len(v) >= 5:
                rows.append((int(v[0]), *(float(t) for t in v[1:5])))
    return rows


def photo_key(path):
    name = path.name.split(".rf.")[0]
    m = PATTERN.match(name)
    return m.group(1).upper() if m else name


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def thumb(img, size=32):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    t -= t.mean()
    n = np.linalg.norm(t)
    return (t / n if n > 0 else t).ravel()


def thumb_variants(img, size=32):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = []
    for flip in (False, True):
        b = t[:, ::-1] if flip else t
        for k in range(4):
            r = np.rot90(b, k).astype(np.float32)
            r = r - r.mean()
            n = np.linalg.norm(r)
            out.append((r / n if n > 0 else r).ravel())
    return np.stack(out)


def draw_boxes(img, rows):
    h, w = img.shape[:2]
    colours = {0: (0, 200, 255), 1: (0, 0, 255), 2: (0, 200, 0)}
    for c, x, y, bw, bh in rows:
        x1, y1, x2, y2 = int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), colours.get(c, (255, 255, 255)), max(2, w // 300))
        cv2.putText(img, CLASSES[c] if c < len(CLASSES) else str(c), (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, w / 1200), colours.get(c, (255, 255, 255)), max(1, w // 600))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="folder with train/, valid/ and test/")
    ap.add_argument("--out", default="dataset_documentation")
    ap.add_argument("--threshold", type=float, default=0.90, help="thumbnail correlation of near duplicates")
    ap.add_argument("--examples", type=int, default=3, help="annotated example images per class")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root, out = Path(a.dataset), Path(a.out)
    if not (root / "train" / "images").is_dir():  # the folder may sit one or two levels deeper (unzipped archive)
        found = sorted(root.glob("**/train/images")) if root.is_dir() else []
        if not found:
            sys.exit(f"no train/images folder found under {root}; give the folder that holds train/, valid/ and test/")
        root = found[0].parent.parent
        print("dataset folder:", root)
    out.mkdir(parents=True, exist_ok=True)
    items = []  # one entry per image
    for split in SPLITS:
        for p in images_of(root, split):
            img = cv2.imread(str(p))
            if img is None:
                print("cannot read", p)
                continue
            rows = read_labels(root / split / "labels" / (p.stem + ".txt"))
            items.append({"split": split, "path": p, "name": p.name, "h": img.shape[0], "w": img.shape[1], "rows": rows,
                          "md5": hashlib.md5(p.read_bytes()).hexdigest(), "key": photo_key(p),
                          "thumb": thumb(img), "variants": thumb_variants(img)})
    print(len(items), "images")
    if not items:
        sys.exit("no images found in train/, valid/ or test/")

    # data.yaml and dataset.yaml
    (out / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 3\nnames: ['flowering', 'fruiting', 'vegetative']\n")
    n_split = {s: sum(1 for i in items if i["split"] == s) for s in SPLITS}
    (out / "dataset.yaml").write_text(
        "name: Tomato-dataset26\ntask: object detection (YOLO format: class x_center y_center width height, normalised)\n"
        "splits:\n" + "".join(f"  {s}: {{images: {s}/images, labels: {s}/labels, n_images: {n_split[s]}}}\n" for s in SPLITS)
        + "nc: 3\nnames:\n  0: flowering\n  1: fruiting\n  2: vegetative\n")

    # dataset_audit.csv
    audit = []
    for s in SPLITS:
        sel = [i for i in items if i["split"] == s]
        lab_dir = root / s / "labels"
        label_files = {p.stem for p in lab_dir.glob("*.txt")} if lab_dir.is_dir() else set()
        stems = {i["path"].stem for i in sel}
        sizes = Counter((i["w"], i["h"]) for i in sel)
        audit.append([s, len(sel), len(label_files), len(stems - label_files), len(label_files - stems),
                      sum(1 for i in sel if not i["rows"]), len(sizes),
                      f"{min((i['w'] for i in sel), default=0)}x{min((i['h'] for i in sel), default=0)}",
                      f"{max((i['w'] for i in sel), default=0)}x{max((i['h'] for i in sel), default=0)}"])
    tot = [sum(r[k] for r in audit) for k in range(1, 6)]
    write_csv(out / "dataset_audit.csv",
              ["split", "images", "label_files", "images_without_label", "labels_without_image", "background_images",
               "distinct_image_sizes", "smallest_image", "largest_image"],
              audit + [["all"] + tot + ["", "", ""]])

    # class_distribution.csv and label_statistics.csv
    cd, ls = [], []
    for s in list(SPLITS) + ["all"]:
        sel = [i for i in items if s == "all" or i["split"] == s]
        for c, name in enumerate(CLASSES):
            imgs = [i for i in sel if any(r[0] == c for r in i["rows"])]
            cd.append([s, c, name, len(imgs), round(len(imgs) / max(len(sel), 1), 4)])
            bx = [r for i in imgs for r in i["rows"] if r[0] == c]
            if bx:
                area = np.array([r[3] * r[4] for r in bx])
                wid = np.array([r[3] for r in bx])
                hei = np.array([r[4] for r in bx])
                asp = np.array([(r[3] * i["w"]) / max(r[4] * i["h"], 1e-9) for i in imgs for r in i["rows"] if r[0] == c])
                ls.append([s, c, name, len(imgs), round(float(wid.mean()), 4), round(float(hei.mean()), 4),
                           round(float(np.mean(area)), 4), round(float(np.median(area)), 4), round(float(area.min()), 4),
                           round(float(area.max()), 4), round(float(np.median(asp)), 3)])
            else:
                ls.append([s, c, name, 0, "", "", "", "", "", "", ""])
        cd.append([s, "", "background", sum(1 for i in sel if not i["rows"]), round(sum(1 for i in sel if not i["rows"]) / max(len(sel), 1), 4)])
    write_csv(out / "class_distribution.csv", ["split", "class_id", "class", "images", "share_of_images"], cd)
    write_csv(out / "label_statistics.csv",
              ["split", "class_id", "class", "images", "width_mean", "height_mean", "area_share_mean", "area_share_median",
               "area_share_min", "area_share_max", "aspect_ratio_median"], ls)

    # split_manifest.csv
    groups = defaultdict(list)
    for i in items:
        groups[i["key"]].append(i)
    manifest = []
    for i in items:
        classes = sorted({r[0] for r in i["rows"]})
        manifest.append([i["name"], i["split"], ";".join(CLASSES[c] if c < len(CLASSES) else f"class {c}" for c in classes) if classes else "background",
                         i["w"], i["h"], i["key"], len(groups[i["key"]]), i["md5"]])
    write_csv(out / "split_manifest.csv",
              ["image", "split", "class", "width", "height", "photograph_key", "copies_of_photograph", "md5"], manifest)

    # augmentation_report.csv
    aug = []
    for key, g in sorted(groups.items()):
        if len(g) < 2:
            continue
        splits = sorted({i["split"] for i in g})
        for i in sorted(g, key=lambda t: t["name"]):
            pre = PREFIX.match(i["name"])
            kind = ("darkened " if pre.group(1) else "") + ("rotated " + pre.group(2).rstrip("_") + " degrees" if pre.group(2) else "")
            aug.append([key, i["name"], i["split"], kind.strip() or "no prefix (original name or export variant)", len(g),
                        ";".join(splits), "yes" if len(splits) > 1 else "no"])
    write_csv(out / "augmentation_report.csv",
              ["photograph_key", "image", "split", "prefix_marks", "copies_of_photograph", "splits_of_photograph", "in_more_than_one_split"], aug)

    # duplicate_report.csv
    n = len(items)
    M = np.stack([i["thumb"] for i in items])
    pairs = {}
    by_md5 = defaultdict(list)
    for k, i in enumerate(items):
        by_md5[i["md5"]].append(k)
    for ks in by_md5.values():
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                pairs[(ks[x], ks[y])] = ("exact (identical file)", 1.0)
    best = np.full((n, n), -1.0, dtype=np.float32)
    for k, i in enumerate(items):
        best[k] = np.max(M @ i["variants"].T, axis=1)  # image k in 8 variants against the plain thumbnails
    C = np.maximum(best, best.T)
    for x, y in zip(*np.nonzero(np.triu(C >= a.threshold, 1))):
        if (int(x), int(y)) not in pairs:
            pairs[(int(x), int(y))] = ("near (thumbnail correlation, rotations and mirror allowed)", float(C[x, y]))
    rows = []
    for (x, y), (kind, c) in sorted(pairs.items(), key=lambda t: (-t[1][1], t[0])):
        A, B = items[x], items[y]
        rows.append([A["name"], A["split"], B["name"], B["split"], kind, round(c, 4), "yes" if A["split"] != B["split"] else "no",
                     "yes" if A["key"] == B["key"] else "no"])
    write_csv(out / "duplicate_report.csv",
              ["image_a", "split_a", "image_b", "split_b", "type", "correlation", "different_splits", "same_photograph_key"], rows)
    cross = [r for r in rows if r[6] == "yes"]
    print(f"duplicate pairs: {len(rows)} (exact {sum(1 for r in rows if r[4].startswith('exact'))}), in different splits: {len(cross)}")

    # annotation_examples/
    ex_dir = out / "annotation_examples"
    ex_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)
    originals = [i for i in items if not PREFIX.match(i["name"]).group(0)]
    for c, name in enumerate(CLASSES):
        cand = [i for i in originals if any(r[0] == c for r in i["rows"])]
        for k in rng.permutation(len(cand))[:a.examples]:
            i = cand[int(k)]
            im = draw_boxes(cv2.imread(str(i["path"])), i["rows"])
            scale = 960 / max(im.shape[:2])
            if scale < 1:
                im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            safe = re.sub(r"[^A-Za-z0-9_-]", "_", i["name"].split(".rf.")[0])[:60]
            cv2.imwrite(str(ex_dir / f"{name}_{i['split']}_{safe}.jpg"), im)
    bg = [i for i in originals if not i["rows"]]
    if bg:
        cv2.imwrite(str(ex_dir / ("background_" + re.sub(r"[^A-Za-z0-9_-]", "_", bg[0]["name"].split(".rf.")[0])[:60] + ".jpg")), cv2.imread(str(bg[0]["path"])))

    # dataset_source.txt and validation_script.py
    counts = ", ".join(f"{n_split[s]} {s}" for s in SPLITS) + f" images, {sum(n_split.values())} in total, {len(groups)} different photographs"
    (out / "dataset_source.txt").write_text(SOURCE_TEXT.replace("{counts}", counts))
    (out / "validation_script.py").write_text(VALIDATION_SCRIPT)
    print("written to", out.resolve())


if __name__ == "__main__":
    main()
