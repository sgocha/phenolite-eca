#!/usr/bin/env python3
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
