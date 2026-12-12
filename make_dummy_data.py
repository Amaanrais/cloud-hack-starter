"""Generate a tiny fake fisheye-sky dataset to smoke-test the pipeline (no real data needed).

  data_dummy/folder/train/<class>/<date>_<hhmm>.jpg  + data_dummy/folder/test/*.jpg
  data_dummy/csv/            train.csv (image,label) test.csv sample_submission.csv + images/
  data_dummy/csv_multilabel/ train.csv (image,labels,<one-hot cols>) test.csv sample_submission.csv + images/
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["clear", "cumulus", "stratus", "cirrus"]
SZ = 128


def render(classes, rng):
    """Circular fake 'sky' containing the visual signature of every class in `classes`."""
    yy, xx = np.mgrid[:SZ, :SZ] / SZ
    sky = np.stack([0.25 + 0.2 * yy, 0.45 + 0.2 * yy, 0.85 - 0.1 * yy], -1)  # blue gradient
    if "stratus" in classes:
        sky = 0.6 * sky + 0.4 * np.array([0.6, 0.6, 0.62])  # flat grey wash
    img = Image.fromarray((sky * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    if "cumulus" in classes:
        for _ in range(rng.integers(5, 9)):
            x, y, r = rng.integers(20, 108), rng.integers(20, 108), rng.integers(8, 18)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(245, 245, 245))
    if "cirrus" in classes:
        for _ in range(rng.integers(6, 10)):
            x, y = rng.integers(0, SZ), rng.integers(0, SZ)
            d.line([x, y, x + rng.integers(30, 70), y + rng.integers(-8, 8)], fill=(235, 238, 245), width=2)
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    a = np.asarray(img).astype(np.float32) + rng.normal(0, 4, (SZ, SZ, 3))
    a[(xx - .5) ** 2 + (yy - .5) ** 2 > .25] = 0  # black corners like a fisheye
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def names(n_days, per_day, day0, rng):
    out = []
    for d in range(n_days):
        for h in range(per_day):
            out.append(f"2026{5 + (day0 + d) // 28:02d}{1 + (day0 + d) % 28:02d}_{8 + 2 * h:02d}00.jpg")
    return out


def build(root, multilabel, rng):
    train = names(8, 5, 0, rng)    # 40 images over 8 days -> day-grouped CV has something to group
    test = names(3, 4, 10, rng)    # 12 images on other days
    for sub in ("train", "test"):
        os.makedirs(os.path.join(root, "images", sub), exist_ok=True)
    rows = []
    for i, f in enumerate(train):
        if multilabel:
            labs = [c for c in CLASSES if rng.random() < 0.35] or [CLASSES[i % 4]]
        else:
            labs = [CLASSES[i % 4]]
        render(labs, rng).save(os.path.join(root, "images", "train", f), quality=92)
        rows.append((f"images/train/{f}", labs))
    tid = []
    for i, f in enumerate(test):
        render([CLASSES[i % 4]], rng).save(os.path.join(root, "images", "test", f), quality=92)
        tid.append(f"images/test/{f}")

    df = pd.DataFrame({"image": [r[0] for r in rows]})
    if multilabel:
        df["labels"] = [" ".join(r[1]) for r in rows]
        for c in CLASSES:
            df[c] = [int(c in r[1]) for r in rows]
    else:
        df["label"] = [r[1][0] for r in rows]
    df.to_csv(os.path.join(root, "train.csv"), index=False)
    pd.DataFrame({"image": tid}).to_csv(os.path.join(root, "test.csv"), index=False)
    pd.DataFrame({"image": tid, "label": CLASSES[0]}).to_csv(os.path.join(root, "sample_submission.csv"), index=False)


def build_folder(root, src_csv_root):
    """Folder layout: copy the single-label CSV dataset into train/<class>/ and test/."""
    df = pd.read_csv(os.path.join(src_csv_root, "train.csv"))
    for img, lab in zip(df["image"], df["label"]):
        os.makedirs(os.path.join(root, "train", lab), exist_ok=True)
        Image.open(os.path.join(src_csv_root, img)).save(os.path.join(root, "train", lab, os.path.basename(img)), quality=92)
    os.makedirs(os.path.join(root, "test"), exist_ok=True)
    for img in pd.read_csv(os.path.join(src_csv_root, "test.csv"))["image"]:
        Image.open(os.path.join(src_csv_root, img)).save(os.path.join(root, "test", os.path.basename(img)), quality=92)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data_dummy")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    build(os.path.join(a.out, "csv"), False, rng)
    build(os.path.join(a.out, "csv_multilabel"), True, rng)
    build_folder(os.path.join(a.out, "folder"), os.path.join(a.out, "csv"))
    print(f"wrote {a.out}/{{folder,csv,csv_multilabel}}")


if __name__ == "__main__":
    main()
