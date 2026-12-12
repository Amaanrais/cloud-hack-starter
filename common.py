"""Shared data loading for the cloud-classification starter kit.

Supports two layouts, picked automatically:
  A) folders:  <train-dir>/<class_name>/*.jpg
  B) CSV:      --train-csv with an image column + a label column
               (single label, or several labels split by ' ', ';', ',' or '|')
               or --label-cols with one 0/1 column per class (multi-label).

Splits are GROUPED (by day/sequence) when a group can be found, because
sky-camera frames taken minutes apart are near-duplicates and a random
split overstates validation scores.
"""
import os
import re
import glob
import warnings

import numpy as np
import pandas as pd
from PIL import Image

# numpy 2.0.x + macOS Accelerate emits bogus "divide by zero/overflow in matmul" warnings on finite data
warnings.filterwarnings("ignore", message=".*encountered in matmul")

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_GROUP_REGEX = r"(20\d{2}[-_]?\d{2}[-_]?\d{2})"  # a date like 20240531 / 2024-05-31


def list_images(d):
    out = []
    for root, _, files in os.walk(d):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, f))
    return sorted(out)


def _resolve(path, image_root):
    if os.path.isabs(path) or os.path.exists(path):
        return path
    p = os.path.join(image_root, path)
    if os.path.exists(p):
        return p
    # CSV may list ids without extension
    for ext in IMG_EXT:
        if os.path.exists(p + ext):
            return p + ext
    return p


def load_train(args):
    """Return df with columns: path, group, and y (np.ndarray), plus classes list and multilabel flag."""
    if args.train_csv:
        df = pd.read_csv(args.train_csv)
        img_col = args.image_col or df.columns[0]
        root = args.image_root or os.path.dirname(args.train_csv)
        df["path"] = [_resolve(str(p), root) for p in df[img_col]]
        if args.label_cols:
            classes = args.label_cols.split(",")
            y = df[classes].values.astype(np.float32)
            multilabel = True
        else:
            label_col = args.label_col or df.columns[1]
            raw = df[label_col].astype(str)
            split = raw.str.split(r"[ ;,|]+")
            multilabel = split.map(len).max() > 1
            if multilabel:
                classes = sorted({c for row in split for c in row if c})
                idx = {c: i for i, c in enumerate(classes)}
                y = np.zeros((len(df), len(classes)), np.float32)
                for r, row in enumerate(split):
                    for c in row:
                        if c:
                            y[r, idx[c]] = 1
            else:
                classes = sorted(raw.unique())
                idx = {c: i for i, c in enumerate(classes)}
                y = raw.map(idx).values.astype(np.int64)
    else:
        classes = sorted(d for d in os.listdir(args.train_dir)
                         if os.path.isdir(os.path.join(args.train_dir, d)))
        rows = []
        for i, c in enumerate(classes):
            for p in list_images(os.path.join(args.train_dir, c)):
                rows.append((p, i))
        df = pd.DataFrame(rows, columns=["path", "y"])
        y = df["y"].values.astype(np.int64)
        multilabel = False

    missing = [p for p in df["path"].head(20) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Images not found, e.g. {missing[0]} - check --image-root")

    df["group"] = make_groups(df, args)
    return df.reset_index(drop=True), y, list(classes), bool(multilabel)


def make_groups(df, args):
    if getattr(args, "group_col", None) and args.group_col in df.columns:
        return df[args.group_col].astype(str).values
    rx = re.compile(getattr(args, "group_regex", None) or DEFAULT_GROUP_REGEX)
    g = [rx.search(os.path.basename(p)) for p in df["path"]]
    hits = sum(m is not None for m in g)
    if hits >= 0.9 * len(df) and len({m.group(1) for m in g if m}) >= 3:
        print(f"[split] grouping by filename regex -> {len({m.group(1) for m in g if m})} groups")
        return np.array([m.group(1) if m else "nogroup" for m in g])
    warnings.warn("[split] no day/sequence groups found -> RANDOM split. "
                  "If frames are consecutive, pass --group-col or --group-regex!")
    return np.arange(len(df)).astype(str)


def load_test(args):
    if getattr(args, "test_csv", None):
        df = pd.read_csv(args.test_csv)
        col = args.test_image_col or args.image_col or df.columns[0]
        root = args.image_root or os.path.dirname(args.test_csv)
        ids = df[col].astype(str).values
        paths = [_resolve(p, root) for p in ids]
    elif getattr(args, "test_dir", None):
        paths = list_images(args.test_dir)
        ids = [os.path.basename(p) for p in paths]
    else:
        return None, None
    return list(ids), paths


def make_folds(y, groups, n_folds, multilabel, seed=42):
    from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
    strat = y.argmax(1) if multilabel else y
    try:
        skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(len(y)), strat, groups))
    except ValueError:
        return list(GroupKFold(n_splits=n_folds).split(np.zeros(len(y)), strat, groups))


def fisheye_mask(img: Image.Image, margin=0.0) -> Image.Image:
    """Black out everything outside the inscribed circle (the fisheye corners)."""
    w, h = img.size
    yy, xx = np.ogrid[:h, :w]
    r = min(w, h) / 2 * (1 - margin)
    m = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 <= r ** 2
    a = np.asarray(img).copy()
    a[~m] = 0
    return Image.fromarray(a)


def score(y_true, prob, multilabel):
    from sklearn.metrics import accuracy_score, f1_score
    if multilabel:
        pred = (prob > 0.5).astype(int)
        return {"f1_macro": f1_score(y_true, pred, average="macro", zero_division=0),
                "f1_micro": f1_score(y_true, pred, average="micro", zero_division=0)}
    pred = prob.argmax(1)
    return {"acc": accuracy_score(y_true, pred),
            "f1_macro": f1_score(y_true, pred, average="macro")}


def write_submission(ids, prob, classes, multilabel, out, sample_sub=None, thr=0.5):
    if multilabel:
        labels = [" ".join(c for c, p in zip(classes, row) if p > thr) or classes[int(row.argmax())]
                  for row in prob]
    else:
        labels = [classes[i] for i in prob.argmax(1)]
    if sample_sub:
        ss = pd.read_csv(sample_sub)
        id_col, lab_col = ss.columns[0], ss.columns[1]
        m = dict(zip(ids, labels))
        m.update({os.path.splitext(k)[0]: v for k, v in m.items()})
        ss[lab_col] = [m.get(str(i), m.get(os.path.splitext(str(i))[0])) for i in ss[id_col]]
        if ss[lab_col].isna().any():
            warnings.warn(f"{ss[lab_col].isna().sum()} ids in sample submission had no prediction")
        ss.to_csv(out, index=False)
    else:
        pd.DataFrame({"id": ids, "label": labels}).to_csv(out, index=False)
    print(f"[sub] wrote {out}")


def pick_device(name=None):
    """cuda > mps > cpu, unless forced with --device."""
    import torch
    if name:
        return name
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def add_data_args(p):
    g = p.add_argument_group("data")
    g.add_argument("--train-dir", help="folder layout: train/<class>/*.jpg")
    g.add_argument("--train-csv")
    g.add_argument("--image-root", help="folder the CSV image paths are relative to")
    g.add_argument("--image-col")
    g.add_argument("--label-col")
    g.add_argument("--label-cols", help="comma-separated one-hot columns (multi-label)")
    g.add_argument("--group-col", help="CSV column to group the CV split by (day, sequence...)")
    g.add_argument("--group-regex", help="regex with one capture group, applied to filenames")
    g.add_argument("--test-dir")
    g.add_argument("--test-csv")
    g.add_argument("--test-image-col")
    g.add_argument("--sample-sub", help="sample submission CSV to copy the format from")
    g.add_argument("--no-mask", action="store_true", help="disable fisheye circle mask")
    g.add_argument("--out-dir", default="outputs")
    g.add_argument("--device", help="force cuda/mps/cpu (default: auto)")
    return p
