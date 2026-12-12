"""FAST BASELINE: frozen pretrained backbone -> embeddings -> logistic regression.
Gets a first leaderboard submission in ~15-20 min, even on CPU for small datasets.

Example:
  python embed_baseline.py --train-dir data/train --test-dir data/test --model dinov2_s
  python embed_baseline.py --train-csv data/train.csv --test-csv data/test.csv --sample-sub data/sample_submission.csv
"""
import argparse
import os

import numpy as np
import torch
import timm
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import common

MODELS = {
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
    "convnext_t": "convnext_tiny.fb_in22k_ft_in1k",
    "effnet_b0": "efficientnet_b0.ra_in1k",
}


class ImgDS(Dataset):
    def __init__(self, paths, tf, mask=True, flip=False):
        self.paths, self.tf, self.mask, self.flip = paths, tf, mask, flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.mask:
            img = common.fisheye_mask(img)
        if self.flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return self.tf(img)


def build(model_key, img_size, pretrained=True):
    name = MODELS.get(model_key, model_key)
    kw = {"img_size": img_size} if "vit" in name else {}
    m = timm.create_model(name, pretrained=pretrained, num_classes=0, **kw).eval()
    cfg = timm.data.resolve_data_config({"input_size": (3, img_size, img_size)}, model=m)
    cfg["crop_pct"] = 1.0  # keep the whole sky circle, no center crop
    return m, timm.data.create_transform(**cfg)


@torch.no_grad()
def embed(model, paths, tf, args, device, tta=True):
    def run(flip):
        dl = DataLoader(ImgDS(paths, tf, not args.no_mask, flip), batch_size=args.bs,
                        num_workers=args.workers)
        return np.concatenate([model(x.to(device)).float().cpu().numpy() for x in tqdm(dl)])
    f = run(False)
    return (f + run(True)) / 2 if tta else f


def main():
    p = common.add_data_args(argparse.ArgumentParser())
    p.add_argument("--model", default="dinov2_s", help=f"{list(MODELS)} or any timm name")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--no-pretrained", action="store_true", help="smoke test only")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = common.pick_device(args.device)
    print("device:", device)

    df, y, classes, ml = common.load_train(args)
    print(f"{len(df)} train images, {len(classes)} classes, multilabel={ml}")
    model, tf = build(args.model, args.img_size, not args.no_pretrained)
    model.to(device)

    # cache key must include everything that changes the features, or a smoke test poisons the real run
    tag = f"{args.model}_{args.img_size}" + ("_scratch" if args.no_pretrained else "") + ("_nomask" if args.no_mask else "")
    cache = os.path.join(args.out_dir, f"emb_{tag}_train.npy")
    if os.path.exists(cache) and len(np.load(cache)) == len(df):
        X = np.load(cache)
    else:
        X = embed(model, df["path"].tolist(), tf, args, device)
        np.save(cache, X)

    def clf():
        lr = LogisticRegression(C=args.C, max_iter=3000, class_weight="balanced")
        return make_pipeline(StandardScaler(), OneVsRestClassifier(lr) if ml else lr)

    oof = np.zeros((len(df), len(classes)), np.float32)
    for k, (tr, va) in enumerate(common.make_folds(y, df["group"].values, args.folds, ml)):
        c = clf().fit(X[tr], y[tr])
        oof[va] = c.predict_proba(X[va])
        print(f"fold {k}: {common.score(y[va], oof[va], ml)}")
    print("OOF:", common.score(y, oof, ml))
    np.save(os.path.join(args.out_dir, f"oof_embed_{args.model}.npy"), oof)

    ids, tpaths = common.load_test(args)
    if ids is not None:
        Xt = embed(model, tpaths, tf, args, device)
        prob = clf().fit(X, y).predict_proba(Xt).astype(np.float32)
        np.save(os.path.join(args.out_dir, f"test_embed_{args.model}.npy"), prob)
        common.write_submission(ids, prob, classes, ml,
                                os.path.join(args.out_dir, f"sub_embed_{args.model}.csv"), args.sample_sub)


if __name__ == "__main__":
    main()
