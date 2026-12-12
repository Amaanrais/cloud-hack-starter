"""Full fine-tuning of a timm model with grouped CV, rotation-heavy augmentation and TTA.

Example:
  python finetune.py --train-dir data/train --test-dir data/test --model convnext_tiny.fb_in22k_ft_in1k
  python finetune.py --train-csv data/train.csv --test-csv data/test.csv --sample-sub data/sample_submission.csv --fold 0

Outputs (in --out-dir; <name> = ft_<model><tag>[_fold<k>]):
  ckpt_ft_<model><tag>_fold<k>.pt   best-by-val-f1_macro checkpoint per fold
  oof_<name>.npy   (n_train, n_classes)  NaN rows = not validated (single-fold runs)
  test_<name>.npy  (n_test, n_classes)   mean over the folds that were run
  sub_<name>.csv
"""
import argparse
import os
import time

import numpy as np
import torch
import timm
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm
from PIL import Image

import common


class DS(Dataset):
    """mask -> center square crop -> resize -> (augment) -> normalize. y=None for test."""

    def __init__(self, paths, y, tf, mask, size):
        self.paths, self.y, self.tf, self.mask, self.size = paths, y, tf, mask, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.mask:
            img = common.fisheye_mask(img)
        s = min(img.size)  # same as timm's resize+center-crop at crop_pct=1: keeps the full sky circle
        img = T.Resize(self.size, antialias=True)(T.CenterCrop(s)(img))
        x = self.tf(img)
        return x if self.y is None else (x, torch.as_tensor(self.y[i]))


def transforms(size, mean, std):
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    train = T.Compose([
        T.RandomRotation(360, interpolation=T.InterpolationMode.BILINEAR),  # sky has no "up"
        T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),  # no hue/saturation: colour is a real signal
        *norm])
    return train, T.Compose(norm)


@torch.no_grad()
def predict(model, dl, ml, device, amp, tta):
    """Mean probability over [orig, hflip, rot90, rot180, rot270] if tta else [orig]."""
    model.eval()
    out = []
    for x in dl:
        x = (x[0] if isinstance(x, (list, tuple)) else x).to(device)
        views = [x, x.flip(3)] + [torch.rot90(x, k, (2, 3)) for k in (1, 2, 3)] if tta else [x]
        p = 0
        for v in views:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                lo = model(v).float()
            p = p + (lo.sigmoid() if ml else lo.softmax(1))
        out.append((p / len(views)).cpu())
    return torch.cat(out).numpy()


def run_fold(k, tr, va, df, y, classes, ml, tpaths, args, device):
    amp = device == "cuda" and not args.no_amp
    torch.manual_seed(args.seed + k)
    kw = {"img_size": args.img_size} if "vit" in args.model else {}
    model = timm.create_model(args.model, pretrained=not args.no_pretrained, num_classes=len(classes), **kw).to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    tf_tr, tf_ev = transforms(args.img_size, cfg["mean"], cfg["std"])
    mask, paths = not args.no_mask, df["path"].values
    mk = lambda idx, tf, train: DataLoader(
        DS(paths[idx], y[idx], tf, mask, args.img_size), batch_size=args.bs, shuffle=train,
        num_workers=args.workers, pin_memory=device == "cuda", drop_last=train and len(idx) > args.bs,
        persistent_workers=args.workers > 0)
    dl_tr, dl_va = mk(tr, tf_tr, True), mk(va, tf_ev, False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    spe, total = len(dl_tr), len(dl_tr) * args.epochs
    warm = spe if args.epochs > 1 else spe // 2  # 1 epoch of linear warmup, then cosine to 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(warm, 1) if s < warm else
                                              0.5 * (1 + np.cos(np.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = torch.nn.BCEWithLogitsLoss() if ml else torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    ckpt = os.path.join(args.out_dir, f"ckpt_ft_{args.model}{args.tag}_fold{k}.pt")
    best = -1.0
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, t in tqdm(dl_tr, desc=f"fold {k} ep {ep + 1}/{args.epochs}", leave=False):
            x, t = x.to(device), t.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = crit(model(x).float(), t.float() if ml else t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        sc = common.score(y[va], predict(model, dl_va, ml, device, amp, tta=False), ml)
        flag = ""
        if sc["f1_macro"] >= best:
            best, flag = sc["f1_macro"], " *"
            torch.save(model.state_dict(), ckpt)
        print(f"fold {k} ep {ep + 1}: loss {tot / spe:.4f} val {sc} lr {sched.get_last_lr()[0]:.2e} "
              f"{time.time() - t0:.0f}s{flag}")

    model.load_state_dict(torch.load(ckpt, map_location=device))  # best epoch, then TTA for OOF + test
    oof = predict(model, dl_va, ml, device, amp, tta=True)
    print(f"fold {k} best (TTA): {common.score(y[va], oof, ml)}")
    tp = None
    if tpaths is not None:
        dl_te = DataLoader(DS(np.array(tpaths), None, tf_ev, mask, args.img_size), batch_size=args.bs,
                           num_workers=args.workers)
        tp = predict(model, dl_te, ml, device, amp, tta=True)
    return oof, tp


def main():
    p = common.add_data_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold", type=int, default=-1, help="run only this fold (-1 = all)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="suffix for output names, e.g. _384")
    p.add_argument("--no-amp", action="store_true", help="disable autocast/GradScaler (fallback if AMP fails on the GPU)")
    p.add_argument("--no-pretrained", action="store_true", help="smoke test only")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = common.pick_device(args.device)
    print("device:", device)

    df, y, classes, ml = common.load_train(args)
    print(f"{len(df)} train images, {len(classes)} classes, multilabel={ml}")
    ids, tpaths = common.load_test(args)
    splits = common.make_folds(y, df["group"].values, args.folds, ml)
    todo = range(len(splits)) if args.fold < 0 else [args.fold]

    oof = np.full((len(df), len(classes)), np.nan, np.float32)
    tps = []
    for k in todo:
        tr, va = splits[k]
        o, tp = run_fold(k, tr, va, df, y, classes, ml, tpaths, args, device)
        oof[va] = o
        if tp is not None:
            tps.append(tp)

    ok = ~np.isnan(oof[:, 0])
    print(f"OOF ({ok.sum()}/{len(df)} rows):", common.score(y[ok], oof[ok], ml))
    name = f"ft_{args.model}{args.tag}" + (f"_fold{args.fold}" if args.fold >= 0 else "")
    np.save(os.path.join(args.out_dir, f"oof_{name}.npy"), oof)
    if tps:
        prob = np.mean(tps, 0).astype(np.float32)
        np.save(os.path.join(args.out_dir, f"test_{name}.npy"), prob)
        common.write_submission(ids, prob, classes, ml, os.path.join(args.out_dir, f"sub_{name}.csv"), args.sample_sub)


if __name__ == "__main__":
    main()
