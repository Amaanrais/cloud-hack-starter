"""Blend test-prob .npy files (weighted mean) and write a submission. Reports blend OOF when oof_* files exist.

A test file test_<name>.npy is paired with oof_<name>.npy in the same folder. Pass the same data args you
trained with (they give the class list, test ids and sample-submission format).

Example:
  python ensemble.py outputs/test_embed_dinov2_b.npy outputs/test_ft_convnext_tiny.fb_in22k_ft_in1k.npy \\
      --weights 1 2 --train-dir data/train --test-dir data/test --out outputs/sub_ensemble.csv
"""
import argparse
import os

import numpy as np

import common


def main():
    p = common.add_data_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("files", nargs="+", help="test_*.npy prob files")
    p.add_argument("--weights", type=float, nargs="+", help="one weight per file (default: equal)")
    p.add_argument("--out", help="default: <out-dir>/sub_ensemble.csv")
    args = p.parse_args()
    w = np.array(args.weights or [1.0] * len(args.files), dtype=np.float64)
    assert len(w) == len(args.files), f"{len(w)} weights for {len(args.files)} files"
    w = w / w.sum()

    df, y, classes, ml = common.load_train(args)
    ids, _ = common.load_test(args)
    assert ids is not None, "need --test-dir or --test-csv for the ids"

    tests, oofs = [], []
    for f in args.files:
        t = np.load(f)
        assert t.shape == (len(ids), len(classes)), f"{f}: shape {t.shape}, expected {(len(ids), len(classes))}"
        tests.append(t)
        o = os.path.join(os.path.dirname(f), os.path.basename(f).replace("test_", "oof_", 1))
        oofs.append(np.load(o) if os.path.exists(o) else None)
        print(f"{os.path.basename(f)}  w={w[len(tests) - 1]:.2f}  oof={'yes' if oofs[-1] is not None else 'MISSING'}")

    if all(o is not None for o in oofs):
        oof = sum(wi * o for wi, o in zip(w, oofs))
        ok = np.isfinite(oof).all(1)  # single-fold runs leave NaN rows; score only rows every model validated
        print(f"scored on {ok.sum()}/{len(ok)} train rows")
        for f, o in zip(args.files, oofs):
            print(f"  {os.path.basename(f)}: {common.score(y[ok], o[ok], ml)}")
        print(f"  BLEND: {common.score(y[ok], oof[ok], ml)}")
    else:
        print("OOF score skipped: not every test file has a matching oof_ file")

    prob = sum(wi * t for wi, t in zip(w, tests))
    os.makedirs(args.out_dir, exist_ok=True)
    common.write_submission(ids, prob, classes, ml, args.out or os.path.join(args.out_dir, "sub_ensemble.csv"), args.sample_sub)


if __name__ == "__main__":
    main()
