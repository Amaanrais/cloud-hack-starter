"""Pre-download pretrained timm weights into the HF cache so nothing downloads on venue wifi.

  python download_weights.py                 # all four
  python download_weights.py --models convnext_tiny.fb_in22k_ft_in1k
"""
import argparse

import timm
from huggingface_hub import constants

MODELS = [
    "vit_small_patch14_dinov2.lvd142m",
    "vit_base_patch14_dinov2.lvd142m",
    "convnext_tiny.fb_in22k_ft_in1k",
    "efficientnet_b0.ra_in1k",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=MODELS)
    args = p.parse_args()
    print("HF cache:", constants.HF_HUB_CACHE)
    failed = []
    for name in args.models:
        try:
            m = timm.create_model(name, pretrained=True)  # downloads (or hits the cache) and loads
            print(f"ok   {name}  ({sum(x.numel() for x in m.parameters()) / 1e6:.1f}M params)")
        except Exception as e:
            print(f"FAIL {name}: {type(e).__name__}: {e}")
            failed.append(name)
    if failed:
        raise SystemExit(f"{len(failed)} download(s) failed: {failed}")
    print("all cached. Offline check: HF_HUB_OFFLINE=1 python download_weights.py")


if __name__ == "__main__":
    main()
