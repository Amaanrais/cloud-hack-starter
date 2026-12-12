# Cloud-type hackathon starter

Classify cloud types from 180° fisheye sky-camera images. Everything is format-agnostic: folder-per-class or CSV,
single- or multi-label (auto-detected). Scripts share `common.py` and the same data flags.

| script | what |
|---|---|
| `embed_baseline.py` | frozen backbone → embeddings → logistic regression. CPU-OK, first submission fast |
| `finetune.py` | full timm fine-tune, grouped CV, rotation aug, 5-view TTA, best ckpt per fold |
| `ensemble.py` | weighted blend of `test_*.npy` + blended OOF score |
| `make_dummy_data.py` | fake data in all layouts to smoke-test |
| `download_weights.py` | pre-cache pretrained weights (do this on good wifi) |

## Setup (night before, on good wifi)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # on the GPU box make sure torch sees CUDA: python -c "import torch;print(torch.cuda.is_available())"
python download_weights.py               # ~600 MB into ~/.cache/huggingface; verify: HF_HUB_OFFLINE=1 python download_weights.py
python make_dummy_data.py                # optional smoke test, see the bottom
```

## Day-of runbook

### 0:00–0:20 (a) Look at the data. Find the groups.

Frames from the same day/sequence are near-duplicates. A random CV split leaks them and **inflates validation
scores**, so the local score stops predicting the leaderboard. Find the grouping key *before* trusting any number.

```bash
ls data | head; head -3 data/train.csv data/sample_submission.csv      # layout, id column, label column(s), id format
find data/train -type f | head -20                                     # filenames: timestamps? sequence ids?
python -c "import pandas as pd; d=pd.read_csv('data/train.csv'); print(d.describe(include='all').T); print(d.iloc[:,1].value_counts())"
```

- Date like `20240531` / `2024-05-31` in filenames → picked up automatically (`[split] grouping by filename regex -> N groups`).
- Other pattern → `--group-regex 'seq(\d+)_'` (one capture group, applied to the filename).
- Grouping info in a CSV column → `--group-col day`.
- If you see `RANDOM split` warning and frames are consecutive, fix it now.
- Class imbalance? Multi-label? (`multilabel=True` is printed.) Image sizes / is the circle centred?
  (`--no-mask` if the corners aren't black or the circle isn't inscribed.)

Set these once (adapt). Arrays work in both bash and zsh:

```bash
# --- folder layout:  data/train/<class>/*.jpg , data/test/*.jpg
DATA=(--train-dir data/train --test-dir data/test)
# --- CSV layout, single label:  image,label  (paths relative to the CSV, or use --image-root)
DATA=(--train-csv data/train.csv --test-csv data/test.csv --sample-sub data/sample_submission.csv)
# --- CSV, multi-label as one string "cirrus stratus" (space ; , | separated): same as above, auto-detected
# --- CSV, multi-label one-hot columns:
DATA=(--train-csv data/train.csv --label-cols clear,cumulus,stratus,cirrus --test-csv data/test.csv --sample-sub data/sample_submission.csv)
# add when needed:  --image-col id  --label-col cloud_type  --test-image-col id  --image-root data/images  --group-regex '...'  --group-col day
```

Use **identical `DATA` flags for every script**, or row order / classes won't line up in `ensemble.py`.

### 0:20 (b) Baseline submission. Must be on the leaderboard by 0:20.

```bash
python embed_baseline.py "${DATA[@]}" --model dinov2_s            # dinov2_s | dinov2_b | convnext_t | effnet_b0 | any timm name
# -> outputs/sub_embed_dinov2_s.csv, test_embed_dinov2_s.npy, oof_embed_dinov2_s.npy; prints per-fold + OOF score
```

Submit `outputs/sub_embed_dinov2_s.csv` immediately. Then, while GPU jobs run, try `--model dinov2_b` (CPU is fine; embeddings are cached).
No GPU and slow? `--workers 4 --bs 64`.

### 0:20–3:30 (c) Fine-tune on the GPU

```bash
# quick look at one fold first (~1/5 of the cost); OOF is NaN for the other folds
python finetune.py "${DATA[@]}" --fold 0 --epochs 10

# full 5-fold (OOF for all rows + fold-averaged TTA test probs)
python finetune.py "${DATA[@]}"
python finetune.py "${DATA[@]}" --model vit_small_patch14_dinov2.lvd142m --lr 5e-5 --tag _dinov2s   # another model (lower lr for ViTs)
python finetune.py "${DATA[@]}" --img-size 384 --bs 16 --tag _384                                   # bigger input
```

Defaults: convnext_tiny, 224px, 10 epochs, bs 32, lr 1e-4, AdamW + cosine (1 epoch warmup), AMP on CUDA only (`--no-amp` if it errors or gives NaN loss),
label smoothing 0.1 (BCE for multi-label), rotation 0–360° + flips + small RRC + brightness/contrast jitter (no hue),
fisheye mask. TTA = original + hflip + rot90/180/270. Best epoch per fold by val `f1_macro`.
`--lr 1e-4` suits convnext; for ViTs/DINOv2 try lower (5e-5), for a small dataset or unstable loss go lower still.
Device order: cuda > mps > cpu (`--device cpu` to force). Checkpoints: `outputs/ckpt_ft_<model><tag>_fold<k>.pt`.

If the OOF score is far above the leaderboard: your split leaks, go back to (a).

### 3:30–4:30 (d) Ensemble and submit

```bash
python ensemble.py outputs/test_embed_dinov2_b.npy outputs/test_ft_convnext_tiny.fb_in22k_ft_in1k.npy \
    outputs/test_ft_vit_small_patch14_dinov2.lvd142m_dinov2s.npy --weights 1 2 2 "${DATA[@]}"
# -> prints each model's OOF + the blend's OOF, writes outputs/sub_ensemble.csv
```

`test_X.npy` is paired with `oof_X.npy` in the same folder. Only rows validated by *every* model are scored (so
`--fold 0` files score on 1/5 of the data). A model whose own score looks like chance means its OOF came from different
data flags/row order. Pick weights by OOF, don't over-tune them.

### Last 30 min

Re-train nothing new. Re-run `ensemble.py`, check the id/label columns against `sample_submission.csv`, submit.

## Smoke test (CPU, ~2 min)

```bash
python make_dummy_data.py     # data_dummy/{folder,csv,csv_multilabel}
T=(--model efficientnet_b0 --no-pretrained --epochs 1 --bs 8 --workers 0 --device cpu)
python finetune.py --train-dir data_dummy/folder/train --test-dir data_dummy/folder/test "${T[@]}"
python finetune.py --train-csv data_dummy/csv/train.csv --test-csv data_dummy/csv/test.csv --sample-sub data_dummy/csv/sample_submission.csv "${T[@]}"
python finetune.py --train-csv data_dummy/csv_multilabel/train.csv --label-cols clear,cumulus,stratus,cirrus \
    --test-csv data_dummy/csv_multilabel/test.csv --sample-sub data_dummy/csv_multilabel/sample_submission.csv "${T[@]}"
```

(`embed_baseline.py` takes the same data flags; use `--model effnet_b0 --no-pretrained --workers 0 --device cpu`.)
