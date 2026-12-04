# crackssl: self-supervised features for UAV pavement-damage classification

Dataset: Kaggle `patelravi07/enhanced-uav-pdd`, with 6 classes: Alligator, Longitudinal, Oblique and Transverse crack, Pothole, Repair.

| File | What it does |
|---|---|
| `common.py` | Shared code: dataset reading, group split, crops, backbones and the **evaluation harness**. |
| `01_prepare_data.py` | Audits the data, makes the leak-free split, and cuts square object crops plus SSL tiles. |
| `02_evaluate.py` | Runs the identical frozen evaluation on any backbone: kNN, linear probe, label-efficiency curve and k-means. |
| `03_pretrain_dino.py` | DINO self-supervised pretraining, from DINOv2 or from scratch. Resumable. |
| `04_train_classifier.py` | Supervised training and fine-tuning. Produces the deliverable classifier. |

## 1. Put the code on Kaggle (once)
1. Go to kaggle.com → **Datasets** → **New Dataset**. Upload the five `.py` files and name the dataset `crackssl-code`.
2. Create a new notebook, then **Add Input** and attach:
   - `crackssl-code`
   - `enhanced-uav-pdd` (filter by *Datasets*)
3. Under Settings, set **Accelerator** to *GPU T4 x2* or *P100*, and turn **Internet** on. Internet is needed to download pretrained weights.

The first cell of every notebook:

```python
!cp $(dirname $(find /kaggle/input -name common.py | head -1))/*.py /kaggle/working/
%cd /kaggle/working
!pip -q install timm   # usually preinstalled already
```

After editing a `.py` file locally, upload a new version of the `crackssl-code` dataset.

## 2. Run order

Outputs go to `/kaggle/working/crackssl/`.

```python
# Step 1: audit only. Read the printout, especially the file-name GROUPS
!python 01_prepare_data.py --audit_only

# Step 2: split + crops + tiles. Takes a few minutes; deterministic, so rerunning gives the same split
!python 01_prepare_data.py
# then look at /kaggle/working/crackssl/crop_examples.png

# Step 3: baselines A, B, C (minutes)
!python 02_evaluate.py --backbones resnet18_random resnet50_in1k dinov2_vits14

# Step 4: supervised from scratch (F), then evaluate its frozen backbone the same way
!python 04_train_classifier.py --backbone resnet18_random --name sup_resnet18_scratch --epochs 60 --lr_backbone 1e-3
!python 02_evaluate.py --ckpt crackssl/runs/sup_resnet18_scratch/backbone.pth --name sup_resnet18_scratch

# Step 5: SSL pretraining. LONG runs: use "Save Version -> Save & Run All (Commit)"
!python 03_pretrain_dino.py --arch vit_small_patch14_dinov2 --init pretrained   # D  (~30 epochs)
!python 03_pretrain_dino.py --arch resnet18 --init scratch                      # E2 (~150 epochs)
!python 03_pretrain_dino.py --arch vit_small_patch14_dinov2 --init scratch      # E1 (~150 epochs)
!python 02_evaluate.py --ckpt crackssl/runs/dino_vits14_pretrained/backbone_best.pth --name dino_vits14_pretrained

# Step 6: ablations
!python 03_pretrain_dino.py --arch vit_small_patch14_dinov2 --init pretrained --rotate   # rotation on
!python 02_evaluate.py --backbones dinov2_vits14 --size 448                             # resolution

# Step 7: the final classifier: fine-tune the best backbone (chosen by VAL, not test)
!python 04_train_classifier.py --backbone crackssl/runs/dino_vits14_pretrained/backbone_best.pth --name final

# Any time: the comparison table + label-efficiency plot
!python 02_evaluate.py --summary

# After changing the evaluation code: re-score every saved feature file (seconds, no backbones)
!python 02_evaluate.py --rescore
```

### Long runs and sessions that end
- Interactive Kaggle sessions stop when you close the tab. For pretraining, use **Save & Run All (Commit)**: it runs in the background for up to 12 hours.
  - `03_pretrain_dino.py` stops itself cleanly before 11 hours (`--time_limit_hours`).
- **To continue a run:** attach that notebook version's output as an input in a new notebook, rerun `01_prepare_data.py` (same split), and add `--resume /kaggle/input/<that output>/crackssl/runs/<name>/checkpoint.pth`.
- **Time one epoch first** (run with `--epochs 1`), then decide how many epochs fit your weekly GPU budget.
- If you run out of GPU memory, use `--batch_size 32`.

## 3. Colab instead
```python
from google.colab import userdata, drive
import os
os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")   # from Colab Secrets (key icon)
os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
drive.mount("/content/drive")
os.environ["CRACKSSL_OUT"] = "/content/drive/MyDrive/crackssl"     # survives disconnects (slower disk)
!pip -q install timm kagglehub
# upload the .py files to the Colab file panel (or Drive), then run the same commands as above
```
Free Colab disconnects often, so it's best for analysis and short runs. Use Kaggle for long pretraining.

## 4. Things to check before trusting any number
1. **Groups.** The file names are just `image1` … `image2426`, so copies of one photo are found from the content in two stages:
   - An image hash, checked against all flips and rotations, nominates candidate pairs. On its own it's too coarse, because different roads can have identical hashes.
   - Each candidate pair is then confirmed by pixel correlation (≥ `--dup_min_corr`, default 0.98). Matching box layouts also link images.

   The audit showed that **every photo is stored 3 times** (an original plus 2 copies). That means about 809 distinct photos, and the default groups them into triples.

   Overlapping frames of the same road (correlation about 0.85–0.95) are **not** grouped, because there's no clean cut-off between them and unrelated roads. Mention this limitation in your report. It inflates every backbone's scores similarly.

   Open `duplicate_pairs.png`. The LINKED rows must show the same scene, possibly flipped or brightened, and the REJECTED rows must not be exact copies.
2. **Classes.** Labels outside the 6 classes are dropped, with a printed count. The audit found 25 objects labelled "New Crack".
3. **`crop_examples.png`.** Crops should be square and centred on the damage, and a longitudinal crack must still look longitudinal.
4. **Test is used once.** Every choice (epochs, C, backbone, learning rate) is made on **val**. Report test at the end.

## 5. What each output means
- `results/<name>_<size>.json` holds:
  - kNN and linear-probe macro-F1 and accuracy on test
  - the best C (chosen on val) and per-class F1
  - the label-efficiency curve (mean ± std over 3 seeds)
  - k-means NMI, ARI and mapped macro-F1
- `results/summary.csv` and `results/label_efficiency.png`: every backbone compared.
- The linear probe is a class-balanced logistic regression (same objective as scikit-learn's), fitted with L-BFGS on the GPU.
  - C is searched over 1e-4 … 10 and chosen on val. Off-the-shelf pretrained features need small C; supervised features need large C.
  - If the best C lands at either end of the grid, a WARNING is printed; widen `PROBE_CS` in `common.py`.
- `runs/<name>/history.json`: the training curve. For DINO runs this includes the kNN val score every 5 epochs.
  - If the kNN score **falls** during continued pretraining of DINOv2, the model is forgetting its pretrained features. Lower `--lr` or stop earlier.
