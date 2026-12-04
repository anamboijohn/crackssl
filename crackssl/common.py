"""
common.py - code shared by every script in the UAV crack SSL project.

Anything that more than one experiment needs lives here, so that every
experiment uses exactly the same data, split, transforms and evaluation.
If two backbones get different scores, the only thing that changed is the
backbone.

Sections
  1. Paths and reproducibility
  2. Reading the dataset (Pascal VOC XML)
  3. Grouping images by source photo (for a leak-free split)
  4. Square crops around each object
  5. PyTorch datasets and transforms
  6. Backbones (random / ImageNet / DINOv2 / our own checkpoints)
  7. Evaluation harness (kNN, linear probe, label efficiency, clustering)
"""
import os
import re
import glob
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

# ImageNet statistics. Every backbone here was trained (or will be trained) with
# these, so all inputs are normalised the same way.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Crops are stored at this size. Models resize them down (224) or use them as
# they are (448, for the resolution ablation).
CROP_STORE_SIZE = 448


# ---------------------------------------------------------------------------
# 1. Paths and reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def num_workers():
    if os.environ.get("CRACKSSL_WORKERS"):
        return int(os.environ["CRACKSSL_WORKERS"])
    return min(8, os.cpu_count() or 2)


def out_dir():
    """Where every output goes. Override with the CRACKSSL_OUT environment variable."""
    d = os.environ.get("CRACKSSL_OUT")
    if not d:
        if os.path.isdir("/kaggle/working"):
            d = "/kaggle/working/crackssl"
        elif os.path.isdir("/content"):  # Google Colab (local disk: fast)
            d = "/content/crackssl"
        else:
            d = os.path.abspath("crackssl_out")
    os.makedirs(d, exist_ok=True)
    return d


def find_dataset():
    """
    Returns (list of XML annotation files, {image stem: image path}).

    Looks in CRACKSSL_DATA, then /kaggle/input, and finally downloads the dataset
    with kagglehub (needs Internet on Kaggle, or Kaggle credentials on Colab).
    """
    candidates = [os.environ.get("CRACKSSL_DATA"), "/kaggle/input"]
    for root in candidates:
        if root and os.path.isdir(root):
            xmls, imgs = _scan(root)
            if xmls and imgs:
                return xmls, imgs
    import kagglehub
    root = kagglehub.dataset_download("patelravi07/enhanced-uav-pdd")
    xmls, imgs = _scan(root)
    if not xmls:
        raise FileNotFoundError(f"No XML annotations found under {root}")
    return xmls, imgs


def _scan(root):
    xmls, imgs = [], {}
    for d, _, files in os.walk(root):
        for f in files:
            stem, ext = os.path.splitext(f)
            ext = ext.lower()
            if ext == ".xml":
                xmls.append(os.path.join(d, f))
            elif ext in (".jpg", ".jpeg", ".png"):
                imgs[stem] = os.path.join(d, f)
    return sorted(xmls), imgs


# ---------------------------------------------------------------------------
# 2. Reading the dataset
# ---------------------------------------------------------------------------
def parse_annotations(xml_files, img_index):
    """
    Returns two DataFrames:
      images:  one row per image   (image_id, path, W, H)
      objects: one row per object  (image_id, obj, cls, xmin, ymin, xmax, ymax)
    """
    images, objects, missing = [], [], 0
    for f in xml_files:
        root = ET_parse(f)
        stem = os.path.splitext(os.path.basename(f))[0]
        fname = root.findtext("filename") or ""
        path = img_index.get(stem) or img_index.get(os.path.splitext(os.path.basename(fname))[0])
        if path is None:
            missing += 1
            continue
        W = int(float(root.findtext("size/width") or 0))
        H = int(float(root.findtext("size/height") or 0))
        if W <= 0 or H <= 0:  # size missing in the XML: read it from the image header
            with Image.open(path) as im:
                W, H = im.size
        images.append(dict(image_id=stem, path=path, W=W, H=H))
        for k, o in enumerate(root.findall("object")):
            b = o.find("bndbox")
            if b is None:
                continue
            x1, y1, x2, y2 = (float(b.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax"))
            objects.append(dict(image_id=stem, obj=k, cls=(o.findtext("name") or "").strip(),
                                xmin=x1, ymin=y1, xmax=x2, ymax=y2))
    if missing:
        print(f"WARNING: {missing} annotation files had no matching image and were skipped")
    return pd.DataFrame(images), pd.DataFrame(objects)


def ET_parse(f):
    import xml.etree.ElementTree as ET
    return ET.parse(f).getroot()


# ---------------------------------------------------------------------------
# 3. Grouping by source photo
# ---------------------------------------------------------------------------
# Tiles and augmented copies of the same drone photo must stay in the same split.
# Otherwise the test set contains near-copies of training images and every score
# is inflated (leakage).
#
# This is a HEURISTIC built from the file-name pattern. Check its printout in
# 01_prepare_data.py, and edit this function if the groups look wrong. If it is
# wrong, make it wrong in the SAFE direction: merging too many images into one
# group costs a little split flexibility, but splitting copies apart causes leakage.
TILE_WORDS = {"top", "bottom", "left", "right", "center", "centre", "middle", "mid",
              "tl", "tr", "bl", "br", "upper", "lower"}
AUG_TOKEN = re.compile(r"^(r|rot|rotate|rotated|flip|flipped|aug|hflip|vflip)\d*$")


def source_id(stem):
    s = stem.lower()
    s = re.sub(r"\.rf\.[0-9a-f]+$", "", s)       # Roboflow adds '.rf.<hash>'
    s = re.sub(r"[_.](jpg|jpeg|png)$", "", s)    # Roboflow keeps '_jpg' from the old name
    tokens = [t for t in re.split(r"[_\-\s.]+", s) if t]
    keep = [t for t in tokens if t not in TILE_WORDS and not AUG_TOKEN.match(t)]
    return "_".join(keep) if keep else s


# The file names of this dataset turned out to be plain 'image1' ... 'image2426', so the
# name heuristic above finds nothing. Copies of one photo (flipped, rotated, brightened:
# the dataset is called "enhanced") can only be found from the CONTENT.
#
# The first audit on Kaggle showed why ONE signal is not enough: drone shots of plain road
# all look alike to a coarse hash. Exact mirror copies had distance 0, but two DIFFERENT
# roads also had distance 5, and chains of such links glued 864 images into one group.
# So the search runs in two stages:
#
#   1) candidates: a 256-bit median hash (16x16 grey, bit = brighter than the median),
#      compared under all 8 flips/rotations. Cheap, finds every possible copy, but loose.
#   2) verification: for each candidate pair, the pixel correlation of 64x64 grey
#      thumbnails (each standardised to mean 0 / std 1, so brightness and contrast changes
#      do not matter), under the best of the 8 flips/rotations. A real copy scores ~0.99;
#      two different roads with a similar layout score clearly lower.
#
#   Independently, b) box layout: an augmented copy keeps the same boxes (flipped/rotated
#   with the image). Two images whose full set of >= 2 boxes matches are linked directly.
#
# Images linked by a VERIFIED hash pair or by the box layout share a group (union-find).
_DIHEDRAL = ["id", "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "anti_transpose"]
THUMB = 64


def _dihedral_arr(a, t):
    return {"id": a, "rot90": np.rot90(a, 1), "rot180": np.rot90(a, 2), "rot270": np.rot90(a, 3),
            "flip_h": a[:, ::-1], "flip_v": a[::-1, :], "transpose": a.T,
            "anti_transpose": np.rot90(a, 2).T}[t]


def _dihedral_xy(x, y, t):
    """Same transforms as _dihedral_arr, on normalised (0..1) coordinates (x = column, y = row)."""
    return {"id": (x, y), "rot90": (y, 1 - x), "rot180": (1 - x, 1 - y), "rot270": (1 - y, x),
            "flip_h": (1 - x, y), "flip_v": (x, 1 - y), "transpose": (y, x),
            "anti_transpose": (1 - y, 1 - x)}[t]


def image_thumb(path):
    """64x64 grey thumbnail, standardised (mean 0, std 1) so brightness/contrast do not matter."""
    with Image.open(path) as im:
        im.draft("L", (im.width // 8, im.height // 8))  # JPEG: decode at 1/8 size, much faster
        a = np.asarray(im.convert("L").resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def thumb_hash(t, size=16):
    """256-bit median hash from a thumbnail, for each of the 8 flips/rotations -> (8, 256) bool."""
    k = t.shape[0] // size
    a = t.reshape(size, k, size, k).mean(axis=(1, 3))
    return np.stack([(v > np.median(v)).ravel() for v in (_dihedral_arr(a, d) for d in _DIHEDRAL)])


def thumbs_all(images, cache=None):
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if "t" in z and list(z["ids"]) == list(images.image_id):
            return z["t"]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        t = np.stack(list(ex.map(image_thumb, images.path)))
    if cache:
        np.savez_compressed(cache, t=t, ids=np.array(images.image_id))
    return t


def hash_distances(h, chunk=256):
    """
    For every pair of images: the smallest Hamming distance over the 8 flips/rotations of the
    second image. Returns (N, N) uint16 with a large value on the diagonal.
    """
    n, _, bits = h.shape
    packed = np.packbits(h, axis=2)                      # (N, 8, bits/8) uint8
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
    ref = packed[:, 0]                                   # untransformed hash of each image
    D = np.full((n, n), bits + 1, dtype=np.uint16)
    for i in range(0, n, chunk):
        a = ref[i:i + chunk, None, :]                    # (c, 1, B)
        best = None
        for t in range(packed.shape[1]):
            d = popcount[a ^ packed[None, :, t]].sum(-1, dtype=np.uint16)   # (c, N)
            best = d if best is None else np.minimum(best, d)
        D[i:i + chunk] = best
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, bits + 1)
    return D


def pair_correlation(thumbs, ia, ib, chunk=4000):
    """Pixel correlation of thumbs[ia[k]] and thumbs[ib[k]], best over the 8 flips/rotations of b."""
    n = len(thumbs)
    flat = thumbs.reshape(n, -1)
    out = np.empty(len(ia), dtype=np.float32)
    for s in range(0, len(ia), chunk):
        a, b = flat[ia[s:s + chunk]], thumbs[ib[s:s + chunk]]
        best = np.full(len(a), -1.0, dtype=np.float32)
        for d in _DIHEDRAL:
            bt = np.stack([_dihedral_arr(x, d) for x in b]).reshape(len(b), -1)
            best = np.maximum(best, (a * bt).mean(1))
        out[s:s + chunk] = best
    return out


def box_signatures(images, objects, ndigits=2):
    """{signature: [image_ids]} where a signature is an image's box layout under one flip/rotation.
    Images with fewer than 2 boxes are skipped: a single box matches by chance too easily."""
    size = dict(zip(images.image_id, zip(images.W, images.H)))
    sigs = {}
    for image_id, objs in objects.groupby("image_id"):
        if len(objs) < 2:
            continue
        W, H = size[image_id]
        for t in _DIHEDRAL:
            boxes = []
            for o in objs.itertuples():
                (xa, ya), (xb, yb) = (_dihedral_xy(o.xmin / W, o.ymin / H, t),
                                      _dihedral_xy(o.xmax / W, o.ymax / H, t))
                boxes.append((o.cls, round(min(xa, xb), ndigits), round(min(ya, yb), ndigits),
                              round(max(xa, xb), ndigits), round(max(ya, yb), ndigits)))
            sigs.setdefault(tuple(sorted(boxes)), set()).add(image_id)
    return sigs


def duplicate_groups(images, objects, hash_threshold=20, min_corr=0.98, cache=None):
    """
    Returns (group label per image, DataFrame of candidate/linked pairs, hash distance matrix).
    Pair columns: a, b, reason ('hash', 'boxes', 'name'), dist (hash bits), corr, linked.
    Also merges the file-name heuristic source_id(), in case names do carry information.
    """
    ids = list(images.image_id)
    index = {s: i for i, s in enumerate(ids)}
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    thumbs = thumbs_all(images, cache)
    D = hash_distances(np.stack([thumb_hash(t) for t in thumbs]))

    rows = []
    ia, ib = np.nonzero(np.triu(D <= hash_threshold, 1))
    corr = pair_correlation(thumbs, ia, ib)
    for a, b, c in zip(ia, ib, corr):
        ok = bool(c >= min_corr)
        if ok:
            union(a, b)
        rows.append((ids[a], ids[b], "hash", int(D[a, b]), float(c), ok))

    box_pairs = set()  # one layout matches under several flips/rotations: count each pair once
    for members in box_signatures(images, objects).values():
        members = sorted(members, key=index.get)
        box_pairs.update((members[0], m) for m in members[1:])
    box_pairs = sorted(box_pairs)
    if box_pairs:
        ba = np.array([index[a] for a, _ in box_pairs])
        bb = np.array([index[b] for _, b in box_pairs])
        bc = pair_correlation(thumbs, ba, bb)
        for (a, b), i, j, c in zip(box_pairs, ba, bb, bc):
            union(i, j)
            rows.append((a, b, "boxes", int(D[i, j]), float(c), True))

    by_name = {}
    for s in ids:
        by_name.setdefault(source_id(s), []).append(index[s])
    for members in by_name.values():
        for m in members[1:]:
            union(members[0], m)
            rows.append((ids[members[0]], ids[m], "name", int(D[members[0], m]), float("nan"), True))

    pairs = pd.DataFrame(rows, columns=["a", "b", "reason", "dist", "corr", "linked"])
    groups = [ids[find(i)] for i in range(len(ids))]
    return groups, pairs, D


# The six classes of the dataset description. Any other label (the audit found 25 objects
# called "New Crack") is dropped: it is not one of the defined damage types and 25 examples
# are too few to train or score a class reliably.
CLASSES = ["Alligator crack", "Longitudinal crack", "Oblique crack", "Pothole", "Repair",
           "Transverse crack"]


def filter_classes(objects):
    keep = objects.cls.isin(CLASSES)
    dropped = objects.loc[~keep, "cls"].value_counts()
    return objects[keep].reset_index(drop=True), dropped


def group_split(images, objects, val_frac=0.15, test_frac=0.15, seed=0):
    """
    Assigns every image to train / val / test so that
      - all images of one source photo (group) land in the same split, and
      - class proportions are roughly equal across splits (stratified).
    Returns the images DataFrame with a 'split' column.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_folds = 20
    n_test = round(test_frac * n_folds)
    n_val = round(val_frac * n_folds)
    group_of = dict(zip(images.image_id, images.group))
    obj = objects.copy()
    obj["group"] = obj.image_id.map(group_of)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of_group = {}
    for fold, (_, idx) in enumerate(sgkf.split(obj, obj.cls, obj.group)):
        for g in obj.group.iloc[idx].unique():
            fold_of_group[g] = fold

    def split_of_fold(f):
        return "test" if f < n_test else ("val" if f < n_test + n_val else "train")

    def split_of_group(g):
        if g in fold_of_group:
            return split_of_fold(fold_of_group[g])
        # An image with no objects: give it a stable, pseudo-random fold
        return split_of_fold(int(hash_str(g), 16) % n_folds)

    images = images.copy()
    images["split"] = images.group.map(split_of_group)
    # Sanity check: no group may appear in two splits
    assert images.groupby("group").split.nunique().max() == 1, "a group leaked across splits"
    return images


def hash_str(s):
    import hashlib
    return hashlib.md5(s.encode()).hexdigest()


# ---------------------------------------------------------------------------
# 4. Square crops around each object
# ---------------------------------------------------------------------------
def square_box(xmin, ymin, xmax, ymax, W, H, ctx_frac=0.1, min_ctx=16, min_side=64):
    """
    A SQUARE window around the box, with some context.

    Why square: resizing a non-square crop to 224x224 stretches it, which changes
    the crack's angle. Angle is exactly what separates longitudinal, transverse and
    oblique cracks, so the crop must keep the true geometry.

    Why clamp instead of padding: a crack longer than the image height cannot fit in
    a square. Padding with black would add an artificial cue that correlates with
    crack length. Clamping only cuts off the ends of very long cracks, which doesn't
    change their class.
    """
    bw, bh = xmax - xmin, ymax - ymin
    side = max(bw, bh) + 2 * max(min_ctx, ctx_frac * max(bw, bh))
    side = min(max(side, min_side), W, H)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    x0 = min(max(cx - side / 2, 0), W - side)
    y0 = min(max(cy - side / 2, 0), H - side)
    return int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))


# ---------------------------------------------------------------------------
# 5. Datasets and transforms
# ---------------------------------------------------------------------------
def load_prepared(root=None):
    """Loads what 01_prepare_data.py produced."""
    root = root or out_dir()
    path = os.path.join(root, "objects.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run 01_prepare_data.py first")
    objects = pd.read_csv(path)
    with open(os.path.join(root, "classes.json")) as f:
        classes = json.load(f)
    splits = {s: objects[objects.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return splits, classes


class CropDataset(torch.utils.data.Dataset):
    """Object crops with their class labels (labels are ignored during SSL)."""

    def __init__(self, df, transform, root=None):
        root = root or out_dir()
        self.paths = [os.path.join(root, p) for p in df.crop_path]
        self.labels = df.label.to_numpy() if "label" in df else np.zeros(len(df), dtype=int)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])


class Rot90:
    """Random rotation by 0/90/180/270 degrees. Used ONLY in the rotation ablation:
    a 90-degree turn makes a longitudinal crack look transverse."""

    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3), expand=True)


def eval_transform(size=224):
    from torchvision import transforms as T
    return T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform(size=224, rotate=False):
    """Supervised-training augmentations. Each one should leave the crack class unchanged:
    - crop of 60-100% of the area and near-square aspect (angles barely change)
    - horizontal/vertical flip: a longitudinal crack stays longitudinal, an oblique one stays oblique
    - colour jitter: lighting and asphalt colour vary between flights
    No rotation (unless rotate=True for the ablation)."""
    from torchvision import transforms as T
    ops = [Rot90()] if rotate else []
    ops += [T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.9, 1.1),
                                interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.02)], p=0.8),
            T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


# ---------------------------------------------------------------------------
# 6. Backbones
# ---------------------------------------------------------------------------
# A backbone maps an image to ONE feature vector (num_classes=0 removes timm's
# classifier). Every backbone is evaluated with the same harness.
NAMED_BACKBONES = {
    # name               timm architecture                     load pretrained weights?
    "resnet18_random": ("resnet18", False),                    # A: floor, no learning at all
    "resnet50_in1k": ("resnet50.tv_in1k", True),               # B: ImageNet supervised
    "dinov2_vits14": ("vit_small_patch14_dinov2.lvd142m", True),  # C: generic SSL features
}


def create_backbone(arch, pretrained, drop_path=0.0):
    import timm
    kw = dict(pretrained=pretrained, num_classes=0)
    if arch.startswith("vit"):
        # Always build ViTs for 224 input. dynamic_img_size lets the same weights accept
        # other sizes (98 px local crops, 448 px resolution ablation) by interpolating
        # the position embeddings.
        kw.update(img_size=224, dynamic_img_size=True, drop_path_rate=drop_path)
    return timm.create_model(arch, **kw)


def load_backbone(name_or_ckpt):
    """Either a NAMED_BACKBONES key, or the path to a .pth saved by our scripts."""
    if name_or_ckpt in NAMED_BACKBONES:
        arch, pretrained = NAMED_BACKBONES[name_or_ckpt]
        return create_backbone(arch, pretrained), arch
    ckpt = torch.load(name_or_ckpt, map_location="cpu", weights_only=False)
    model = create_backbone(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["backbone"])
    return model, ckpt["arch"]


def save_backbone(model, arch, path, **extra):
    torch.save(dict(arch=arch, backbone=model.state_dict(), **extra), path)


# ---------------------------------------------------------------------------
# 7. Evaluation harness
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_features(model, df, size=224, batch_size=None, root=None):
    """Frozen features for every crop in df (no augmentation)."""
    dev = device()
    batch_size = batch_size or int(os.environ.get("CRACKSSL_EVAL_BATCH", 128))
    dl = torch.utils.data.DataLoader(CropDataset(df, eval_transform(size), root),
                                     batch_size=batch_size, shuffle=False,
                                     num_workers=num_workers(), pin_memory=dev == "cuda")
    model = model.eval().to(dev)
    feats = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            feats.append(model(x.to(dev, non_blocking=True)).float().cpu())
    return torch.cat(feats).numpy()


def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def knn_predict(train_f, train_y, test_f, n_classes, k=20, T=0.07):
    """
    Weighted k-nearest-neighbours on cosine similarity (the DINO protocol).
    No training at all: if crops of the same class lie close together in
    feature space, this works. It directly measures feature quality.
    """
    tr = torch.from_numpy(l2norm(train_f)).float()
    te = torch.from_numpy(l2norm(test_f)).float()
    ytr = torch.tensor(np.array(train_y), dtype=torch.long)
    k = min(k, len(tr))
    preds = []
    for chunk in te.split(1024):
        sims, idx = (chunk @ tr.T).topk(k, dim=1)
        votes = torch.zeros(len(chunk), n_classes).scatter_add_(1, ytr[idx], (sims / T).exp())
        preds.append(votes.argmax(1))
    return torch.cat(preds).numpy()


PROBE_CS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0)


def fit_logreg(X, y, n_classes, C, init=None, max_iter=1000):
    """
    Multinomial logistic regression, class_weight='balanced', L2 penalty on the
    weights (not the bias). Minimises exactly sklearn's objective
        0.5*||W||^2 + C * sum_i w_i * CE_i
    (divided by C*sum(w) for better conditioning), with L-BFGS in float32 on the GPU
    when there is one. Same model as sklearn's LogisticRegression, far faster here.
    X, y: torch tensors on the target device. Returns (W, b).
    """
    counts = torch.bincount(y, minlength=n_classes).float()
    cw = torch.where(counts > 0, len(y) / (n_classes * counts.clamp(min=1)), torch.zeros_like(counts))
    w = cw[y]
    S = w.sum()
    if init is None:
        W = torch.zeros(X.shape[1], n_classes, dtype=X.dtype, device=X.device, requires_grad=True)
        b = torch.zeros(n_classes, dtype=X.dtype, device=X.device, requires_grad=True)
    else:
        W, b = (t.detach().clone().requires_grad_(True) for t in init)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-9,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        ce = F.cross_entropy(X @ W + b, y, reduction="none")
        loss = (w * ce).sum() / S + (W * W).sum() / (2 * C * S)
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def linear_probe(train_f, train_y, val_f, val_y, test_f, Cs=PROBE_CS, warn=False):
    """
    Logistic regression on frozen (standardised) features. The regularisation
    strength C is chosen on VAL, never on test. class_weight='balanced' so rare
    classes count as much as common ones (we report macro-F1).
    The C grid is wide: pretrained features need strong regularisation (small C);
    if the best C is still at an end of the grid, warn=True prints a warning.
    Returns (test predictions, best C, val macro-F1).
    """
    from sklearn.metrics import f1_score
    dev = device()
    mu, sd = train_f.mean(0), train_f.std(0)          # = StandardScaler fitted on train
    sd = np.where(sd > 0, sd, 1.0)
    t = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32)).to(dev)
    trf, vaf, tef = t(train_f), t(val_f), t(test_f)
    ytr = torch.from_numpy(np.asarray(train_y, dtype=np.int64)).to(dev)
    n = int(max(np.max(train_y), np.max(val_y))) + 1
    best, prev = None, None
    for C in sorted(Cs):                      # small -> large C, warm-started
        prev = fit_logreg(trf, ytr, n, C, init=prev)
        W, b = prev
        f1 = f1_score(val_y, (vaf @ W + b).argmax(1).cpu().numpy(), average="macro")
        if best is None or f1 > best[0]:
            best = (f1, C, W, b)
    f1, C, W, b = best
    if warn and C in (min(Cs), max(Cs)):
        print(f"  WARNING: best C={C} is at the edge of the grid {sorted(Cs)}; widen it.")
    return (tef @ W + b).argmax(1).cpu().numpy(), C, f1


def stratified_subset(y, frac, seed):
    """frac of each class (at least one example per class)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        n = max(1, int(round(frac * len(ids))))
        idx.extend(rng.choice(ids, n, replace=False))
    return np.sort(np.array(idx))


def cluster_eval(train_f, train_y, test_f, test_y, n_classes, seed=0):
    """
    k-means with k = number of classes. Clusters have no names, so each cluster is
    matched to one class with the Hungarian algorithm on the TRAIN split only. The
    mapping is then frozen and applied to test. This is the fair way to name
    clusters: the test labels never influence the mapping (unlike Crack-Segmenter's
    evaluation).
    NMI/ARI need no mapping at all.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import (normalized_mutual_info_score, adjusted_rand_score,
                                 f1_score, accuracy_score)
    from scipy.optimize import linear_sum_assignment

    km = KMeans(n_clusters=n_classes, n_init=10, random_state=seed).fit(l2norm(train_f))
    tr_c, te_c = km.labels_, km.predict(l2norm(test_f))
    M = np.zeros((n_classes, n_classes))
    for c, y in zip(tr_c, train_y):
        M[c, y] += 1
    rows, cols = linear_sum_assignment(-M)
    mapping = dict(zip(rows, cols))
    te_pred = np.array([mapping[c] for c in te_c])
    return dict(nmi=float(normalized_mutual_info_score(test_y, te_c)),
                ari=float(adjusted_rand_score(test_y, te_c)),
                mapped_macro_f1=float(f1_score(test_y, te_pred, average="macro")),
                mapped_acc=float(accuracy_score(test_y, te_pred)))


def scores(y_true, y_pred):
    from sklearn.metrics import f1_score, accuracy_score
    return dict(macro_f1=float(f1_score(y_true, y_pred, average="macro")),
                acc=float(accuracy_score(y_true, y_pred)))


def save_confusion(y_true, y_pred, classes, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return cm.tolist()


def evaluate_backbone(name, model, splits, classes, size=224,
                      fractions=(0.01, 0.05, 0.1, 0.25, 1.0), seeds=(0, 1, 2), root=None):
    """
    The full, identical evaluation for any frozen backbone:
      1. kNN (val and test)
      2. linear probe (C chosen on val, reported on test) + confusion matrix
      3. label-efficiency curve (probe and kNN with 1%...100% of train labels)
      4. k-means clustering (NMI, ARI, and mapped macro-F1)
    Saves results/<name>_<size>.json and returns the dict.
    """
    root = root or out_dir()
    res_dir = os.path.join(root, "results")
    os.makedirs(res_dir, exist_ok=True)

    print(f"[{name}] extracting features at {size}px ...")
    f = {s: extract_features(model, splits[s], size, root=root) for s in ("train", "val", "test")}
    y = {s: splits[s].label.to_numpy() for s in ("train", "val", "test")}
    np.savez_compressed(os.path.join(res_dir, f"{name}_{size}_features.npz"),
                        **{f"{s}_f": f[s] for s in f}, **{f"{s}_y": y[s] for s in y})
    return score_features(name, f, y, classes, size, fractions, seeds, root)


def rescore_saved(classes, root=None, fractions=(0.01, 0.05, 0.1, 0.25, 1.0)):
    """Re-run the scoring (steps 1-4) on every saved *_features.npz, without the
    backbones. Use after changing the evaluation code: all backbones stay comparable."""
    root = root or out_dir()
    paths = sorted(glob.glob(os.path.join(root, "results", "*_features.npz")))
    for p in paths:
        name, size = os.path.basename(p)[:-len("_features.npz")].rsplit("_", 1)
        d = np.load(p)
        f = {s: d[f"{s}_f"] for s in ("train", "val", "test")}
        y = {s: d[f"{s}_y"] for s in ("train", "val", "test")}
        score_features(name, f, y, classes, int(size), fractions, root=root)
    return len(paths)


def score_features(name, f, y, classes, size=224, fractions=(0.01, 0.05, 0.1, 0.25, 1.0),
                   seeds=(0, 1, 2), root=None):
    """Steps 1-4 of evaluate_backbone on already-extracted features f[split], labels y[split]."""
    import time
    t0 = time.time()
    root = root or out_dir()
    res_dir = os.path.join(root, "results")
    os.makedirs(res_dir, exist_ok=True)
    n = len(classes)
    out = dict(backbone=name, size=size, feature_dim=int(f["train"].shape[1]),
               n_train=len(y["train"]), n_val=len(y["val"]), n_test=len(y["test"]))

    # 1. kNN
    out["knn_val"] = scores(y["val"], knn_predict(f["train"], y["train"], f["val"], n))
    out["knn_test"] = scores(y["test"], knn_predict(f["train"], y["train"], f["test"], n))

    # 2. linear probe
    pred, C, val_f1 = linear_probe(f["train"], y["train"], f["val"], y["val"], f["test"], warn=True)
    out["probe_test"] = scores(y["test"], pred)
    out["probe_C"], out["probe_val_macro_f1"] = C, float(val_f1)
    from sklearn.metrics import f1_score
    out["probe_test_per_class_f1"] = dict(zip(classes, f1_score(
        y["test"], pred, average=None, labels=range(n)).round(4).tolist()))
    out["probe_confusion"] = save_confusion(y["test"], pred, classes, f"{name} ({size}px) linear probe",
                                            os.path.join(res_dir, f"{name}_{size}_confusion.png"))

    # 3. label efficiency
    curve = {}
    for frac in fractions:
        runs, chosen = [], []
        for seed in (seeds if frac < 1.0 else seeds[:1]):  # 100% is the same set every time
            idx = stratified_subset(y["train"], frac, seed)
            p, c, _ = linear_probe(f["train"][idx], y["train"][idx], f["val"], y["val"], f["test"])
            chosen.append(c)
            k = knn_predict(f["train"][idx], y["train"][idx], f["test"], n)
            runs.append((scores(y["test"], p)["macro_f1"], scores(y["test"], k)["macro_f1"]))
        r = np.array(runs)
        curve[str(frac)] = dict(n_labels=int(len(stratified_subset(y["train"], frac, 0))),
                                probe_mean=float(r[:, 0].mean()), probe_std=float(r[:, 0].std()),
                                knn_mean=float(r[:, 1].mean()), knn_std=float(r[:, 1].std()),
                                probe_C=chosen)
    out["label_efficiency"] = curve

    # 4. clustering
    out["clustering"] = cluster_eval(f["train"], y["train"], f["test"], y["test"], n)

    with open(os.path.join(res_dir, f"{name}_{size}.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[{name}] kNN test macro-F1 {out['knn_test']['macro_f1']:.3f} | "
          f"probe test macro-F1 {out['probe_test']['macro_f1']:.3f} | "
          f"k-means NMI {out['clustering']['nmi']:.3f} | probe C {out['probe_C']} | "
          f"{time.time() - t0:.0f}s")
    return out


def summarize(root=None):
    """Table of every result so far, plus the label-efficiency plot."""
    root = root or out_dir()
    res_dir = os.path.join(root, "results")
    rows, curves = [], {}
    for p in sorted(glob.glob(os.path.join(res_dir, "*.json"))):
        with open(p) as fh:
            r = json.load(fh)
        if "knn_test" not in r:
            continue
        key = f"{r['backbone']}@{r['size']}"
        rows.append(dict(backbone=key,
                         knn_f1=r["knn_test"]["macro_f1"],
                         probe_f1=r["probe_test"]["macro_f1"],
                         probe_acc=r["probe_test"]["acc"],
                         probe_C=r.get("probe_C"),
                         kmeans_nmi=r["clustering"]["nmi"],
                         kmeans_ari=r["clustering"]["ari"],
                         kmeans_mapped_f1=r["clustering"]["mapped_macro_f1"]))
        curves[key] = r["label_efficiency"]
    if not rows:
        print("No results yet.")
        return None
    table = pd.DataFrame(rows).sort_values("probe_f1", ascending=False).round(3)
    print(table.to_string(index=False))
    table.to_csv(os.path.join(res_dir, "summary.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, c in curves.items():
        fr = sorted(c, key=float)
        xs = [c[k]["n_labels"] for k in fr]
        ys = [c[k]["probe_mean"] for k in fr]
        es = [c[k]["probe_std"] for k in fr]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=key)
    ax.set_xscale("log")
    ax.set_xlabel("number of labelled training crops (log scale)")
    ax.set_ylabel("test macro-F1 (linear probe)")
    ax.set_title("Label efficiency")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "label_efficiency.png"), dpi=120)
    plt.close(fig)
    return table
