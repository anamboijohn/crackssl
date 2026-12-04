"""
01_prepare_data.py - audit the dataset, build the leak-free split, cut the crops.

Run once per session (it is deterministic, so it produces the same split every time,
and it skips work that is already done):

    python 01_prepare_data.py              # audit + split + crops + SSL tiles
    python 01_prepare_data.py --audit_only # audit + duplicate search only (writes just
                                           # image_thumbs.npz and duplicate_pairs.*)

Outputs (in the output folder, see common.out_dir()):
    images.csv          one row per image, with its group and split
    objects.csv         one row per object: class, label, split, crop_path
    classes.json        class names; the index is the label
    crops/<split>/<class>/*.jpg   square object crops (448 px)
    tiles/*.jpg         random 448 px tiles from TRAIN images (extra unlabelled SSL data)
    ssl_index.csv       every image the SSL pretraining may use (train crops + tiles)
    crop_examples.png   a grid of example crops per class: LOOK AT IT
    duplicate_pairs.png images the duplicate search linked as copies: LOOK AT IT
    duplicate_pairs.csv every candidate pair: hash distance, pixel correlation, linked?
    image_thumbs.npz    cache of the 64x64 thumbnails used by the duplicate search
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
from PIL import Image

import common as C


def audit(images, objects):
    print("=" * 70)
    print(f"{len(images)} images, {len(objects)} objects")
    print("\nImage sizes (W x H -> number of images):")
    print(images.groupby(["W", "H"]).size().to_string())
    print("\nObjects per class:")
    print(objects.cls.value_counts().to_string())
    per_img = objects.groupby("image_id").size().reindex(images.image_id, fill_value=0)
    print(f"\nObjects per image: mean {per_img.mean():.2f}, max {per_img.max()}, "
          f"images with no objects: {(per_img == 0).sum()}")
    print("Images containing more than one class:",
          int((objects.groupby('image_id').cls.nunique() > 1).sum()))
    o = objects.assign(bw=objects.xmax - objects.xmin, bh=objects.ymax - objects.ymin)
    o["aspect"] = o[["bw", "bh"]].max(axis=1) / o[["bw", "bh"]].min(axis=1).clip(lower=1)
    o["wide"] = o.bw > o.bh
    print("\nPer class (median box width/height in px, median aspect ratio, % wider than tall):")
    print(o.groupby("cls").agg(med_w=("bw", "median"), med_h=("bh", "median"),
                               med_aspect=("aspect", "median"),
                               pct_wide=("wide", "mean")).round(2).to_string())

    print("\n30 example file names:")
    step = max(1, len(images) // 30)
    for s in images.image_id.iloc[::step][:30]:
        print("   ", s)

    print("\nFirst tokens of the file names (augmentation/rotation markers would show up here):")
    first = images.image_id.str.lower().str.split(r"[_\-\s.]+", regex=True).str[0]
    print(first.value_counts().head(15).to_string())

    print("=" * 70)


def duplicate_report(images, pairs, D, out, hash_threshold, min_corr):
    """Prints what the duplicate search found and draws duplicate_pairs.png to check by eye."""
    print("=" * 70)
    print("DUPLICATE / AUGMENTED-COPY SEARCH (file names carry no source information)")
    nearest = D.min(axis=1)
    bins = [0, 5, 10, 15, 20, 30, 40, 60, 80, 257]
    hist = pd.cut(pd.Series(nearest), bins=bins, right=False).value_counts().sort_index()
    print("\nStage 1 - hash distance from each image to its MOST similar other image")
    print(f"(bits out of 256; pairs <= {hash_threshold} become candidates):")
    print(hist.to_string())

    cand = pairs[pairs.reason == "hash"]
    print(f"\nStage 2 - pixel correlation of the {len(cand)} candidate pairs "
          f"(real copy ~0.99; linked if >= {min_corr}):")
    cbins = [-1, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.01]
    print(pd.cut(cand["corr"], bins=cbins, right=False).value_counts().sort_index().to_string())
    print("A clear GAP between the low and the high bins means the threshold is safe.")

    linked = pairs[pairs.linked]
    print("\nLinked pairs by reason:", linked.reason.value_counts().to_dict() if len(linked) else "none")
    box = pairs[pairs.reason == "boxes"]
    if len(box):
        print(f"Box-layout pairs: median pixel correlation {box['corr'].median():.3f} "
              f"(low values would mean the box signal links different photos)")
    sizes = images.groupby("group").size()
    print(f"\nGrouping: {len(images)} images -> {len(sizes)} groups "
          f"(mean {sizes.mean():.2f} images/group, max {sizes.max()}, "
          f"{(sizes > 1).sum()} groups with more than one image)")
    print("Group sizes (size -> number of groups):", sizes.value_counts().sort_index().to_dict())
    print("Largest groups:")
    for g in sizes.sort_values(ascending=False).index[:6]:
        if sizes[g] < 2:
            break
        members = images[images.group == g].image_id.tolist()
        print(f"  {len(members)} images: {members[:8]}{' ...' if len(members) > 8 else ''}")

    # Contact sheet: the borderline cases on BOTH sides of the threshold.
    #   top:    linked pairs with the LOWEST correlation  -> must still be the same scene
    #   bottom: rejected pairs with the HIGHEST correlation -> must be different scenes
    path_of = dict(zip(images.image_id, images.path))
    weakest = linked[linked.reason != "name"].nsmallest(8, "corr")
    strongest_rejected = cand[~cand.linked].nlargest(8, "corr")
    show = ([(r.a, r.b, f"LINKED ({r.reason})", r.dist, r.corr) for r in weakest.itertuples()] +
            [(r.a, r.b, "REJECTED", r.dist, r.corr) for r in strongest_rejected.itertuples()])
    if not show:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(show), 2, figsize=(7, 2.0 * len(show)))
    axes = np.atleast_2d(axes)
    for r, (a, b, tag, dist, corr) in enumerate(show):
        for c, s in enumerate((a, b)):
            with Image.open(path_of[s]) as im:
                im.draft("RGB", (im.width // 8, im.height // 8))
                axes[r, c].imshow(im.convert("RGB"))
            axes[r, c].axis("off")
            title = f"{s}   [{tag}, corr {corr:.3f}, hash {dist}]" if c == 0 else s
            axes[r, c].set_title(title, fontsize=8, loc="left")
    fig.tight_layout()
    dst = os.path.join(out, "duplicate_pairs.png")
    fig.savefig(dst, dpi=80)
    plt.close(fig)
    print(f"\nWrote {dst}: LOOK AT IT.")
    print("  LINKED rows (weakest links) must show the same scene (possibly flipped/brightened).")
    print("  REJECTED rows (closest misses) must show different scenes.")
    print("  If a LINKED row is two different scenes -> raise --dup_min_corr;")
    print("  if a REJECTED row is a copy -> lower it.")
    print("=" * 70)


def cut_crops(images, objects, out, classes):
    rows = []
    label_of = {c: i for i, c in enumerate(classes)}
    path_of = dict(zip(images.image_id, images.path))
    split_of = dict(zip(images.image_id, images.split))
    group_of = dict(zip(images.image_id, images.group))
    for image_id, objs in objects.groupby("image_id"):
        img = Image.open(path_of[image_id]).convert("RGB")
        W, H = img.size
        for o in objs.itertuples():
            if o.xmax - o.xmin < 2 or o.ymax - o.ymin < 2:
                continue  # degenerate box
            box = C.square_box(o.xmin, o.ymin, o.xmax, o.ymax, W, H)
            split = split_of[image_id]
            safe_cls = o.cls.replace(" ", "_").replace("/", "_")
            rel = os.path.join("crops", split, safe_cls, f"{image_id}_{o.obj}.jpg")
            dst = os.path.join(out, rel)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                crop = img.crop(box).resize((C.CROP_STORE_SIZE, C.CROP_STORE_SIZE), Image.LANCZOS)
                crop.save(dst, quality=95)
            rows.append(dict(image_id=image_id, obj=o.obj, cls=o.cls, label=label_of[o.cls],
                             split=split, group=group_of[image_id],
                             xmin=o.xmin, ymin=o.ymin, xmax=o.xmax, ymax=o.ymax,
                             crop_x0=box[0], crop_y0=box[1], crop_side=box[2] - box[0],
                             crop_path=rel))
    return pd.DataFrame(rows)


def cut_tiles(images, out, n_tiles, size=C.CROP_STORE_SIZE, seed=0):
    """Random full-resolution tiles from TRAIN images only. They contain cracks, but also plain
    asphalt, markings and shadows. SSL needs to see these too, to learn what is NOT a crack.
    Test images are never used, not even unlabelled: that would leak test content into the backbone."""
    rng = np.random.default_rng(seed)
    rows = []
    for im in images[images.split == "train"].itertuples():
        W, H = im.W, im.H
        if W < size or H < size:
            continue
        img = None
        for t in range(n_tiles):
            x0, y0 = int(rng.integers(0, W - size + 1)), int(rng.integers(0, H - size + 1))
            rel = os.path.join("tiles", f"{im.image_id}_{t}.jpg")
            dst = os.path.join(out, rel)
            if not os.path.exists(dst):
                if img is None:
                    img = Image.open(im.path).convert("RGB")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                img.crop((x0, y0, x0 + size, y0 + size)).save(dst, quality=95)
            rows.append(dict(crop_path=rel, source="tile"))
    return pd.DataFrame(rows)


def example_grid(objects, classes, out, per_class=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.6, len(classes) * 1.7))
    axes = np.atleast_2d(axes)
    for i, c in enumerate(classes):
        sub = objects[(objects.cls == c) & (objects.split == "train")]
        sub = sub.sample(min(per_class, len(sub)), random_state=0)
        for j in range(per_class):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(sub):
                ax.imshow(Image.open(os.path.join(out, sub.crop_path.iloc[j])))
        axes[i, 0].set_title(c, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "crop_examples.png"), dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit_only", action="store_true")
    ap.add_argument("--tiles_per_image", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dup_threshold", type=int, default=20,
                    help="max hash distance (bits of 256) for a pair to become a copy CANDIDATE")
    ap.add_argument("--dup_min_corr", type=float, default=0.98,
                    help="min pixel correlation for a candidate pair to be linked as a copy. "
                         "0.98 = true copies only: on this dataset every photo is stored 3 times "
                         "(corr >= 0.98). Overlapping frames of the same road sit at ~0.85-0.95 "
                         "with no clean gap, so they are NOT grouped (a known limitation).")
    args = ap.parse_args()

    out = C.out_dir()
    print("Output folder:", out)
    xmls, img_index = C.find_dataset()
    print(f"Found {len(xmls)} XML files and {len(img_index)} images")
    images, objects = C.parse_annotations(xmls, img_index)
    audit(images, objects)

    objects, dropped = C.filter_classes(objects)
    if len(dropped):
        print(f"Dropped labels that are not one of the {len(C.CLASSES)} classes: {dropped.to_dict()}")

    print("\nHashing every image to find copies (about a minute; cached afterwards) ...")
    groups, pairs, D = C.duplicate_groups(images, objects, args.dup_threshold, args.dup_min_corr,
                                          cache=os.path.join(out, "image_thumbs.npz"))
    images["group"] = groups
    pairs.to_csv(os.path.join(out, "duplicate_pairs.csv"), index=False)
    duplicate_report(images, pairs, D, out, args.dup_threshold, args.dup_min_corr)
    if args.audit_only:
        return

    classes = [c for c in C.CLASSES if c in set(objects.cls)]
    images = C.group_split(images, objects, seed=args.seed)
    images.to_csv(os.path.join(out, "images.csv"), index=False)
    with open(os.path.join(out, "classes.json"), "w") as f:
        json.dump(classes, f)

    print("Cutting object crops ...")
    obj = cut_crops(images, objects, out, classes)
    obj.to_csv(os.path.join(out, "objects.csv"), index=False)

    print("\nObjects per class and split:")
    print(pd.crosstab(obj.cls, obj.split).reindex(columns=["train", "val", "test"]).to_string())
    print("\nImages per split:", images.split.value_counts().to_dict())

    print(f"\nCutting {args.tiles_per_image} SSL tiles per train image ...")
    tiles = cut_tiles(images, out, args.tiles_per_image, seed=args.seed)
    ssl = pd.concat([obj[obj.split == "train"][["crop_path"]].assign(source="crop"), tiles],
                    ignore_index=True)
    ssl.to_csv(os.path.join(out, "ssl_index.csv"), index=False)
    print(f"SSL pool: {len(ssl)} images ({(ssl.source == 'crop').sum()} train crops + "
          f"{(ssl.source == 'tile').sum()} tiles). Labels are NOT used for SSL.")

    example_grid(obj, classes, out)
    print("\nDone. Open crop_examples.png and check the crops look right.")


if __name__ == "__main__":
    main()
