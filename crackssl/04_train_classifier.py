"""
04_train_classifier.py - supervised training with labels (the deliverable classifier).

Two uses:
  F  supervised from scratch (reference: does SSL beat plain supervised training?)
       python 04_train_classifier.py --backbone resnet18_random --epochs 60 --lr_backbone 1e-3 --name sup_resnet18_scratch
  Final classifier: fine-tune the best SSL backbone end to end
       python 04_train_classifier.py --backbone /path/to/backbone_best.pth --name final_dino_vits14
       python 04_train_classifier.py --backbone dinov2_vits14 --name final_dinov2_offshelf

The best epoch is chosen on VAL macro-F1. TEST is evaluated exactly once, at the end,
with the chosen model. Choosing anything (epoch, learning rate, backbone) by looking
at test scores would make the test score optimistic.

Saves runs/<name>/classifier.pth (full model), backbone.pth (for 02_evaluate.py),
report.json, and the confusion matrix.
"""
import os
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn

import common as C


class Classifier(nn.Module):
    def __init__(self, backbone, feat_dim, n_classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


@torch.no_grad()
def predict(model, df, size):
    dev = C.device()
    dl = torch.utils.data.DataLoader(C.CropDataset(df, C.eval_transform(size)), batch_size=128,
                                     num_workers=C.num_workers())
    model.eval()
    preds = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            preds.append(model(x.to(dev)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, help="a NAMED_BACKBONES key or a backbone .pth")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr_backbone", type=float, default=2e-5,
                    help="small for pretrained backbones (keep what they learned), ~1e-3 from scratch")
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--rotate", action="store_true", help="ablation: 90-degree rotation augmentation")
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--train_frac", type=float, default=1.0, help="use a fraction of the train labels")
    args = ap.parse_args()

    C.seed_everything(0)
    out = C.out_dir()
    run_dir = os.path.join(out, "runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    dev = C.device()
    splits, classes = C.load_prepared(out)
    n = len(classes)
    train_df = splits["train"]
    if args.train_frac < 1.0:
        train_df = train_df.iloc[C.stratified_subset(train_df.label.to_numpy(), args.train_frac, 0)]
    print(f"'{args.name}': {len(train_df)} train / {len(splits['val'])} val / {len(splits['test'])} test crops")

    backbone, arch = C.load_backbone(args.backbone)
    with torch.no_grad():
        feat_dim = backbone.eval()(torch.zeros(1, 3, args.size, args.size)).shape[-1]
    model = Classifier(backbone, feat_dim, n).to(dev)

    # Class weights: rare classes count as much as common ones (we report macro-F1)
    counts = np.bincount(train_df.label, minlength=n).astype(float)
    weights = torch.tensor(counts.sum() / (n * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": args.lr_backbone},
                             {"params": model.head.parameters(), "lr": args.lr_head}], weight_decay=0.05)
    dl = torch.utils.data.DataLoader(C.CropDataset(train_df, C.train_transform(args.size, args.rotate)),
                                     batch_size=args.batch_size, shuffle=True, drop_last=len(train_df) > args.batch_size,
                                     num_workers=C.num_workers(), pin_memory=dev == "cuda")
    total = args.epochs * len(dl)
    warm = min(len(dl), total // 10)
    base = [g["lr"] for g in opt.param_groups]

    def lr_factor(step):  # linear warm-up, then cosine decay
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, total - warm)))

    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    best_f1, history, step = -1.0, [], 0
    for epoch in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl:
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * lr_factor(step)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            step += 1
        val = C.scores(splits["val"].label.to_numpy(), predict(model, splits["val"], args.size))
        rec = dict(epoch=epoch, loss=float(np.mean(losses)), val_macro_f1=val["macro_f1"],
                   val_acc=val["acc"], minutes=(time.time() - t0) / 60)
        history.append(rec)
        flag = ""
        if val["macro_f1"] > best_f1:
            best_f1, flag = val["macro_f1"], "  <- best so far"
            torch.save(model.state_dict(), os.path.join(run_dir, "classifier.pth"))
        print(f"epoch {epoch:3d} loss {rec['loss']:.4f} val macro-F1 {val['macro_f1']:.3f} "
              f"acc {val['acc']:.3f} ({rec['minutes']:.1f} min){flag}", flush=True)

    # ----- the ONE test evaluation, with the epoch chosen on val -----
    model.load_state_dict(torch.load(os.path.join(run_dir, "classifier.pth"), map_location=dev))
    y_test = splits["test"].label.to_numpy()
    pred = predict(model, splits["test"], args.size)
    from sklearn.metrics import classification_report, f1_score
    report = dict(name=args.name, backbone=args.backbone, arch=arch, args=vars(args),
                  best_val_macro_f1=best_f1, test=C.scores(y_test, pred),
                  test_per_class_f1=dict(zip(classes, f1_score(y_test, pred, average=None,
                                                               labels=range(n)).round(4).tolist())),
                  confusion=C.save_confusion(y_test, pred, classes, f"{args.name} (fine-tuned)",
                                             os.path.join(run_dir, "confusion.png")),
                  history=history)
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    C.save_backbone(model.backbone, arch, os.path.join(run_dir, "backbone.pth"))
    print("\nTEST:", report["test"])
    print(classification_report(y_test, pred, labels=range(n), target_names=classes, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
