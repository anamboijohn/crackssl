"""
03_pretrain_dino.py - self-supervised DINO pretraining on our drone images (no labels).

The three SSL arms of the plan:
  D  continue from DINOv2:  python 03_pretrain_dino.py --arch vit_small_patch14_dinov2 --init pretrained
  E1 ViT from scratch:      python 03_pretrain_dino.py --arch vit_small_patch14_dinov2 --init scratch
  E2 ResNet from scratch:   python 03_pretrain_dino.py --arch resnet18 --init scratch
Rotation ablation: add --rotate (and compare with the same run without it).

How DINO works (book, chapter 11), in the order the code does it:
  1. Each image -> 2 large "global" crops + several small "local" crops (MultiCrop).
  2. The TEACHER sees only the 2 global crops. The STUDENT sees all crops.
  3. Loss: the student's output for every crop must match the teacher's output for
     the OTHER global crop (cross-entropy between the two probability distributions).
     So "a small piece of a crack" must give the same answer as "the whole crack".
  4. The teacher gets no gradient. Its weights are an exponential moving average
     (EMA) of the student's weights: slow, stable, and it sees a different view,
     so its output carries information the student doesn't already have.
  5. Collapse is prevented by CENTERING (subtract a running mean from the teacher's
     outputs, so no single dimension can always win) and SHARPENING (low teacher
     temperature, so the outputs cannot become uniform).

Resumable: a checkpoint is saved every epoch. If a Kaggle/Colab session dies, rerun
the same command with --resume <path to checkpoint.pth>.
"""
import os
import copy
import json
import math
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps

import common as C


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------
class RandomBlur:
    """Gaussian blur with probability p. The radius is kept small (max 1.0 instead of DINO's 2.0):
    a hairline crack is only a few pixels wide, and strong blur would erase the very thing we
    want the model to see."""

    def __init__(self, p, rmin=0.1, rmax=1.0):
        self.p, self.rmin, self.rmax = p, rmin, rmax

    def __call__(self, img):
        if random.random() < self.p:
            return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(self.rmin, self.rmax)))
        return img


class RandomSolarize:
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        return ImageOps.solarize(img) if random.random() < self.p else img


class MultiCrop:
    """
    2 global crops (224 px, 40-100% of the image) + n_local local crops (98 px, 5-40%).
    98 = 7 x 14, a whole number of ViT patches.

    Invariances we WANT (crack type doesn't change): position, scale, flips,
    brightness/contrast/colour, mild blur.
    Invariance we DON'T want: rotation. A 90-degree turn makes a longitudinal crack
    look transverse. So rotation is off unless rotate=True (the ablation).
    """

    def __init__(self, n_local=6, global_size=224, local_size=98, rotate=False):
        from torchvision import transforms as T
        bic = T.InterpolationMode.BICUBIC
        rot = [C.Rot90()] if rotate else []
        flip_color = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.05)], p=0.8),
                      T.RandomGrayscale(p=0.2)]
        norm = [T.ToTensor(), T.Normalize(C.MEAN, C.STD)]
        self.global1 = T.Compose(rot + [T.RandomResizedCrop(global_size, scale=(0.4, 1.0), interpolation=bic)]
                                 + flip_color + [RandomBlur(0.5)] + norm)
        self.global2 = T.Compose(rot + [T.RandomResizedCrop(global_size, scale=(0.4, 1.0), interpolation=bic)]
                                 + flip_color + [RandomBlur(0.1), RandomSolarize(0.2)] + norm)
        self.local = T.Compose(rot + [T.RandomResizedCrop(local_size, scale=(0.05, 0.4), interpolation=bic)]
                               + flip_color + [RandomBlur(0.3)] + norm)
        self.n_local = n_local

    def __call__(self, img):
        return [self.global1(img), self.global2(img)] + [self.local(img) for _ in range(self.n_local)]


class SSLDataset(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


# ---------------------------------------------------------------------------
# Model: backbone + projection head
# ---------------------------------------------------------------------------
class DINOHead(nn.Module):
    """
    MLP -> L2-normalise -> similarity to out_dim learnable "prototypes".
    The output is a score per prototype. After softmax it is a soft assignment of the
    image to out_dim pseudo-classes that the network invents for itself.
    (Equivalent to DINO's weight-normalised last layer with the norm fixed to 1.)
    """

    def __init__(self, in_dim, out_dim=4096, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.prototypes = nn.Parameter(torch.randn(out_dim, bottleneck) * 0.02)

    def forward(self, x):
        x = F.normalize(self.mlp(x), dim=-1)
        return x @ F.normalize(self.prototypes, dim=-1).t()


class DINONet(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, crops):
        # Crops of the same size are run through the backbone together (one batch per size)
        feats, i = [], 0
        while i < len(crops):
            j = i
            while j < len(crops) and crops[j].shape[-1] == crops[i].shape[-1]:
                j += 1
            feats.append(self.backbone(torch.cat(crops[i:j])))
            i = j
        return self.head(torch.cat(feats))


class DINOLoss(nn.Module):
    def __init__(self, out_dim, n_crops, epochs, warmup_teacher_temp=0.04, teacher_temp=0.07,
                 warmup_teacher_epochs=30, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.n_crops, self.student_temp, self.center_momentum = n_crops, student_temp, center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))
        w = min(warmup_teacher_epochs, epochs)
        self.teacher_temps = np.concatenate([np.linspace(warmup_teacher_temp, teacher_temp, w),
                                             np.full(max(0, epochs - w), teacher_temp)])

    def forward(self, student_out, teacher_out, epoch):
        s = (student_out / self.student_temp).chunk(self.n_crops)
        # Centering + sharpening of the teacher; .detach() = no gradient through the target
        t = F.softmax((teacher_out - self.center) / self.teacher_temps[epoch], dim=-1).detach().chunk(2)
        total, n = 0.0, 0
        for ti, q in enumerate(t):
            for si, p in enumerate(s):
                if si == ti:
                    continue  # never compare a view with itself
                total = total + torch.sum(-q * F.log_softmax(p, dim=-1), dim=-1).mean()
                n += 1
        self.update_center(teacher_out)
        return total / n

    @torch.no_grad()
    def update_center(self, teacher_out):
        self.center.mul_(self.center_momentum).add_(teacher_out.mean(0, keepdim=True),
                                                    alpha=1 - self.center_momentum)


def cosine(base, final, total, warmup=0, start_warmup=0.0):
    warm = np.linspace(start_warmup, base, warmup) if warmup else np.array([])
    steps = np.arange(total - warmup)
    cos = final + 0.5 * (base - final) * (1 + np.cos(np.pi * steps / max(1, len(steps))))
    return np.concatenate([warm, cos])


# ---------------------------------------------------------------------------
# Quick representation check during training (kNN on val; test is never touched)
# ---------------------------------------------------------------------------
def knn_val(backbone, splits, n_classes):
    trf = C.extract_features(backbone, splits["train"])
    vaf = C.extract_features(backbone, splits["val"])
    pred = C.knn_predict(trf, splits["train"].label.to_numpy(), vaf, n_classes)
    backbone.train()
    return C.scores(splits["val"].label.to_numpy(), pred)["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="vit_small_patch14_dinov2",
                    help="vit_small_patch14_dinov2 or resnet18")
    ap.add_argument("--init", choices=["pretrained", "scratch"], default="scratch")
    ap.add_argument("--epochs", type=int, default=None, help="default: 30 pretrained, 150 scratch")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="per 256 images; default 5e-5 pretrained, 5e-4 scratch")
    ap.add_argument("--warmup_epochs", type=int, default=None)
    ap.add_argument("--momentum", type=float, default=None, help="teacher EMA start; default .998 / .996")
    ap.add_argument("--out_dim", type=int, default=4096, help="number of prototypes")
    ap.add_argument("--n_local", type=int, default=6)
    ap.add_argument("--rotate", action="store_true", help="ablation: add 90-degree rotations")
    ap.add_argument("--freeze_prototypes_epochs", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=5, help="kNN-on-val every N epochs (0 = never)")
    ap.add_argument("--time_limit_hours", type=float, default=11.0,
                    help="stop cleanly before the platform kills the session (Kaggle: 12 h)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint.pth to continue from")
    ap.add_argument("--max_images", type=int, default=0, help="debug: use only N images")
    args = ap.parse_args()

    pre = args.init == "pretrained"
    if pre and not args.arch.startswith("vit_small_patch14_dinov2"):
        raise SystemExit("--init pretrained is only set up for vit_small_patch14_dinov2 (DINOv2)")
    epochs = args.epochs or (30 if pre else 150)
    base_lr = args.lr or (5e-5 if pre else 5e-4)
    warmup = args.warmup_epochs if args.warmup_epochs is not None else (2 if pre else 10)
    m0 = args.momentum or (0.998 if pre else 0.996)
    short = "vits14" if args.arch.startswith("vit") else args.arch
    name = args.name or f"dino_{short}_{args.init}{'_rot' if args.rotate else ''}"
    arch = args.arch + (".lvd142m" if pre else "")

    C.seed_everything(0)
    out = C.out_dir()
    run_dir = os.path.join(out, "runs", name)
    os.makedirs(run_dir, exist_ok=True)
    dev = C.device()
    print(f"Run '{name}' -> {run_dir}\n  arch={arch} init={args.init} epochs={epochs} "
          f"batch={args.batch_size} lr={base_lr}/256 rotate={args.rotate} device={dev}")

    # ----- data (no labels) -----
    ssl = pd.read_csv(os.path.join(out, "ssl_index.csv"))
    paths = [os.path.join(out, p) for p in ssl.crop_path]
    if args.max_images:
        paths = paths[:args.max_images]
    ds = SSLDataset(paths, MultiCrop(args.n_local, rotate=args.rotate))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                     num_workers=C.num_workers(), pin_memory=dev == "cuda",
                                     persistent_workers=C.num_workers() > 0)
    if len(dl) == 0:
        raise SystemExit("Fewer images than one batch - lower --batch_size")
    splits, classes = C.load_prepared(out)
    print(f"  {len(ds)} unlabelled images, {len(dl)} iterations per epoch")

    # ----- student and teacher -----
    backbone = C.create_backbone(arch, pretrained=pre, drop_path=0.0 if pre else 0.1)
    with torch.no_grad():
        feat_dim = backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
    student = DINONet(backbone, DINOHead(feat_dim, args.out_dim)).to(dev)
    teacher = copy.deepcopy(student).to(dev)
    for p in teacher.parameters():
        p.requires_grad = False
    n_crops = 2 + args.n_local
    loss_fn = DINOLoss(args.out_dim, n_crops, epochs).to(dev)

    # No weight decay on biases and norm layers (standard practice)
    decay = [p for n, p in student.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for n, p in student.named_parameters() if p.requires_grad and p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}])
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")

    iters = epochs * len(dl)
    lr_s = cosine(base_lr * args.batch_size / 256, 1e-6, iters, warmup * len(dl))
    wd_s = cosine(0.04, 0.4, iters)
    mom_s = cosine(m0, 1.0, iters)

    start_epoch, best, history = 0, -1.0, []
    resume = args.resume or os.path.join(run_dir, "checkpoint.pth")
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        loss_fn.load_state_dict(ck["loss"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"  resumed from {resume} at epoch {start_epoch}")

    if start_epoch == 0 and args.eval_every:
        f1 = knn_val(teacher.backbone, splits, len(classes))
        history.append(dict(epoch=-1, loss=None, knn_val_macro_f1=f1))
        print(f"  before training: kNN val macro-F1 {f1:.3f}")

    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        student.train()
        teacher.train()
        t0, losses = time.time(), []
        for it, crops in enumerate(dl):
            gi = epoch * len(dl) + it
            opt.param_groups[0]["lr"] = opt.param_groups[1]["lr"] = lr_s[gi]
            opt.param_groups[0]["weight_decay"] = wd_s[gi]
            crops = [c.to(dev, non_blocking=True) for c in crops]

            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                with torch.no_grad():
                    t_out = teacher(crops[:2])
                s_out = student(crops)
            loss = loss_fn(s_out.float(), t_out.float(), epoch)
            if not torch.isfinite(loss):
                raise SystemExit(f"Loss is {loss.item()} at epoch {epoch}: training diverged. "
                                 "Lower --lr and resume from the last checkpoint.")

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            if epoch < args.freeze_prototypes_epochs:
                student.head.prototypes.grad = None  # let the head settle first (DINO trick)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():  # teacher = EMA of student
                m = mom_s[gi]
                for ps, pt in zip(student.parameters(), teacher.parameters()):
                    pt.mul_(m).add_(ps.detach(), alpha=1 - m)
            losses.append(loss.item())

        rec = dict(epoch=epoch, loss=float(np.mean(losses)), lr=float(lr_s[gi]),
                   teacher_temp=float(loss_fn.teacher_temps[epoch]), minutes=(time.time() - t0) / 60)
        if args.eval_every and ((epoch + 1) % args.eval_every == 0 or epoch == epochs - 1):
            rec["knn_val_macro_f1"] = knn_val(teacher.backbone, splits, len(classes))
            if rec["knn_val_macro_f1"] > best:
                best = rec["knn_val_macro_f1"]
                C.save_backbone(teacher.backbone, arch, os.path.join(run_dir, "backbone_best.pth"),
                                epoch=epoch)
        history.append(rec)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
              flush=True)

        # The TEACHER is the model we keep (it is the smoother, better one)
        C.save_backbone(teacher.backbone, arch, os.path.join(run_dir, "backbone_last.pth"), epoch=epoch)
        torch.save(dict(student=student.state_dict(), teacher=teacher.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), loss=loss_fn.state_dict(), epoch=epoch, best=best,
                        history=history, args=vars(args)), os.path.join(run_dir, "checkpoint.pth"))
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

        elapsed = (time.time() - t_start) / 3600
        if epoch < epochs - 1 and elapsed + rec["minutes"] / 60 * 1.2 > args.time_limit_hours:
            print(f"Time limit: stopping after epoch {epoch}. Resume later with "
                  f"--resume {os.path.join(run_dir, 'checkpoint.pth')}")
            break

    final = "backbone_best.pth" if os.path.exists(os.path.join(run_dir, "backbone_best.pth")) \
        else "backbone_last.pth"
    print(f"Finished. Best kNN val macro-F1 {best:.3f}. Evaluate with:\n"
          f"  python 02_evaluate.py --ckpt {os.path.join(run_dir, final)} --name {name}")


if __name__ == "__main__":
    main()
