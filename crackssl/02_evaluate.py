"""
02_evaluate.py - run the identical frozen-feature evaluation on any backbone.

Baselines (A, B, C in the plan):
    python 02_evaluate.py --backbones resnet18_random resnet50_in1k dinov2_vits14

One of our own checkpoints (D, E1, E2, F):
    python 02_evaluate.py --ckpt /path/to/backbone_best.pth --name dino_vits14_pretrained

Resolution ablation (same backbone, larger input):
    python 02_evaluate.py --backbones dinov2_vits14 --size 448

Re-score all saved features after changing the evaluation code (fast, no GPU model):
    python 02_evaluate.py --rescore

Just print the table of everything evaluated so far:
    python 02_evaluate.py --summary

Each run writes results/<name>_<size>.json, a confusion matrix PNG, the features
(.npz) and refreshes results/summary.csv + results/label_efficiency.png.
"""
import argparse

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="*", default=[],
                    help=f"any of {list(C.NAMED_BACKBONES)}")
    ap.add_argument("--ckpt", nargs="*", default=[], help="backbone .pth files saved by our scripts")
    ap.add_argument("--name", nargs="*", default=[], help="one display name per --ckpt")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--fractions", type=float, nargs="*", default=[0.01, 0.05, 0.1, 0.25, 1.0])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score every saved results/*_features.npz with the current "
                         "evaluation code (no backbones needed)")
    args = ap.parse_args()

    if args.rescore:
        _, classes = C.load_prepared()
        print("Re-scored", C.rescore_saved(classes, fractions=tuple(args.fractions)), "feature files")
    elif not args.summary:
        C.seed_everything(0)
        splits, classes = C.load_prepared()
        print("Classes:", classes)
        print({s: len(d) for s, d in splits.items()}, "crops in train/val/test")

        jobs = [(b, b) for b in args.backbones]
        names = args.name or [None] * len(args.ckpt)
        assert len(names) == len(args.ckpt), "give one --name per --ckpt"
        for path, name in zip(args.ckpt, names):
            jobs.append((name or path.replace("\\", "/").split("/")[-2], path))

        for name, source in jobs:
            model, arch = C.load_backbone(source)
            C.evaluate_backbone(name, model, splits, classes, size=args.size,
                                fractions=tuple(args.fractions))
            del model

    print("\n=== Summary (test set; higher is better) ===")
    C.summarize()


if __name__ == "__main__":
    main()
