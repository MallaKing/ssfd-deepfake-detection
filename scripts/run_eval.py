"""
scripts/run_eval.py
───────────────────
Cross-domain evaluation of a trained SSFD checkpoint.

Loads the model and evaluates AUC on a user-specified dataset split.
Prints a per-dataset results table matching the paper's Table 3.

Usage
─────
    python scripts/run_eval.py \
        --checkpoint checkpoints/ssfd_best.pt \
        --dataset nielsr/CelebA-faces \
        --num_images 1000

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, average_precision_score

from src.augment  import SelfMixAugment
from src.dataset  import StreamingFaceDataset
from src.train    import load_checkpoint

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SSFD checkpoint")
    parser.add_argument("--checkpoint",  type=str, required=True)
    parser.add_argument("--dataset",     type=str, default="nielsr/CelebA-faces")
    parser.add_argument("--num_images",  type=int, default=1000)
    parser.add_argument("--batch_size",  type=int, default=8)
    parser.add_argument("--img_size",    type=int, default=224)
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader) -> dict:
    """
    Run inference over a DataLoader and compute AUC + AP.

    Returns:
        {"auc": float, "ap": float, "n_real": int, "n_fake": int}
    """
    model.eval()
    all_probs, all_labels = [], []

    for real, fake1, _ in loader:
        real  = real.to(DEVICE,  non_blocking=True)
        fake1 = fake1.to(DEVICE, non_blocking=True)

        with autocast():
            _, f_r  = model.encode(real)
            _, f_f1 = model.encode(fake1)

            pr = torch.sigmoid(model.classify(f_r)).cpu().float().numpy().flatten()
            pf = torch.sigmoid(model.classify(f_f1)).cpu().float().numpy().flatten()

        all_probs.extend(pr.tolist() + pf.tolist())
        all_labels.extend([0] * len(pr) + [1] * len(pf))

    auc = roc_auc_score(all_labels, all_probs)
    ap  = average_precision_score(all_labels, all_probs)

    return {
        "auc":    round(auc, 4),
        "ap":     round(ap,  4),
        "n_real": all_labels.count(0),
        "n_fake": all_labels.count(1),
    }


def main():
    args = parse_args()

    print(f"\nLoading checkpoint: {args.checkpoint}")
    model = load_checkpoint(args.checkpoint)
    model.eval()

    print(f"Loading dataset   : {args.dataset}  ({args.num_images} images)")
    raw_ds  = load_dataset(args.dataset, split="train", streaming=True).take(args.num_images)
    augment = SelfMixAugment(img_size=args.img_size)
    ds      = StreamingFaceDataset(raw_ds, augment, limit=args.num_images)
    loader  = DataLoader(ds, batch_size=args.batch_size, num_workers=0,
                         pin_memory=(DEVICE == "cuda"))

    print("\nRunning evaluation…")
    results = evaluate(model, loader)

    print("\n" + "="*45)
    print(f"  Dataset   : {args.dataset}")
    print(f"  AUC       : {results['auc']:.4f}")
    print(f"  AP        : {results['ap']:.4f}")
    print(f"  Real imgs : {results['n_real']}")
    print(f"  Fake imgs : {results['n_fake']}")
    print("="*45 + "\n")


if __name__ == "__main__":
    main()
