"""
scripts/run_train.py
────────────────────
Entry point for SSFD training.

Usage
─────
    # With default config
    python scripts/run_train.py --config configs/default.yaml

    # With overrides
    python scripts/run_train.py \
        --num_images 5000 \
        --batch_size 4 \
        --epochs 20 \
        --lr 1e-3 \
        --lambda1 0.3 \
        --lambda2 0.05 \
        --img_size 224 \
        --feat_dim 128 \
        --freeze_blocks 4 \
        --save_path checkpoints/ssfd_best.pt

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import yaml
import torch
from torch.cuda.amp import GradScaler
from datasets import load_dataset

from src.augment  import SelfMixAugment
from src.dataset  import build_loader
from src.model    import SSFD
from src.sam      import SAM
from src.train    import train, plot_history

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SSFD deepfake detector"
    )
    parser.add_argument("--config",        type=str,   default="configs/default.yaml")
    parser.add_argument("--num_images",    type=int,   default=None)
    parser.add_argument("--batch_size",    type=int,   default=None)
    parser.add_argument("--accum_steps",   type=int,   default=None)
    parser.add_argument("--epochs",        type=int,   default=None)
    parser.add_argument("--lr",            type=float, default=None)
    parser.add_argument("--lambda1",       type=float, default=None)
    parser.add_argument("--lambda2",       type=float, default=None)
    parser.add_argument("--img_size",      type=int,   default=None)
    parser.add_argument("--feat_dim",      type=int,   default=None)
    parser.add_argument("--freeze_blocks", type=int,   default=None)
    parser.add_argument("--save_path",     type=str,   default=None)
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    # ── Resolve config with CLI overrides ─────────────────────────────────────
    num_images    = args.num_images    or cfg["dataset"]["num_images"]
    batch_size    = args.batch_size    or cfg["training"]["batch_size"]
    accum_steps   = args.accum_steps   or cfg["training"]["accum_steps"]
    epochs        = args.epochs        or cfg["training"]["epochs"]
    lr            = args.lr            or cfg["training"]["lr"]
    sam_rho       = cfg["training"]["sam_rho"]
    lambda1       = args.lambda1       or cfg["loss"]["lambda1"]
    lambda2       = args.lambda2       or cfg["loss"]["lambda2"]
    img_size      = args.img_size      or cfg["dataset"]["img_size"]
    feat_dim      = args.feat_dim      or cfg["model"]["feat_dim"]
    freeze_blocks = args.freeze_blocks or cfg["model"]["freeze_blocks"]
    num_workers   = cfg["dataset"]["num_workers"]
    save_dir      = cfg["checkpoint"]["save_dir"]
    save_name     = cfg["checkpoint"]["save_name"]
    save_every    = cfg["checkpoint"]["save_every"]
    print_every   = cfg["logging"]["print_every"]
    plot_hist     = cfg["logging"]["plot_history"]

    if args.save_path:
        save_dir  = os.path.dirname(args.save_path)
        save_name = os.path.basename(args.save_path)

    # ── Print config summary ───────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  SSFD — Self-Supervised Feature Disentanglement")
    print("  Sahaj Malla & Shahid Ubaid Maknoo")
    print("="*65)
    print(f"  Device        : {DEVICE}")
    print(f"  Images        : {num_images}")
    print(f"  Batch size    : {batch_size}  (×{accum_steps} accum = eff. {batch_size*accum_steps})")
    print(f"  Epochs        : {epochs}")
    print(f"  LR / SAM rho  : {lr} / {sam_rho}")
    print(f"  λ1 / λ2       : {lambda1} / {lambda2}")
    print(f"  img_size      : {img_size}")
    print(f"  feat_dim      : {feat_dim}")
    print(f"  freeze_blocks : {freeze_blocks}")
    print("="*65 + "\n")

    # ── Dataset ────────────────────────────────────────────────────────────────
    print("Loading streaming dataset…")
    raw_ds = load_dataset(
        cfg["dataset"]["name"], split="train", streaming=True
    ).take(num_images)

    augment = SelfMixAugment(img_size=img_size)
    loader  = build_loader(
        raw_ds, augment,
        limit=num_images,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(DEVICE == "cuda"),
    )

    # ── Model ──────────────────────────────────────────────────────────────────
    print("Building SSFD model…")
    model = SSFD(
        feat_dim=feat_dim,
        img_size=img_size,
        freeze_blocks=freeze_blocks,
    ).to(DEVICE)

    if DEVICE == "cuda":
        print(f"GPU memory after model init: "
              f"{torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ── Optimiser ──────────────────────────────────────────────────────────────
    sam    = SAM(model.parameters(), torch.optim.Adam, rho=sam_rho, lr=lr)
    scaler = GradScaler()

    # ── Train ──────────────────────────────────────────────────────────────────
    history = train(
        loader=loader,
        model=model,
        sam=sam,
        scaler=scaler,
        epochs=epochs,
        accum_steps=accum_steps,
        lambda1=lambda1,
        lambda2=lambda2,
        print_every=print_every,
        save_dir=save_dir,
        save_name=save_name,
        save_every=save_every,
        feat_dim=feat_dim,
        img_size=img_size,
        freeze_blocks=freeze_blocks,
    )

    # ── Plot ───────────────────────────────────────────────────────────────────
    if plot_hist:
        plot_history(history, save_path="results/training_history.png")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
