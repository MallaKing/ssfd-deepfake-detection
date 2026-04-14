"""
src/train.py
────────────
Core training loop for SSFD.

Design decisions
────────────────
• AMP (Automatic Mixed Precision): FP16 forward passes reduce VRAM by ~40%
  with no measurable accuracy loss on EfficientNet-B4.

• Gradient accumulation: run `accum_steps` micro-batches before updating
  weights. Effective batch size = batch_size × accum_steps (= 8 in paper)
  without the memory cost of a large batch.

• SAM two-step update: after accumulating gradients, perform first_step
  (perturb), recompute loss, then second_step (restore + update).

• AUC tracking: collect predictions each step for end-of-epoch AUC using
  scikit-learn's roc_auc_score.

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import roc_auc_score

from src.model  import SSFD
from src.losses import total_loss
from src.sam    import SAM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train(
    loader,
    model:         SSFD,
    sam:           SAM,
    scaler:        GradScaler,
    epochs:        int   = 20,
    accum_steps:   int   = 2,
    lambda1:       float = 0.3,
    lambda2:       float = 0.05,
    print_every:   int   = 30,
    save_dir:      str   = "checkpoints",
    save_name:     str   = "ssfd_best.pt",
    save_every:    int   = 5,
    feat_dim:      int   = 128,
    img_size:      int   = 224,
    freeze_blocks: int   = 4,
) -> dict:
    """
    Run the full training procedure.

    Args:
        loader        : DataLoader yielding (real, fake1, fake2) batches
        model         : SSFD model on DEVICE
        sam           : SAM optimiser
        scaler        : GradScaler for AMP
        epochs        : number of full passes through the dataset
        accum_steps   : gradient accumulation steps
        lambda1       : reconstruction loss weight (paper: 0.3)
        lambda2       : orthogonality loss weight
        print_every   : log interval in optimiser steps
        save_dir      : directory for checkpoints
        save_name     : checkpoint filename
        save_every    : save checkpoint every N epochs
        feat_dim      : stored in checkpoint config
        img_size      : stored in checkpoint config
        freeze_blocks : stored in checkpoint config

    Returns:
        history dict with keys: loss, cls, rec, orth, auc
    """
    os.makedirs(save_dir, exist_ok=True)

    history = {"loss": [], "cls": [], "rec": [], "orth": [], "auc": []}

    print(f"\n{'─'*65}")
    print(f"  SSFD Training — {epochs} epoch(s) on {DEVICE.upper()}")
    print(f"  Effective batch size: batch × {accum_steps} accum steps")
    print(f"  λ1={lambda1}  λ2={lambda2}")
    print(f"{'─'*65}\n")

    for epoch in range(1, epochs + 1):
        model.train()
        running  = {"loss": 0.0, "cls": 0.0, "rec": 0.0, "orth": 0.0}
        steps    = 0
        all_probs, all_labels = [], []

        sam.zero_grad()

        for micro, (real, fake1, fake2) in enumerate(loader):
            real  = real.to(DEVICE,  non_blocking=True)
            fake1 = fake1.to(DEVICE, non_blocking=True)
            fake2 = fake2.to(DEVICE, non_blocking=True)

            # ── SAM first forward pass ────────────────────────────────────────
            with autocast():
                out        = model(real, fake1, fake2)
                loss, parts = total_loss(out, fake1, fake2, lambda1, lambda2)
                scaled      = loss / accum_steps

            scaler.scale(scaled).backward()

            # ── Update every accum_steps micro-batches ────────────────────────
            if (micro + 1) % accum_steps == 0:

                # Unscale before SAM's grad-norm computation
                scaler.unscale_(sam.base_optimizer)
                sam.first_step(zero_grad=False)

                # SAM second forward pass
                with autocast():
                    out2, _ = total_loss(
                        model(real, fake1, fake2),
                        fake1, fake2, lambda1, lambda2,
                    )
                scaler.scale(out2 / accum_steps).backward()

                scaler.step(sam.base_optimizer)
                scaler.update()
                sam.second_step(zero_grad=True)

                steps += 1
                for k in parts:
                    running[k] += parts[k]
                running["loss"] += loss.item()

                # Collect predictions for AUC
                with torch.no_grad():
                    pr = torch.sigmoid(out["logit_real"]).cpu().float().numpy().flatten()
                    pf = torch.sigmoid(out["logit_f1"]).cpu().float().numpy().flatten()
                    all_probs.extend(pr.tolist() + pf.tolist())
                    all_labels.extend([0] * len(pr) + [1] * len(pf))

                if steps % print_every == 0:
                    avg = {k: running[k] / steps for k in running}
                    print(f"  Ep {epoch:02d} | step {steps:4d} | "
                          f"loss {avg['loss']:.4f} | "
                          f"cls {avg['cls']:.4f} | "
                          f"rec {avg['rec']:.4f} | "
                          f"orth {avg['orth']:.4f}")

                # Periodic cache clear
                if steps % 50 == 0 and DEVICE == "cuda":
                    torch.cuda.empty_cache()

        # ── Epoch summary ──────────────────────────────────────────────────────
        n = max(steps, 1)
        for k in running:
            history[k].append(running[k] / n)

        try:
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = float("nan")
        history["auc"].append(auc)

        print(f"\n{'═'*65}")
        print(f"  Epoch {epoch:02d}/{epochs} | "
              f"loss {history['loss'][-1]:.4f} | AUC {auc:.4f}")
        if DEVICE == "cuda":
            print(f"  GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB allocated")
        print(f"{'═'*65}\n")

        # ── Periodic checkpoint ────────────────────────────────────────────────
        if epoch % save_every == 0:
            _save_checkpoint(model, history, feat_dim, img_size, freeze_blocks,
                             os.path.join(save_dir, f"ssfd_epoch{epoch:02d}.pt"))

    # ── Final checkpoint ───────────────────────────────────────────────────────
    _save_checkpoint(model, history, feat_dim, img_size, freeze_blocks,
                     os.path.join(save_dir, save_name))
    print(f"Final checkpoint saved → {os.path.join(save_dir, save_name)}")

    return history


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save_checkpoint(model, history, feat_dim, img_size, freeze_blocks, path):
    torch.save({
        "model_state": model.state_dict(),
        "history":     history,
        "config": {
            "feat_dim":      feat_dim,
            "img_size":      img_size,
            "freeze_blocks": freeze_blocks,
        },
    }, path)


def load_checkpoint(path: str) -> SSFD:
    """
    Load a saved SSFD model from a checkpoint file.

    Args:
        path: path to .pt checkpoint file

    Returns:
        SSFD model in eval mode on DEVICE
    """
    ckpt  = torch.load(path, map_location=DEVICE)
    cfg   = ckpt["config"]
    model = SSFD(**cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_history(history: dict, save_path: str = "results/training_history.png"):
    """Save a 3-panel plot: losses, orthogonal loss, and training AUC."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["loss"], marker="o", label="Total",  color="steelblue")
    axes[0].plot(history["cls"],  marker="s", label="Cls",    color="tomato")
    axes[0].plot(history["rec"],  marker="^", label="Rec",    color="darkorange")
    axes[0].set_title("Training Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history["orth"], marker="o", color="purple")
    axes[1].set_title("Orthogonal Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True)

    axes[2].plot(history["auc"], marker="o", color="seagreen")
    axes[2].set_title("Training AUC")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.4, 1.0)
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training history plot saved → {save_path}")
