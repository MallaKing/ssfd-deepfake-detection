"""
src/losses.py
─────────────
Loss functions for SSFD training (paper §3.5)

Three complementary objectives:

1. L_cls  — Classification Loss (Binary Cross-Entropy)
   Trains the forgery head to output 0 for real, 1 for fake.
   Equation 5:
       L_cls = −(1/N) Σ [ t·log H(f) + (1−t)·log(1−H(f)) ]

2. L_rec  — Reconstruction Loss (L1 pixel loss)
   Self-reconstruction:  D(c_F1, f_F1) ≈ F1   (Eq. 6)
   Cross-reconstruction: D(c_F1, f_F2) ≈ F1   (Eq. 7)
   Combined:  L_rec = L_self + L_cross         (Eq. 8)

3. L_orth — Orthogonality Regulariser
   Penalises correlation between c and f using squared cosine similarity.
   Forces the two vectors to encode independent information.

Total Loss (Eq. 9 extended):
   L_total = L_cls + λ1·L_rec + λ2·L_orth
   λ1 = 0.3  (paper ablation Table 9 optimum)
   λ2 = 0.05 (orthogonal term weight)

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# 1. Classification Loss
# ─────────────────────────────────────────────────────────────────────────────

def classification_loss(logit_real: torch.Tensor,
                        logit_f1:   torch.Tensor,
                        logit_f2:   torch.Tensor) -> torch.Tensor:
    """
    Binary cross-entropy:  real → 0,  fake → 1.

    The content vector c never enters the classifier, so the model cannot
    exploit identity cues (implicit identity leakage prevention).

    Args:
        logit_real : (B, 1) raw logit for real images
        logit_f1   : (B, 1) raw logit for forged images F1
        logit_f2   : (B, 1) raw logit for forged images F2

    Returns:
        Scalar loss averaged across the three terms.
    """
    B = logit_real.size(0)
    ones  = torch.ones (B, 1, device=logit_f1.device)
    zeros = torch.zeros(B, 1, device=logit_real.device)

    loss = (
        F.binary_cross_entropy_with_logits(logit_f1,   ones)
      + F.binary_cross_entropy_with_logits(logit_f2,   ones)
      + F.binary_cross_entropy_with_logits(logit_real, zeros)
    )
    return loss / 3.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Reconstruction Loss
# ─────────────────────────────────────────────────────────────────────────────

def reconstruction_loss(rec_f1:   torch.Tensor,
                        rec_f2:   torch.Tensor,
                        cross_f1: torch.Tensor,
                        cross_f2: torch.Tensor,
                        fake1:    torch.Tensor,
                        fake2:    torch.Tensor) -> torch.Tensor:
    """
    Combined self-reconstruction and cross-reconstruction L1 loss.

    Self-reconstruction (Eq. 6):
        Both c and f come from the same image → decoder should perfectly
        reconstruct it. Validates that the two features together span the
        full image information.

    Cross-reconstruction (Eq. 7):
        Content from F1, forgery style from F2 → output should still ≈ F1.
        If disentanglement is correct, swapping f should not affect structure,
        only the artifact style. This is the key disentanglement training signal.

    Args:
        rec_f1, rec_f2     : self-reconstructed images
        cross_f1, cross_f2 : cross-reconstructed images
        fake1, fake2       : reconstruction targets

    Returns:
        Scalar loss averaged across all four reconstruction terms.
    """
    # Self-reconstruction: D(c_F1, f_F1) ≈ F1
    L_self  = F.l1_loss(rec_f1, fake1) + F.l1_loss(rec_f2, fake2)

    # Cross-reconstruction: D(c_F1, f_F2) ≈ F1
    L_cross = F.l1_loss(cross_f1, fake1) + F.l1_loss(cross_f2, fake2)

    return (L_self + L_cross) / 4.0


# ─────────────────────────────────────────────────────────────────────────────
# 3. Orthogonality Regulariser
# ─────────────────────────────────────────────────────────────────────────────

def orthogonality_loss(c: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """
    Penalises correlation between content and forgery feature vectors.

    Uses squared cosine similarity:
        L_orth = mean( cos²(c, f) )  →  minimised toward 0

    When c ⊥ f, cosine similarity = 0 and this loss = 0.
    Without this constraint, the network can find shortcuts where c and f
    encode redundant information (collapsing into the same space).

    Args:
        c: (B, D) content feature vectors
        f: (B, D) forgery feature vectors

    Returns:
        Scalar orthogonality penalty.
    """
    c_norm = F.normalize(c, dim=1)
    f_norm = F.normalize(f, dim=1)
    cos_sim = (c_norm * f_norm).sum(dim=1)   # (B,) dot product
    return (cos_sim ** 2).mean()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Total Loss
# ─────────────────────────────────────────────────────────────────────────────

def total_loss(out:     dict,
               fake1:   torch.Tensor,
               fake2:   torch.Tensor,
               lambda1: float = 0.3,
               lambda2: float = 0.05) -> tuple:
    """
    Combined loss:
        L_total = L_cls + λ1·L_rec + λ2·L_orth   (Eq. 9)

    λ1 = 0.3 is the ablation-optimal value from paper Table 9.
    λ2 = 0.05 is our orthogonal regulariser weight.

    Args:
        out     : dict returned by SSFD.forward()
        fake1   : (B, 3, H, W) forged images F1 (reconstruction targets)
        fake2   : (B, 3, H, W) forged images F2
        lambda1 : reconstruction loss weight
        lambda2 : orthogonality loss weight

    Returns:
        loss   : scalar total loss tensor (backprop-able)
        parts  : dict {"cls": float, "rec": float, "orth": float}
    """
    L_cls = classification_loss(
        out["logit_real"], out["logit_f1"], out["logit_f2"]
    )
    L_rec = reconstruction_loss(
        out["rec_f1"], out["rec_f2"],
        out["cross_f1"], out["cross_f2"],
        fake1, fake2,
    )
    # Orthogonality for all three (real + both fake) pairs
    L_orth = (
        orthogonality_loss(out["c_r"],  out["f_r"])
      + orthogonality_loss(out["c_f1"], out["f_f1"])
      + orthogonality_loss(out["c_f2"], out["f_f2"])
    ) / 3.0

    loss = L_cls + lambda1 * L_rec + lambda2 * L_orth

    parts = {
        "cls":  L_cls.item(),
        "rec":  L_rec.item(),
        "orth": L_orth.item(),
    }
    return loss, parts
