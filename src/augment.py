"""
src/augment.py
──────────────
Self-Supervised Forged Image Synthesis (paper §3.3)

Given a single real face image I, produce a pair of forged images (F1, F2) that
contain realistic blending artifacts without requiring any external deepfake data.

Pipeline:
  1. Apply two independent augmentation branches to get I1, I2
     • Branch 1: colour jitter (brightness, contrast, saturation, hue)
     • Branch 2: geometric + mild colour (affine, horizontal flip)
  2. Build a smooth elliptical mask M that approximates the inner-face
     convex hull — the boundary where real deepfakes blend source and target
  3. Blend:
       F1 = I1 ⊙ M  +  I2 ⊙ (1 − M)     (Eq. 1)
       F2 = I2 ⊙ M  +  I1 ⊙ (1 − M)     (Eq. 2)

Result: F1 and F2 share the same face geometry but have colour/frequency
inconsistencies across the mask boundary — the same artifact signature that
genuine deepfakes exhibit.

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import random
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


class SelfMixAugment:
    """
    Converts a real PIL image into a (real, F1, F2) triplet for
    self-supervised disentanglement training.

    Args:
        img_size (int): Target square resolution. Default: 224.
    """

    def __init__(self, img_size: int = 224):
        self.img_size = img_size

        # ── Branch 1: heavy colour shift ──────────────────────────────────────
        self.aug_color = T.Compose([
            T.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1,
            ),
            T.RandomGrayscale(p=0.05),
        ])

        # ── Branch 2: spatial + mild colour ───────────────────────────────────
        self.aug_geo = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(
                degrees=5,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
            ),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ])

        self.to_tensor = T.ToTensor()

    # ── Mask construction ─────────────────────────────────────────────────────

    def _smooth_ellipse_mask(self, h: int, w: int, r: float) -> torch.Tensor:
        """
        Generates a soft elliptical mask centred on the image.

        The ellipse approximates the inner face convex hull seen in real
        deepfakes. A sigmoid function softens the boundary to mimic
        Gaussian-blended blending masks used in compositing.

        Args:
            h, w : image height / width in pixels
            r    : blending ratio scalar in (0, 1] — controls mask intensity

        Returns:
            mask : (1, H, W) float tensor in [0, r]
        """
        cy, cx = h / 2.0, w / 2.0

        # Randomise semi-axes so masks vary across training samples
        ry = random.uniform(0.25, 0.45) * h
        rx = random.uniform(0.25, 0.45) * w

        # Distance map: ≤ 1 inside ellipse
        ys = torch.arange(h).float().unsqueeze(1).expand(h, w)
        xs = torch.arange(w).float().unsqueeze(0).expand(h, w)
        dist = ((ys - cy) / ry) ** 2 + ((xs - cx) / rx) ** 2

        # Soft boundary via sigmoid (replaces Gaussian blur from paper)
        soft_mask = torch.sigmoid(6.0 * (1.0 - dist)) * (dist <= 1.0).float()

        # Scale by blending ratio r
        return (soft_mask * r).unsqueeze(0)   # → (1, H, W)

    # ── Main call ─────────────────────────────────────────────────────────────

    def __call__(self, pil_img: Image.Image):
        """
        Args:
            pil_img: PIL Image in RGB mode

        Returns:
            real (3, H, W): original image tensor
            F1   (3, H, W): forged image — I1 inside ellipse, I2 outside
            F2   (3, H, W): forged image — I2 inside ellipse, I1 outside
        """
        h = w = self.img_size
        pil_img = pil_img.resize((w, h), Image.BILINEAR)

        # Two augmented views
        I1 = self.to_tensor(self.aug_color(pil_img))   # (3, H, W)
        I2 = self.to_tensor(self.aug_geo(pil_img))     # (3, H, W)

        # Random blending ratio r ∈ (0.3, 1.0]
        r = random.uniform(0.3, 1.0)
        M = self._smooth_ellipse_mask(h, w, r)          # (1, H, W)

        # Blending equations (paper Eqs. 1–2)
        F1 = I1 * M + I2 * (1.0 - M)
        F2 = I2 * M + I1 * (1.0 - M)

        real = self.to_tensor(pil_img)
        return real, F1, F2
