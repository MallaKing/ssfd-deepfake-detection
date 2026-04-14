"""
src/predict.py
──────────────
Inference utilities for SSFD.

Two entry points:
  1. predict_image()  — single PIL Image → dict with prob and label
  2. predict_batch()  — list of PIL Images → list of dicts

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import torch
import torchvision.transforms as T
from torch.cuda.amp import autocast
from PIL import Image
from src.model import SSFD

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _get_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
    ])


@torch.no_grad()
def predict_image(model: SSFD,
                  pil_img: Image.Image,
                  img_size: int = 224,
                  threshold: float = 0.5) -> dict:
    """
    Run inference on a single face image.

    Args:
        model     : loaded SSFD model in eval mode
        pil_img   : PIL Image (RGB)
        img_size  : resize target (must match training config)
        threshold : decision boundary for FAKE/REAL label

    Returns:
        {
          "prob_fake" : float in [0, 1]  — probability of being deepfake
          "label"     : "FAKE" or "REAL"
          "confident" : bool — whether abs(prob - 0.5) > 0.2
        }
    """
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    transform = _get_transform(img_size)
    x = transform(pil_img).unsqueeze(0).to(DEVICE)

    model.eval()
    with autocast():
        _, f = model.encode(x)
        prob = torch.sigmoid(model.classify(f)).item()

    return {
        "prob_fake":  round(prob, 4),
        "label":      "FAKE" if prob >= threshold else "REAL",
        "confident":  abs(prob - 0.5) > 0.2,
    }


@torch.no_grad()
def predict_batch(model: SSFD,
                  images: list,
                  img_size: int = 224,
                  threshold: float = 0.5) -> list:
    """
    Run inference on a list of PIL Images.

    Args:
        model     : loaded SSFD model in eval mode
        images    : list of PIL Image objects
        img_size  : resize target
        threshold : decision boundary

    Returns:
        List of prediction dicts (same format as predict_image)
    """
    transform = _get_transform(img_size)
    tensors   = []

    for img in images:
        if img.mode != "RGB":
            img = img.convert("RGB")
        tensors.append(transform(img))

    batch = torch.stack(tensors).to(DEVICE)

    model.eval()
    with autocast():
        _, f = model.encode(batch)
        probs = torch.sigmoid(model.classify(f)).cpu().float().numpy().flatten()

    results = []
    for p in probs:
        results.append({
            "prob_fake":  round(float(p), 4),
            "label":      "FAKE" if float(p) >= threshold else "REAL",
            "confident":  abs(float(p) - 0.5) > 0.2,
        })
    return results
