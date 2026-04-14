"""
SSFD — Self-Supervised Feature Disentanglement for Deepfake Detection
Based on: Yan et al., Mathematics 2025, 13, 2024
Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""
from src.model   import SSFD
from src.augment import SelfMixAugment
from src.losses  import total_loss
from src.sam     import SAM
from src.train   import train, load_checkpoint, plot_history
from src.predict import predict_image, predict_batch

__all__ = [
    "SSFD", "SelfMixAugment", "total_loss", "SAM",
    "train", "load_checkpoint", "plot_history",
    "predict_image", "predict_batch",
]
