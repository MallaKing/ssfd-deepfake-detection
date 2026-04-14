"""
src/dataset.py
──────────────
Streaming dataset wrapper for self-supervised deepfake detection training.

We use HuggingFace streaming datasets so that the full dataset never needs
to be downloaded to disk. Each item yields a (real, F1, F2) triplet produced
by SelfMixAugment — no external deepfake images are required.

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

from torch.utils.data import IterableDataset, DataLoader
from src.augment import SelfMixAugment


class StreamingFaceDataset(IterableDataset):
    """
    Wraps any HuggingFace iterable/streaming dataset that has an 'image'
    column containing PIL Images.

    Each iteration yields:
        real  (3, H, W) — original face image tensor
        F1    (3, H, W) — self-supervised forged image (mask inside)
        F2    (3, H, W) — self-supervised forged image (mask outside)

    Args:
        hf_dataset : a HuggingFace IterableDataset
        augment    : SelfMixAugment instance
        limit      : max number of images to yield per epoch
    """

    def __init__(self, hf_dataset, augment: SelfMixAugment, limit: int = 5000):
        self.ds    = hf_dataset
        self.aug   = augment
        self.limit = limit

    def __iter__(self):
        count = 0
        for item in self.ds:
            if count >= self.limit:
                break
            try:
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                yield self.aug(img)
                count += 1
            except Exception:
                # Skip corrupted / unreadable items silently
                continue


def build_loader(hf_dataset, augment: SelfMixAugment,
                 limit: int = 5000, batch_size: int = 4,
                 num_workers: int = 0, pin_memory: bool = True) -> DataLoader:
    """
    Convenience factory that returns a DataLoader from a streaming dataset.

    Args:
        hf_dataset   : HuggingFace iterable dataset
        augment      : SelfMixAugment instance
        limit        : images per epoch
        batch_size   : micro-batch size
        num_workers  : DataLoader workers (0 = main process, safe for streaming)
        pin_memory   : pin tensors to CUDA page-locked memory

    Returns:
        DataLoader yielding (real, F1, F2) batches
    """
    ds = StreamingFaceDataset(hf_dataset, augment, limit=limit)
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
