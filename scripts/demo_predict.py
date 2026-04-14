"""
scripts/demo_predict.py
───────────────────────
Single-image deepfake detection demo.

Usage
─────
    python scripts/demo_predict.py \
        --image path/to/face.jpg \
        --checkpoint checkpoints/ssfd_best.pt

Output
──────
    ┌────────────────────────────────┐
    │  SSFD Deepfake Detector        │
    ├────────────────────────────────┤
    │  Image      : face.jpg         │
    │  P(Fake)    : 0.9230           │
    │  Prediction : FAKE             │
    │  Confident  : Yes              │
    └────────────────────────────────┘

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from PIL import Image

from src.train   import load_checkpoint
from src.predict import predict_image


def parse_args():
    parser = argparse.ArgumentParser(description="SSFD single-image deepfake detector")
    parser.add_argument("--image",      type=str, required=True,
                        help="Path to face image (JPG/PNG)")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .pt checkpoint")
    parser.add_argument("--img_size",   type=int, default=224)
    parser.add_argument("--threshold",  type=float, default=0.5)
    return parser.parse_args()


def main():
    args  = parse_args()
    model = load_checkpoint(args.checkpoint)

    pil_img = Image.open(args.image).convert("RGB")
    result  = predict_image(
        model, pil_img,
        img_size=args.img_size,
        threshold=args.threshold,
    )

    name = os.path.basename(args.image)
    w    = 36
    print("\n┌" + "─"*w + "┐")
    print("│  SSFD Deepfake Detector" + " "*(w-24) + "│")
    print("├" + "─"*w + "┤")
    print(f"│  Image      : {name:<{w-16}}│")
    print(f"│  P(Fake)    : {result['prob_fake']:<{w-16}}│")
    print(f"│  Prediction : {result['label']:<{w-16}}│")
    print(f"│  Confident  : {'Yes' if result['confident'] else 'No':<{w-16}}│")
    print("└" + "─"*w + "┘\n")


if __name__ == "__main__":
    main()
