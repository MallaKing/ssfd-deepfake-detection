"""
src/model.py
────────────
SSFD Model Architecture (paper §3.4)

Components
──────────
1. SharedBackboneEncoder
   • ONE EfficientNet-B4 backbone (memory-efficient vs. two separate backbones)
   • Two independent MLP projection heads → content vector c, forgery vector f
   • Early MBConv blocks frozen for stability and VRAM savings

2. LightweightDecoder
   • Projects [c, f] → spatial seed (7×7)
   • AdaIN: forgery vector modulates content feature statistics (paper Eq. 4)
       AdaIN(c, f) = σ(f) · (c − μ(c)) / σ(c) + μ(f)
   • Five ConvTranspose upsampling blocks → (3, 224, 224) image

3. ClassificationHead
   • Thin MLP operating on forgery vector f only
   • Content features NEVER reach the classifier → no identity leakage

4. SSFD  (full model)
   • Encodes real + fake1 + fake2
   • Self-reconstruction:  D(c_F1, f_F1) ≈ F1
   • Cross-reconstruction: D(c_F1, f_F2) ≈ F1  (swap forgery vectors)
   • Returns all tensors needed to compute the three loss terms

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet


# ─────────────────────────────────────────────────────────────────────────────
# 1. Encoder
# ─────────────────────────────────────────────────────────────────────────────

class SharedBackboneEncoder(nn.Module):
    """
    Shared EfficientNet-B4 feature extractor with two independent projection
    heads for content (c) and forgery (f) representations.

    Using one shared backbone instead of two separate EfficientNet-B4 models
    halves the VRAM footprint while preserving feature independence through
    the separate projection heads.

    Args:
        feat_dim      (int): Output dimension for both c and f. Default: 128.
        freeze_blocks (int): Number of early MBConv blocks to freeze.
                             Paper uses the full backbone; we freeze early
                             blocks to save ~30% activation memory. Default: 4.
    """

    def __init__(self, feat_dim: int = 128, freeze_blocks: int = 4):
        super().__init__()
        self.feat_dim = feat_dim

        # ── Load EfficientNet-B4 backbone ─────────────────────────────────────
        backbone = EfficientNet.from_pretrained("efficientnet-b4")
        backbone_out_dim = backbone._fc.in_features   # 1792 for B4

        # Detach backbone components for manual forward pass
        self.stem      = backbone._conv_stem
        self.bn0       = backbone._bn0
        self.blocks    = backbone._blocks
        self.conv_head = backbone._conv_head
        self.bn1       = backbone._bn1
        self.pool      = nn.AdaptiveAvgPool2d(1)
        self.swish     = backbone._swish

        # ── Freeze early MBConv blocks ────────────────────────────────────────
        for i, blk in enumerate(self.blocks):
            if i < freeze_blocks:
                for p in blk.parameters():
                    p.requires_grad = False

        # ── Two independent projection heads ──────────────────────────────────
        def _projection_head():
            return nn.Sequential(
                nn.Linear(backbone_out_dim, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(512, feat_dim),
            )

        self.head_c = _projection_head()   # content head
        self.head_f = _projection_head()   # forgery head

    def _backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled global features from input image."""
        x = self.swish(self.bn0(self.stem(x)))
        for blk in self.blocks:
            x = blk(x)
        x = self.swish(self.bn1(self.conv_head(x)))
        return self.pool(x).flatten(1)   # → (B, 1792)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 3, H, W) image tensor

        Returns:
            c: (B, feat_dim) content features — forgery-irrelevant
            f: (B, feat_dim) forgery features — manipulation artifacts
        """
        feats = self._backbone_features(x)
        return self.head_c(feats), self.head_f(feats)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Decoder
# ─────────────────────────────────────────────────────────────────────────────

class LightweightDecoder(nn.Module):
    """
    Conditional image reconstruction decoder using AdaIN.

    AdaIN (Adaptive Instance Normalization) — paper Eq. 4:
        AdaIN(c, f) = σ(f) · (c − μ(c)) / σ(c)  +  μ(f)

    The forgery vector f is mapped to (gamma, beta) via a small MLP, which
    then modulates the normalised content feature maps. This architecturally
    forces:
      • c to carry image structure / geometry
      • f to carry style / artifact signature

    Upsampling chain: 7 → 14 → 28 → 56 → 112 → 224

    Args:
        feat_dim (int): Dimension of c and f vectors. Default: 128.
        img_size (int): Output image resolution (square). Default: 224.
    """

    def __init__(self, feat_dim: int = 128, img_size: int = 224):
        super().__init__()
        self.feat_dim = feat_dim
        self.img_size = img_size

        # Project concatenated [c, f] → spatial seed (B, 256, 7, 7)
        self.project = nn.Sequential(
            nn.Linear(feat_dim * 2, 256 * 7 * 7),
            nn.ReLU(inplace=True),
        )

        # AdaIN style MLP: f → (gamma, beta) for seed normalisation
        # Outputs 2×256 = 512 values (gamma + beta for each of 256 channels)
        self.adain_mlp = nn.Linear(feat_dim, 256 * 2)

        # ── Upsampling blocks ─────────────────────────────────────────────────
        def _up_block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.InstanceNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.up1   = _up_block(256, 128)    # 7  → 14
        self.up2   = _up_block(128,  64)    # 14 → 28
        self.up3   = _up_block( 64,  32)    # 28 → 56
        self.up4   = _up_block( 32,  16)    # 56 → 112
        self.up5   = _up_block( 16,   8)    # 112 → 224
        self.final = nn.Conv2d(8, 3, kernel_size=3, padding=1)

    def _adain(self, x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """
        Apply AdaIN to spatial feature map x using style from f.

        Args:
            x: (B, C, H, W) content feature map
            f: (B, feat_dim) forgery vector

        Returns:
            (B, C, H, W) AdaIN-normalised feature map
        """
        B, C, H, W = x.shape

        # Map f → gamma, beta (each B × C)
        gb    = self.adain_mlp(f)                            # (B, 2C)
        gamma = gb[:, :C].view(B, C, 1, 1)
        beta  = gb[:, C:].view(B, C, 1, 1)

        # Normalise content features
        mu  = x.mean(dim=[2, 3], keepdim=True)
        sig = x.std(dim=[2, 3],  keepdim=True) + 1e-5

        return gamma * (x - mu) / sig + beta                 # AdaIN (Eq. 4)

    def forward(self, c: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct image from content vector c and forgery vector f.

        Args:
            c: (B, feat_dim) content features
            f: (B, feat_dim) forgery features

        Returns:
            (B, 3, img_size, img_size) reconstructed image in [0, 1]
        """
        # Build spatial seed and apply AdaIN at the base level
        seed = self.project(torch.cat([c, f], dim=1))        # (B, 256×7×7)
        seed = seed.view(-1, 256, 7, 7)                      # (B, 256, 7, 7)
        seed = self._adain(seed, f)

        # Upsample
        x = self.up1(seed)    # 7  → 14
        x = self.up2(x)       # 14 → 28
        x = self.up3(x)       # 28 → 56
        x = self.up4(x)       # 56 → 112
        x = self.up5(x)       # 112 → 224

        return torch.sigmoid(self.final(x))                  # → [0, 1]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Classification Head
# ─────────────────────────────────────────────────────────────────────────────

class ClassificationHead(nn.Module):
    """
    Thin MLP classifier operating on the forgery feature vector f only.

    The content vector c NEVER enters this module, ensuring the model cannot
    use identity information to make forgery decisions (implicit identity
    leakage prevention).

    Args:
        feat_dim (int): Input dimension (= forgery vector dimension). Default: 128.
    """

    def __init__(self, feat_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, 1),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f: (B, feat_dim) forgery features

        Returns:
            (B, 1) raw logit — apply sigmoid for probability
        """
        return self.mlp(f)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Full SSFD Model
# ─────────────────────────────────────────────────────────────────────────────

class SSFD(nn.Module):
    """
    Self-Supervised Feature Disentanglement model.

    Forward pass processes a triplet (real, fake1, fake2) and returns a
    dictionary containing all tensors required for loss computation:

      • Self-reconstruction:  D(c_F1, f_F1) ≈ F1,  D(c_F2, f_F2) ≈ F2
      • Cross-reconstruction: D(c_F1, f_F2) ≈ F1,  D(c_F2, f_F1) ≈ F2
      • Classification logits for real, fake1, fake2

    Args:
        feat_dim      (int): Shared feature dimension for c and f. Default: 128.
        img_size      (int): Input/output image resolution. Default: 224.
        freeze_blocks (int): EfficientNet blocks to freeze. Default: 4.
    """

    def __init__(self, feat_dim: int = 128, img_size: int = 224,
                 freeze_blocks: int = 4):
        super().__init__()
        self.encoder  = SharedBackboneEncoder(feat_dim, freeze_blocks)
        self.decoder  = LightweightDecoder(feat_dim, img_size)
        self.cls_head = ClassificationHead(feat_dim)

    # ── Convenience wrappers ──────────────────────────────────────────────────

    def encode(self, x: torch.Tensor):
        """Returns (content_vec, forgery_vec) for input x."""
        return self.encoder(x)

    def decode(self, c: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Reconstruct image from content c and forgery f."""
        return self.decoder(c, f)

    def classify(self, f: torch.Tensor) -> torch.Tensor:
        """Raw logit from forgery features (apply sigmoid for P(fake))."""
        return self.cls_head(f)

    # ── Full forward ──────────────────────────────────────────────────────────

    def forward(self, real: torch.Tensor,
                fake1: torch.Tensor,
                fake2: torch.Tensor) -> dict:
        """
        Args:
            real  : (B, 3, H, W) original real images
            fake1 : (B, 3, H, W) self-supervised forged images (F1)
            fake2 : (B, 3, H, W) self-supervised forged images (F2)

        Returns:
            dict with keys:
              rec_f1, rec_f2       — self-reconstructions
              cross_f1, cross_f2   — cross-reconstructions
              logit_real, logit_f1, logit_f2  — classification logits
              c_r, f_r, c_f1, f_f1, c_f2, f_f2  — feature vectors
        """
        # ── Encode all three inputs ───────────────────────────────────────────
        c_r,  f_r  = self.encode(real)
        c_f1, f_f1 = self.encode(fake1)
        c_f2, f_f2 = self.encode(fake2)

        # ── Self-reconstruction (paper Eq. 6) ─────────────────────────────────
        # D(c_F1, f_F1) ≈ F1   and   D(c_F2, f_F2) ≈ F2
        rec_f1 = self.decode(c_f1, f_f1)
        rec_f2 = self.decode(c_f2, f_f2)

        # ── Cross-reconstruction (paper Eq. 7) ────────────────────────────────
        # Swap forgery vectors: content from F1 but style from F2 → still ≈ F1
        # If disentanglement is correct, output depends only on c, not f
        cross_f1 = self.decode(c_f1, f_f2)
        cross_f2 = self.decode(c_f2, f_f1)

        # ── Classification ────────────────────────────────────────────────────
        logit_real = self.classify(f_r)
        logit_f1   = self.classify(f_f1)
        logit_f2   = self.classify(f_f2)

        return dict(
            rec_f1=rec_f1,       rec_f2=rec_f2,
            cross_f1=cross_f1,   cross_f2=cross_f2,
            logit_real=logit_real,
            logit_f1=logit_f1,
            logit_f2=logit_f2,
            c_r=c_r,   f_r=f_r,
            c_f1=c_f1, f_f1=f_f1,
            c_f2=c_f2, f_f2=f_f2,
        )
