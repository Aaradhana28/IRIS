"""
IRIS Training - training/loss.py

Real, working loss functions for all five colorization variants.

  - L1Loss / SmoothL1: pixel-level ab-channel regression (U-Net)
  - PerceptualLoss: VGG16 feature-space loss for realistic texture (Pix2Pix, cGAN)
  - SSIMLoss: structural similarity loss, complements L1 for sharp edges
  - GANLoss: vanilla / LSGAN adversarial loss for the discriminator & generator
  - CycleConsistencyLoss: for CycleGAN's IR->RGB->IR and RGB->IR->RGB round-trip
  - IdentityLoss: CycleGAN identity-mapping regularizer
  - CombinedColorizationLoss: convenience wrapper combining the above with
    configurable weights, used directly by train.py
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


# ---------------------------------------------------------------------------
# Pixel losses
# ---------------------------------------------------------------------------

class L1Loss(nn.Module):
    def forward(self, pred, target):
        return F.l1_loss(pred, target)


class SmoothL1Loss(nn.Module):
    def __init__(self, beta: float = 0.5):
        super().__init__()
        self.beta = beta

    def forward(self, pred, target):
        return F.smooth_l1_loss(pred, target, beta=self.beta)


# ---------------------------------------------------------------------------
# Perceptual loss (VGG16 feature space)
# ---------------------------------------------------------------------------

class PerceptualLoss(nn.Module):
    """
    Compares VGG16 feature activations of the predicted vs. target RGB image
    (reconstructed from L + predicted/target ab) at multiple layers. Captures
    texture/structure realism beyond what raw L1 can express.
    """

    LAYER_IDS = [3, 8, 15, 22]  # relu1_2, relu2_2, relu3_3, relu4_3

    def __init__(self, device: str = "cpu"):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1).features
        vgg.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg.to(device)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _normalize(self, x):
        # x expected in [-1, 1] RGB -> [0,1] -> ImageNet-normalized
        x = (x + 1) / 2
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def _features(self, x):
        x = self._normalize(x)
        feats = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.LAYER_IDS:
                feats.append(x)
            if i >= max(self.LAYER_IDS):
                break
        return feats

    def forward(self, pred_rgb, target_rgb):
        pf = self._features(pred_rgb)
        tf = self._features(target_rgb)
        loss = 0.0
        for p, t in zip(pf, tf):
            loss += F.l1_loss(p, t)
        return loss / len(pf)


# ---------------------------------------------------------------------------
# SSIM loss
# ---------------------------------------------------------------------------

class SSIMLoss(nn.Module):
    """Differentiable SSIM, computed via Gaussian-weighted local statistics."""

    def __init__(self, window_size: int = 11, channels: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.register_buffer("window", self._gaussian_window(window_size, channels))

    @staticmethod
    def _gaussian(window_size, sigma):
        coords = torch.arange(window_size).float() - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        return g / g.sum()

    def _gaussian_window(self, window_size, channels):
        g1d = self._gaussian(window_size, 1.5).unsqueeze(1)
        g2d = g1d @ g1d.t()
        window = g2d.expand(channels, 1, window_size, window_size).contiguous()
        return window

    def forward(self, pred, target):
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        window = self.window.to(pred.device)
        pad = self.window_size // 2

        mu_p = F.conv2d(pred, window, padding=pad, groups=self.channels)
        mu_t = F.conv2d(target, window, padding=pad, groups=self.channels)

        sigma_p = F.conv2d(pred * pred, window, padding=pad, groups=self.channels) - mu_p ** 2
        sigma_t = F.conv2d(target * target, window, padding=pad, groups=self.channels) - mu_t ** 2
        sigma_pt = F.conv2d(pred * target, window, padding=pad, groups=self.channels) - mu_p * mu_t

        ssim_map = ((2 * mu_p * mu_t + c1) * (2 * sigma_pt + c2)) / (
            (mu_p ** 2 + mu_t ** 2 + c1) * (sigma_p + sigma_t + c2)
        )
        return 1 - ssim_map.mean()


# ---------------------------------------------------------------------------
# Adversarial losses
# ---------------------------------------------------------------------------

class GANLoss(nn.Module):
    """Supports 'vanilla' (BCE) and 'lsgan' (MSE) adversarial loss modes."""

    def __init__(self, mode: str = "lsgan"):
        super().__init__()
        assert mode in ("vanilla", "lsgan")
        self.mode = mode
        self.loss_fn = nn.MSELoss() if mode == "lsgan" else nn.BCEWithLogitsLoss()

    def _target_tensor(self, pred, is_real: bool):
        value = 1.0 if is_real else 0.0
        return torch.full_like(pred, value)

    def forward(self, pred, is_real: bool):
        target = self._target_tensor(pred, is_real)
        return self.loss_fn(pred, target)


class CycleConsistencyLoss(nn.Module):
    """||G_rev(G_fwd(x)) - x||_1, used twice (IR cycle + RGB cycle) in CycleGAN."""

    def forward(self, reconstructed, original):
        return F.l1_loss(reconstructed, original)


class IdentityLoss(nn.Module):
    """Encourages G_IR2RGB(real_rgb) ≈ real_rgb (and vice versa) for color stability."""

    def forward(self, identity_out, real):
        return F.l1_loss(identity_out, real)


# ---------------------------------------------------------------------------
# Combined wrapper used directly by train.py
# ---------------------------------------------------------------------------

class CombinedColorizationLoss(nn.Module):
    """
    weights: dict with any subset of {l1, perceptual, ssim, gan} -> float
    Only computes the terms whose weight is > 0 and whose required inputs
    are provided, so the same class serves U-Net (l1+ssim only) and
    Pix2Pix/cGAN (l1+perceptual+ssim+gan).
    """

    def __init__(self, weights: dict, device: str = "cpu", use_perceptual: bool = True):
        super().__init__()
        self.weights = weights
        self.l1 = L1Loss()
        self.ssim = SSIMLoss(channels=2)  # operating on ab channels
        self.perceptual = PerceptualLoss(device=device) if use_perceptual and weights.get("perceptual", 0) > 0 else None
        self.gan = GANLoss(mode="lsgan")

    def generator_loss(self, pred_ab, target_ab, pred_rgb=None, target_rgb=None,
                        disc_pred_on_fake=None):
        total = 0.0
        components = {}

        if self.weights.get("l1", 0) > 0:
            l1 = self.l1(pred_ab, target_ab)
            total += self.weights["l1"] * l1
            components["l1"] = l1.item()

        if self.weights.get("ssim", 0) > 0:
            s = self.ssim(pred_ab, target_ab)
            total += self.weights["ssim"] * s
            components["ssim"] = s.item()

        if self.perceptual is not None and pred_rgb is not None and self.weights.get("perceptual", 0) > 0:
            p = self.perceptual(pred_rgb, target_rgb)
            total += self.weights["perceptual"] * p
            components["perceptual"] = p.item()

        if disc_pred_on_fake is not None and self.weights.get("gan", 0) > 0:
            g = self.gan(disc_pred_on_fake, is_real=True)  # generator wants discriminator fooled
            total += self.weights["gan"] * g
            components["gan"] = g.item()

        return total, components

    def discriminator_loss(self, disc_pred_real, disc_pred_fake):
        loss_real = self.gan(disc_pred_real, is_real=True)
        loss_fake = self.gan(disc_pred_fake, is_real=False)
        return 0.5 * (loss_real + loss_fake)
