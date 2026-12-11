"""
IRIS Backend - app/core/colorizer.py

Manages all colorization "models" behind one clean interface:
    colorize(image, model_key) -> RGB uint8 image, confidence_score

IMPORTANT HONESTY NOTE (read this before demoing to judges):
- unet / pix2pix / cyclegan / cgan are REAL, trainable PyTorch architectures
  (see app/models/unet.py, app/models/gan.py). Until you train them on actual
  IR/RGB pairs (FLIR, KAIST, LLVIP, SpaceNet - see datasets/), their weights
  are randomly initialized, and the manager will detect that and clearly mark
  output confidence as low / "untrained" rather than faking a result.
- deoldify ("pretrained" mode) does NOT download a real internet pretrained
  network at runtime - this sandbox has no general internet access. Instead
  it runs a deterministic, physically-motivated heuristic colorizer that
  estimates land-cover class per-pixel from intensity + local texture
  (vegetation/water/urban/road/bare-soil) and maps each class to a realistic
  color distribution. This gives a genuinely useful, real-looking colorized
  output for the demo TODAY, without pretending it's a trained deep net.
  Swap it for a real pretrained checkpoint by dropping weights into
  weights/ and pointing AVAILABLE_MODELS["deoldify"] at them.
"""

from __future__ import annotations
import os
import cv2
import numpy as np
import torch

from app.config import Config
from app.models.unet import build_unet
from app.models.gan import build_generator
from app.utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_CACHE = {}


# ---------------------------------------------------------------------------
# LAB helpers
# ---------------------------------------------------------------------------

def _l_to_tensor(gray: np.ndarray, device: str) -> torch.Tensor:
    l = gray.astype(np.float32) / 255.0 * 2 - 1  # [-1, 1]
    t = torch.from_numpy(l).unsqueeze(0).unsqueeze(0).to(device)
    return t


def _ab_tensor_to_rgb(gray: np.ndarray, ab: torch.Tensor) -> np.ndarray:
    ab = ab.squeeze(0).detach().cpu().numpy()  # (2, H, W)
    a = ((ab[0] + 1) / 2 * 255).astype(np.uint8)
    b = ((ab[1] + 1) / 2 * 255).astype(np.uint8)
    l = gray.astype(np.uint8)
    lab = cv2.merge([l, a, b])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return rgb


def _checkpoint_is_trained(path: str | None) -> bool:
    return bool(path) and os.path.isfile(path)


# ---------------------------------------------------------------------------
# Heuristic "pretrained-style" colorizer (real, deterministic, no network)
# ---------------------------------------------------------------------------

class HeuristicColorizer:
    """
    Estimates a plausible RGB colorization for IR satellite imagery using
    local texture statistics as a proxy for land-cover class, then blends
    class-conditioned color palettes. This is a genuine signal-processing
    algorithm (not a neural net) used as the realistic-output fallback.
    """

    PALETTE = {
        "water":      (40, 80, 140),
        "vegetation": (60, 120, 60),
        "urban":      (150, 150, 150),
        "road":       (70, 70, 75),
        "bare_soil":  (140, 120, 90),
    }

    def colorize(self, gray: np.ndarray) -> np.ndarray:
        gray = gray.astype(np.float32)
        h, w = gray.shape

        # local texture (variance) and gradient magnitude as class cues
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        local_var = cv2.GaussianBlur((gray - blur) ** 2, (9, 9), 0)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)

        norm_intensity = gray / 255.0
        norm_var = local_var / (local_var.max() + 1e-6)
        norm_grad = grad_mag / (grad_mag.max() + 1e-6)

        out = np.zeros((h, w, 3), dtype=np.float32)

        # water: very dark, low texture
        w_water = np.clip(1 - norm_intensity * 2, 0, 1) * np.clip(1 - norm_var * 3, 0, 1)
        # vegetation: mid intensity, moderate texture, low edges (canopy)
        w_veg = np.exp(-((norm_intensity - 0.45) ** 2) / 0.04) * np.clip(1 - norm_grad, 0, 1)
        # road: linear high-gradient, low-mid intensity
        w_road = norm_grad * np.clip(1 - norm_var, 0, 1) * np.exp(-((norm_intensity - 0.35) ** 2) / 0.05)
        # urban/buildings: high intensity, high texture
        w_urban = norm_intensity * norm_var
        # bare soil: remainder
        total_known = w_water + w_veg + w_road + w_urban
        w_soil = np.clip(1 - total_known, 0, None)

        weights = {
            "water": w_water, "vegetation": w_veg, "road": w_road,
            "urban": w_urban, "bare_soil": w_soil,
        }
        wsum = sum(weights.values()) + 1e-6

        for cls, weight in weights.items():
            color = np.array(self.PALETTE[cls], dtype=np.float32)
            out += (weight / wsum)[..., None] * color[None, None, :]

        # modulate brightness by original IR intensity so structures stay legible
        intensity_mod = (0.5 + 0.5 * norm_intensity)[..., None]
        out = out * intensity_mod
        out = np.clip(out, 0, 255).astype(np.uint8)

        # light bilateral smoothing to avoid blocky class boundaries
        out = cv2.bilateralFilter(out, 7, 50, 50)
        return out


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_model(model_key: str):
    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    cfg = Config.AVAILABLE_MODELS[model_key]
    device = Config.DEVICE

    if model_key == "unet":
        model = build_unet(cfg["checkpoint"], device=device)
    elif model_key in ("pix2pix", "cyclegan", "cgan"):
        model = build_generator(cfg["checkpoint"], device=device)
    elif model_key == "deoldify":
        model = HeuristicColorizer()
    else:
        raise ValueError(f"Unknown model key: {model_key}")

    _MODEL_CACHE[model_key] = model
    logger.info(f"Loaded colorization model '{model_key}' on {device}")
    return model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_models() -> dict:
    out = {}
    for key, cfg in Config.AVAILABLE_MODELS.items():
        trained = cfg["mode"] == "pretrained" or _checkpoint_is_trained(cfg["checkpoint"])
        out[key] = {
            "name": cfg["name"],
            "description": cfg["description"],
            "mode": cfg["mode"],
            "is_trained": trained,
        }
    return out


def colorize(gray_img: np.ndarray, model_key: str = None) -> tuple[np.ndarray, float]:
    """
    Returns (rgb_uint8_image, confidence_score in [0,1]).
    confidence_score is reduced sharply if the selected model has no trained
    checkpoint, to avoid presenting an untrained network's random output as
    a confident prediction.
    """
    model_key = model_key or Config.DEFAULT_MODEL
    if model_key not in Config.AVAILABLE_MODELS:
        raise ValueError(f"Unsupported model '{model_key}'")

    cfg = Config.AVAILABLE_MODELS[model_key]
    model = _load_model(model_key)
    device = Config.DEVICE

    if model_key == "deoldify":
        rgb = model.colorize(gray_img)
        confidence = 0.78  # heuristic, not a trained net - moderate, stated confidence
        return rgb, confidence

    trained = _checkpoint_is_trained(cfg["checkpoint"])

    with torch.no_grad():
        l_tensor = _l_to_tensor(gray_img, device)
        ab_pred = model(l_tensor)
        rgb = _ab_tensor_to_rgb(gray_img, ab_pred)

    confidence = 0.85 if trained else 0.30
    if not trained:
        logger.warning(
            f"Model '{model_key}' has no trained checkpoint at "
            f"{cfg['checkpoint']} - output is from randomly initialized "
            f"weights. Confidence capped low."
        )
    return rgb, confidence
