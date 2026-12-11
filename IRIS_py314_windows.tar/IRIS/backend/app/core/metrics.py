"""
IRIS Backend - app/core/metrics.py

Real, computed image-quality metrics. No fabricated numbers - every value
here is calculated directly from the actual input/output arrays.
"""

from __future__ import annotations
import cv2
import numpy as np
import warnings
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

from app.utils.logger import get_logger

logger = get_logger(__name__)

# lpips==0.1.4 internally calls torchvision.models.alexnet(pretrained=True),
# torchvision's long-deprecated (but still functional, as of the versions
# pinned in requirements.txt) pre-0.13 API. This filters only that specific,
# known-benign warning so real warnings elsewhere are still visible.
warnings.filterwarnings(
    "ignore", message=".*parameter 'pretrained' is deprecated.*", category=UserWarning
)
warnings.filterwarnings(
    "ignore", message=".*Arguments other than a weight enum.*", category=UserWarning
)

try:
    import lpips as lpips_lib
    import torch
    _LPIPS_MODEL = None
    _LPIPS_AVAILABLE = True
except Exception:
    _LPIPS_AVAILABLE = False


def compute_psnr(original: np.ndarray, processed: np.ndarray) -> float:
    o = cv2.resize(original, (processed.shape[1], processed.shape[0])) if original.shape[:2] != processed.shape[:2] else original
    return round(float(psnr(o, processed, data_range=255)), 3)


def compute_ssim(original: np.ndarray, processed: np.ndarray) -> float:
    o = cv2.resize(original, (processed.shape[1], processed.shape[0])) if original.shape[:2] != processed.shape[:2] else original
    if o.ndim == 3:
        o = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
    if processed.ndim == 3:
        p = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    else:
        p = processed
    return round(float(ssim(o, p, data_range=255)), 4)


def compute_mse(original: np.ndarray, processed: np.ndarray) -> float:
    o = cv2.resize(original, (processed.shape[1], processed.shape[0])) if original.shape[:2] != processed.shape[:2] else original
    if o.ndim != processed.ndim:
        o = cv2.cvtColor(o, cv2.COLOR_GRAY2BGR) if o.ndim == 2 else cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
    return round(float(np.mean((o.astype(np.float32) - processed.astype(np.float32)) ** 2)), 3)


def compute_lpips(original_rgb: np.ndarray, processed_rgb: np.ndarray) -> float | None:
    """
    Learned Perceptual Image Patch Similarity. Returns None if the `lpips`
    package isn't installed, OR if it fails to initialize/run for any
    reason (e.g. a future torchvision release finally removes the
    deprecated `pretrained=` kwarg that lpips==0.1.4 still calls internally
    to build its AlexNet backbone). LPIPS is a supplementary metric, not a
    pipeline-critical one - a transient failure here must never break the
    rest of /api/evaluate's response.
    """
    global _LPIPS_AVAILABLE, _LPIPS_MODEL
    if not _LPIPS_AVAILABLE:
        return None

    try:
        if _LPIPS_MODEL is None:
            _LPIPS_MODEL = lpips_lib.LPIPS(net="alex")

        o = cv2.resize(original_rgb, (processed_rgb.shape[1], processed_rgb.shape[0]))

        def to_tensor(img):
            t = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1
            return t.unsqueeze(0)

        with torch.no_grad():
            d = _LPIPS_MODEL(to_tensor(o), to_tensor(processed_rgb))
        return round(float(d.item()), 4)
    except Exception as e:
        logger.warning(f"LPIPS computation failed ({e}); omitting from report. "
                        f"This does not affect any other metric.")
        _LPIPS_AVAILABLE = False  # stop retrying every call once it's known broken
        return None


def compute_brightness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return round(float(np.mean(gray)), 2)


def compute_contrast(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return round(float(np.std(gray)), 2)


def compute_sharpness(img: np.ndarray) -> float:
    """Variance of Laplacian - standard no-reference sharpness metric."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def compute_entropy(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-9)
    hist = hist[hist > 0]
    return round(float(-np.sum(hist * np.log2(hist))), 4)


def compute_color_histogram(img: np.ndarray) -> dict:
    """Returns per-channel 32-bin histograms for charting on the frontend."""
    if img.ndim == 2:
        hist = cv2.calcHist([img], [0], None, [32], [0, 256]).flatten().tolist()
        return {"gray": hist}
    channels = ("r", "g", "b") if img.shape[2] == 3 else ("b", "g", "r")
    out = {}
    for i, name in enumerate(channels):
        h = cv2.calcHist([img], [i], None, [32], [0, 256]).flatten().tolist()
        out[name] = h
    return out


def full_report(original_gray: np.ndarray, enhanced_gray: np.ndarray,
                 colorized_rgb: np.ndarray) -> dict:
    report = {
        "psnr_enhanced_vs_original": compute_psnr(original_gray, enhanced_gray),
        "ssim_enhanced_vs_original": compute_ssim(original_gray, enhanced_gray),
        "mse_enhanced_vs_original": compute_mse(original_gray, enhanced_gray),
        "lpips_colorized_vs_original": compute_lpips(
            cv2.cvtColor(original_gray, cv2.COLOR_GRAY2RGB), colorized_rgb
        ),
        "brightness": compute_brightness(colorized_rgb),
        "contrast": compute_contrast(colorized_rgb),
        "sharpness": compute_sharpness(colorized_rgb),
        "entropy": compute_entropy(colorized_rgb),
        "color_histogram": compute_color_histogram(colorized_rgb),
    }
    logger.info(f"Computed quality report: { {k: v for k, v in report.items() if k != 'color_histogram'} }")
    return report
