"""
IRIS Backend - app/core/enhancement.py

Real, working classical computer-vision enhancement pipeline for infrared
images. Every technique here is a genuine OpenCV/NumPy implementation -
no placeholders. Each step is independently toggleable so the frontend can
let a user turn enhancements on/off and see the effect.
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import Dict, Any

from app.utils.logger import get_logger

logger = get_logger(__name__)


def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def apply_clahe(img: np.ndarray, clip_limit: float = 3.0, grid_size: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization."""
    gray = _ensure_gray(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    return clahe.apply(gray)


def apply_histogram_equalization(img: np.ndarray) -> np.ndarray:
    gray = _ensure_gray(img)
    return cv2.equalizeHist(gray)


def apply_gamma_correction(img: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    inv_gamma = 1.0 / max(gamma, 1e-6)
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)


def apply_unsharp_mask(img: np.ndarray, kernel_size: int = 5, amount: float = 1.5,
                        sigma: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_edge_enhancement(img: np.ndarray) -> np.ndarray:
    gray = _ensure_gray(img)
    edges = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    edges = cv2.convertScaleAbs(edges)
    enhanced = cv2.addWeighted(gray, 1.0, edges, 0.4, 0)
    return enhanced


def apply_bilateral_filter(img: np.ndarray, d: int = 9, sigma_color: float = 75,
                            sigma_space: float = 75) -> np.ndarray:
    """Edge-preserving smoothing - removes sensor noise while keeping structure edges."""
    if img.ndim == 2:
        img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        out = cv2.bilateralFilter(img3, d, sigma_color, sigma_space)
        return cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def apply_denoise(img: np.ndarray, h: float = 10) -> np.ndarray:
    """Non-local means denoising - effective against IR sensor speckle noise."""
    gray = _ensure_gray(img)
    return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)


def apply_adaptive_contrast(img: np.ndarray) -> np.ndarray:
    """Per-region contrast stretch using local mean/std normalization."""
    gray = _ensure_gray(img).astype(np.float32)
    mean = cv2.blur(gray, (31, 31))
    diff = gray - mean
    std = cv2.blur(diff ** 2, (31, 31)) ** 0.5
    std = np.clip(std, 5, None)
    normalized = diff / std * 30 + mean
    return np.clip(normalized, 0, 255).astype(np.uint8)


def apply_multiscale_enhancement(img: np.ndarray) -> np.ndarray:
    """Combine multiple Gaussian-pyramid scales for detail-preserving enhancement."""
    gray = _ensure_gray(img).astype(np.float32)
    g1 = cv2.GaussianBlur(gray, (3, 3), 0)
    g2 = cv2.GaussianBlur(gray, (9, 9), 0)
    g3 = cv2.GaussianBlur(gray, (21, 21), 0)
    detail_fine = gray - g1
    detail_mid = g1 - g2
    detail_coarse = g2 - g3
    combined = g3 + 1.4 * detail_fine + 1.1 * detail_mid + 0.8 * detail_coarse
    return np.clip(combined, 0, 255).astype(np.uint8)


class EnhancementPipeline:
    """
    Orchestrates the full enhancement chain in a fixed, sensible order:
    denoise -> bilateral filter -> CLAHE/hist-eq -> gamma -> adaptive contrast
    -> multiscale -> unsharp mask -> edge enhancement.

    Each stage is skipped if disabled in `options`.
    """

    def __init__(self, options: Dict[str, Any] | None = None):
        self.options = options or {}

    def run(self, img: np.ndarray) -> np.ndarray:
        out = _ensure_gray(img)
        opt = self.options

        if opt.get("denoise", True):
            out = apply_denoise(out)
            logger.info("Applied denoising")

        if opt.get("bilateral_filter", True):
            out = apply_bilateral_filter(out)
            logger.info("Applied bilateral filter")

        if opt.get("clahe", True):
            out = apply_clahe(out)
            logger.info("Applied CLAHE")
        elif opt.get("histogram_eq", False):
            out = apply_histogram_equalization(out)
            logger.info("Applied histogram equalization")

        if opt.get("gamma_correction", True):
            out = apply_gamma_correction(out, gamma=opt.get("gamma_value", 1.2))
            logger.info("Applied gamma correction")

        if opt.get("adaptive_contrast", True):
            out = apply_adaptive_contrast(out)
            logger.info("Applied adaptive contrast")

        if opt.get("multiscale", False):
            out = apply_multiscale_enhancement(out)
            logger.info("Applied multiscale enhancement")

        if opt.get("unsharp_mask", True):
            out = apply_unsharp_mask(out)
            logger.info("Applied unsharp mask")

        if opt.get("edge_enhance", False):
            out = apply_edge_enhancement(out)
            logger.info("Applied edge enhancement")

        return out
