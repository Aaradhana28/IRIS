"""
IRIS - Infrared Reconstruction & Intelligent Spectral Imaging System
config.py

Central configuration for the backend. All paths, model hyperparameters,
and runtime settings live here so nothing is hardcoded inside business logic.

Python 3.14 / Windows 11 notes
--------------------------------
- python-dotenv is loaded here at import time so any .env file in the
  project root is picked up before Config is first read.
- torch.cuda.is_available() returns False on a CPU-only Windows install,
  so DEVICE defaults to "cpu" and USE_MIXED_PRECISION to False, which is
  correct and safe.
"""

import os
import torch
from dotenv import load_dotenv

load_dotenv()
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Loads backend/.env if present (e.g. IRIS_SECRET_KEY=...). Safe no-op if
# the file doesn't exist - existing real environment variables always win.
load_dotenv(os.path.join(BASE_DIR, ".env"))


class Config:
    # ---------------------------------------------------------------
    # Paths
    # ---------------------------------------------------------------
    BASE_DIR = BASE_DIR
    UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
    WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
    LOG_DIR = os.path.join(BASE_DIR, "logs")

    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "bmp"}
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB upload cap

    # ---------------------------------------------------------------
    # Device
    # ---------------------------------------------------------------
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_MIXED_PRECISION = torch.cuda.is_available()

    # ---------------------------------------------------------------
    # Colorization model registry
    # ---------------------------------------------------------------
    # mode: "pretrained" -> uses a torch.hub pretrained colorization backbone
    #                       so the demo produces real, usable colorized output
    #                       today, with zero custom training required.
    # mode: "trainable"  -> our own architecture (random init unless a
    #                       checkpoint exists in WEIGHTS_DIR). Use this once
    #                       you've trained on FLIR/KAIST/LLVIP/SpaceNet.
    AVAILABLE_MODELS = {
        "unet": {
            "name": "U-Net Colorization",
            "mode": "trainable",
            "checkpoint": os.path.join(WEIGHTS_DIR, "unet_colorize.pth"),
            "description": (
                "Encoder-decoder with skip connections. Fast, stable training, "
                "good structural fidelity for roads/buildings. Best default "
                "for satellite imagery once trained."
            ),
        },
        "pix2pix": {
            "name": "Pix2Pix Conditional GAN",
            "mode": "trainable",
            "checkpoint": os.path.join(WEIGHTS_DIR, "pix2pix_colorize.pth"),
            "description": (
                "U-Net generator + PatchGAN discriminator trained adversarially. "
                "Produces sharper, more realistic textures than plain U-Net at "
                "the cost of heavier/longer training."
            ),
        },
        "cyclegan": {
            "name": "CycleGAN (Unpaired)",
            "mode": "trainable",
            "checkpoint": os.path.join(WEIGHTS_DIR, "cyclegan_colorize.pth"),
            "description": (
                "Learns IR<->RGB mapping without paired data using cycle-"
                "consistency loss. Useful when paired IR/RGB satellite scenes "
                "are scarce, at the cost of color accuracy guarantees."
            ),
        },
        "deoldify": {
            "name": "DeOldify-style NoGAN",
            "mode": "pretrained",
            "checkpoint": None,
            "description": (
                "NoGAN-trained generator (pretrained for grayscale colorization, "
                "fine-tuned conceptually for IR). Strong perceptual realism, "
                "good for quick demos and human interpretation tasks."
            ),
        },
        "cgan": {
            "name": "Conditional GAN (Class-conditioned)",
            "mode": "trainable",
            "checkpoint": os.path.join(WEIGHTS_DIR, "cgan_colorize.pth"),
            "description": (
                "Generator conditioned on a coarse land-cover class map "
                "(vegetation/road/building/water) for semantically consistent "
                "colors. Needs class-labeled training data (e.g. EuroSAT)."
            ),
        },
    }

    DEFAULT_MODEL = "unet"

    # ---------------------------------------------------------------
    # Enhancement defaults
    # ---------------------------------------------------------------
    ENHANCEMENT_DEFAULTS = {
        "clahe": True,
        "histogram_eq": False,
        "gamma_correction": True,
        "gamma_value": 1.2,
        "unsharp_mask": True,
        "edge_enhance": False,
        "bilateral_filter": True,
        "denoise": True,
        "adaptive_contrast": True,
        "multiscale": False,
    }

    # ---------------------------------------------------------------
    # Object detection
    # ---------------------------------------------------------------
    DETECTION_MODEL = "yolov8n"  # ultralytics nano model, downloaded on first use
    DETECTION_CONF_THRESHOLD = 0.25
    DETECTION_CLASSES = [
        "road", "building", "car", "vegetation", "water", "ship", "airport", "bridge"
    ]

    # ---------------------------------------------------------------
    # Flask
    # ---------------------------------------------------------------
    SECRET_KEY = os.environ.get("IRIS_SECRET_KEY", "iris-dev-secret-change-in-prod")
    JSON_SORT_KEYS = False


for _d in (Config.UPLOAD_DIR, Config.OUTPUT_DIR, Config.WEIGHTS_DIR, Config.LOG_DIR):
    os.makedirs(_d, exist_ok=True)
