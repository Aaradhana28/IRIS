"""
IRIS Training - training/validation.py

Standalone, comprehensive validation of a trained checkpoint against a
held-out val set. Distinct from the per-epoch validation loss printed by
train.py: this computes the same real, perceptually-meaningful metrics the
production API reports (PSNR/SSIM/MSE/entropy/sharpness) on the ACTUAL
reconstructed RGB image (via OpenCV's exact LAB->RGB, not the differentiable
approximation used inside the training loop), plus inference timing and a
qualitative sample grid you can eyeball.

Usage:
    python training/validation.py --model unet --checkpoint weights/unet_colorize.pth \
        --data_root ./datasets/processed --num_samples 8

Outputs:
    <output_dir>/validation_report.json   - aggregate + per-sample metrics
    <output_dir>/sample_grid.png          - IR | Predicted RGB | Ground Truth RGB
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.dataset import PairedIRRGBDataset
from app.models.unet import build_unet
from app.models.gan import build_generator
from app.core import metrics as quality_metrics
from app.utils.logger import get_logger

logger = get_logger(__name__)


def load_model_for_eval(model_key: str, checkpoint: str, device: str):
    if model_key == "unet":
        return build_unet(checkpoint, device=device)
    elif model_key in ("pix2pix", "cyclegan", "cgan"):
        return build_generator(checkpoint, device=device)
    raise ValueError(f"Unknown model '{model_key}'")


def ab_tensor_to_rgb(ir_gray_u8: np.ndarray, ab_tensor: torch.Tensor) -> np.ndarray:
    """Exact (non-differentiable) LAB->RGB reconstruction via OpenCV, matching
    what app/core/colorizer.py produces in production - so validation numbers
    reflect what users actually see, not the training-time approximation."""
    ab = ab_tensor.detach().cpu().numpy()
    a = ((ab[0] + 1) / 2 * 255).astype(np.uint8)
    b = ((ab[1] + 1) / 2 * 255).astype(np.uint8)
    lab = cv2.merge([ir_gray_u8, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gpu_memory_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)


def build_sample_grid(samples: list[dict], max_samples: int = 8) -> np.ndarray:
    """Stacks [IR | Predicted | Ground Truth] rows into one PNG for quick eyeballing."""
    rows = []
    for s in samples[:max_samples]:
        ir_bgr = cv2.cvtColor(s["ir"], cv2.COLOR_GRAY2BGR)
        pred_bgr = cv2.cvtColor(s["pred_rgb"], cv2.COLOR_RGB2BGR)
        gt_bgr = cv2.cvtColor(s["gt_rgb"], cv2.COLOR_RGB2BGR)
        row = np.hstack([ir_bgr, pred_bgr, gt_bgr])
        rows.append(row)
    return np.vstack(rows) if rows else np.zeros((10, 10, 3), dtype=np.uint8)


def run_validation(model_key: str, checkpoint: str, data_root: str, crop_size: int,
                    num_samples: int, output_dir: str, device: str):
    os.makedirs(output_dir, exist_ok=True)
    model = load_model_for_eval(model_key, checkpoint, device)

    dataset = PairedIRRGBDataset(data_root, split="val", crop_size=crop_size)
    logger.info(f"Validating '{model_key}' on {len(dataset)} val samples")

    per_sample = []
    grid_samples = []
    inference_times = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            ir_t = item["ir"].unsqueeze(0).to(device)
            ab_t = item["ab"]

            t0 = time.time()
            pred_ab = model(ir_t)
            elapsed = time.time() - t0
            inference_times.append(elapsed)

            ir_u8 = ((item["ir"].squeeze(0).numpy() + 1) / 2 * 255).astype(np.uint8)
            pred_rgb = ab_tensor_to_rgb(ir_u8, pred_ab.squeeze(0))
            gt_rgb = ab_tensor_to_rgb(ir_u8, ab_t)

            sample_metrics = {
                "index": i,
                "psnr": quality_metrics.compute_psnr(gt_rgb, pred_rgb),
                "ssim": quality_metrics.compute_ssim(gt_rgb, pred_rgb),
                "mse": quality_metrics.compute_mse(gt_rgb, pred_rgb),
                "sharpness_pred": quality_metrics.compute_sharpness(pred_rgb),
                "entropy_pred": quality_metrics.compute_entropy(pred_rgb),
                "inference_time_sec": round(elapsed, 4),
            }
            per_sample.append(sample_metrics)

            if len(grid_samples) < num_samples:
                grid_samples.append({"ir": ir_u8, "pred_rgb": pred_rgb, "gt_rgb": gt_rgb})

    def _avg(key):
        vals = [s[key] for s in per_sample if s[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    report = {
        "model": model_key,
        "checkpoint": checkpoint,
        "num_val_samples": len(dataset),
        "device": device,
        "aggregate": {
            "mean_psnr": _avg("psnr"),
            "mean_ssim": _avg("ssim"),
            "mean_mse": _avg("mse"),
            "mean_sharpness": _avg("sharpness_pred"),
            "mean_entropy": _avg("entropy_pred"),
            "mean_inference_time_sec": round(float(np.mean(inference_times)), 4),
            "fps": round(1.0 / max(np.mean(inference_times), 1e-6), 2),
            "peak_gpu_memory_mb": gpu_memory_mb(),
        },
        "per_sample": per_sample,
    }

    report_path = os.path.join(output_dir, "validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    grid = build_sample_grid(grid_samples, num_samples)
    grid_path = os.path.join(output_dir, "sample_grid.png")
    cv2.imwrite(grid_path, grid)

    logger.info(f"Validation complete. PSNR={report['aggregate']['mean_psnr']} "
                f"SSIM={report['aggregate']['mean_ssim']} FPS={report['aggregate']['fps']}")
    print(json.dumps(report["aggregate"], indent=2))
    print(f"Full report: {report_path}")
    print(f"Sample grid (IR | Predicted | Ground Truth): {grid_path}")
    return report


def main():
    p = argparse.ArgumentParser(description="Validate a trained IRIS colorization checkpoint")
    p.add_argument("--model", choices=["unet", "pix2pix", "cyclegan", "cgan"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", default="./datasets/processed")
    p.add_argument("--crop_size", type=int, default=256)
    p.add_argument("--num_samples", type=int, default=8, help="How many qualitative samples to grid")
    p.add_argument("--output_dir", default="./training/validation_results")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    run_validation(args.model, args.checkpoint, args.data_root, args.crop_size,
                   args.num_samples, args.output_dir, device)


if __name__ == "__main__":
    main()
