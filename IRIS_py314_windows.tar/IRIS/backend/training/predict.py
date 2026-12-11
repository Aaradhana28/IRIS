"""
IRIS Training - training/predict.py

CLI inference tool for trained checkpoints. Deliberately reuses the exact
same enhancement/colorization/detection/metrics code paths as the production
Flask API (app/core/*) instead of re-implementing inference logic, so a
result you get from this script is guaranteed identical to what the web app
would produce for the same input + settings - no drift between "demo code"
and "real product code".

Usage:
    # single image
    python training/predict.py --input sample_ir.png --model unet --output_dir ./predictions

    # whole folder, with enhancement + detection + metrics report
    python training/predict.py --input ./test_images/ --model deoldify \
        --enhance --detect --evaluate --output_dir ./predictions
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
import glob

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import Config
from app.core import enhancement, colorizer, detection, metrics as quality_metrics
from app.utils.logger import get_logger

logger = get_logger(__name__)

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def list_inputs(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(path, f"*{ext}")))
    return sorted(files)


def make_side_by_side(ir_gray: np.ndarray, enhanced_gray: np.ndarray | None,
                       rgb: np.ndarray) -> np.ndarray:
    ir_bgr = cv2.cvtColor(ir_gray, cv2.COLOR_GRAY2BGR)
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    panels = [ir_bgr]
    if enhanced_gray is not None:
        panels.append(cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR))
    panels.append(rgb_bgr)
    h = min(p.shape[0] for p in panels)
    panels = [cv2.resize(p, (int(p.shape[1] * h / p.shape[0]), h)) for p in panels]
    return np.hstack(panels)


def process_one(path: str, model_key: str, do_enhance: bool, enhance_opts: dict,
                 do_detect: bool, do_evaluate: bool, output_dir: str, save_comparison: bool):
    name = os.path.splitext(os.path.basename(path))[0]
    original = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if original is None:
        logger.error(f"Could not read image: {path}")
        return None

    t0 = time.time()
    source = original
    enhanced = None
    if do_enhance:
        pipeline = enhancement.EnhancementPipeline(enhance_opts)
        enhanced = pipeline.run(original)
        source = enhanced

    rgb, confidence = colorizer.colorize(source, model_key)
    elapsed = time.time() - t0

    result = {
        "input": path,
        "model": model_key,
        "confidence_score": confidence,
        "processing_time_sec": round(elapsed, 4),
    }

    cv2.imwrite(os.path.join(output_dir, f"{name}_colorized.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if enhanced is not None:
        cv2.imwrite(os.path.join(output_dir, f"{name}_enhanced.png"), enhanced)

    if save_comparison:
        comparison = make_side_by_side(original, enhanced, rgb)
        cv2.imwrite(os.path.join(output_dir, f"{name}_comparison.png"), comparison)

    if do_detect:
        dets = detection.detect_objects(source, rgb)
        result["detections"] = dets
        result["num_detections"] = len(dets)

    if do_evaluate:
        result["metrics"] = quality_metrics.full_report(original, source, rgb)

    logger.info(f"Processed {path} -> confidence={confidence}, time={elapsed:.3f}s")
    return result


def main():
    p = argparse.ArgumentParser(description="IRIS standalone prediction CLI")
    p.add_argument("--input", required=True, help="Image file or directory of images")
    p.add_argument("--model", default=Config.DEFAULT_MODEL, choices=list(Config.AVAILABLE_MODELS.keys()))
    p.add_argument("--enhance", action="store_true", help="Run the enhancement pipeline before colorizing")
    p.add_argument("--detect", action="store_true", help="Run object detection on the result")
    p.add_argument("--evaluate", action="store_true", help="Compute the full quality metrics report")
    p.add_argument("--no_comparison", action="store_true", help="Skip saving the side-by-side comparison image")
    p.add_argument("--output_dir", default="./predictions")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    inputs = list_inputs(args.input)
    if not inputs:
        raise SystemExit(f"No images found at: {args.input}")

    print(f"Running inference on {len(inputs)} image(s) with model='{args.model}' "
          f"(enhance={args.enhance}, detect={args.detect}, evaluate={args.evaluate})")

    results = []
    for path in inputs:
        r = process_one(
            path, args.model, args.enhance, Config.ENHANCEMENT_DEFAULTS,
            args.detect, args.evaluate, args.output_dir, not args.no_comparison,
        )
        if r:
            results.append(r)

    summary_path = os.path.join(args.output_dir, "predictions_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    avg_conf = round(float(np.mean([r["confidence_score"] for r in results])), 3) if results else 0.0
    print(f"\nDone. {len(results)}/{len(inputs)} images processed. Mean confidence: {avg_conf}")
    print(f"Outputs + summary written to: {args.output_dir}")


if __name__ == "__main__":
    main()
