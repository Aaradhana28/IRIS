"""
IRIS - datasets/prepare_dataset.py

Converts raw downloaded datasets into the single common layout that
training/dataset.py expects:

    output_dir/
        train/
            ir/    0000.png, 0001.png, ...
            rgb/   0000.png, 0001.png, ...   (same filename = paired)
        val/
            ir/...
            rgb/...

Usage:
    python datasets/prepare_dataset.py --dataset flir     --source /path/to/FLIR_ADAS     --output ./datasets/processed
    python datasets/prepare_dataset.py --dataset kaist    --source /path/to/kaist-rgbt    --output ./datasets/processed
    python datasets/prepare_dataset.py --dataset llvip    --source /path/to/LLVIP         --output ./datasets/processed
    python datasets/prepare_dataset.py --dataset spacenet --source /path/to/SpaceNet      --output ./datasets/processed
    python datasets/prepare_dataset.py --dataset eurosat  --source /path/to/EuroSAT       --output ./datasets/processed
    python datasets/prepare_dataset.py --dataset xview    --source /path/to/xView         --output ./datasets/processed

------------------------------------------------------------------------------
WHERE TO GET EACH DATASET (download requires accepting each provider's own
license/terms - none of these can be auto-downloaded without an account, so
this script intentionally only handles CONVERSION, not fetching):

  FLIR ADAS      https://www.flir.com/oem/adas/adas-dataset-form/   (free registration)
  KAIST Multispectral Pedestrian
                 https://soonminhwang.github.io/rgbt-ped-detection/  (free)
  LLVIP          https://bupt-ai-cz.github.io/LLVIP/                (free)
  SpaceNet       https://spacenet.ai/datasets/  - public AWS S3 buckets, e.g.
                 `aws s3 cp s3://spacenet-dataset/spacenet/SN1_buildings/ . --no-sign-request --recursive`
  EuroSAT        https://github.com/phelber/EuroSAT  (direct zip download, no login)
  xView          http://xviewdataset.org/  (free registration)
------------------------------------------------------------------------------

IMPORTANT HONESTY NOTE ON "IR":
  FLIR / KAIST / LLVIP contain REAL thermal/LWIR sensor images - the "ir"
  folder for these is genuine sensor data.
  SpaceNet / EuroSAT / xView are RGB (or multispectral) satellite datasets
  with NO thermal sensor at all. For these, this script derives a SYNTHETIC
  IR-PROXY channel:
    - EuroSAT: uses the real Sentinel-2 Band 8 (NIR) when the source provides
      the raw .tif multispectral stack - this is real near-infrared sensor
      data, just not thermal LWIR.
    - SpaceNet / xView: no NIR/thermal band is available in the standard RGB
      product, so a luminance-weighted grayscale proxy is generated and
      clearly tagged. Training on this proxy teaches the network IR-style
      structure/contrast cues, not true thermal radiometry - useful for
      pretraining or augmentation, not as a thermal ground truth.
  Every converted sample's provenance is recorded in `output_dir/manifest.csv`
  so you always know which images are real sensor IR vs. synthetic proxy.
"""

from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import random
import shutil
from typing import List, Tuple

import cv2
import numpy as np

random.seed(42)

IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def list_images(folder: str) -> List[str]:
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return sorted(files)


def ensure_dirs(output_dir: str):
    for split in ("train", "val"):
        for kind in ("ir", "rgb"):
            os.makedirs(os.path.join(output_dir, split, kind), exist_ok=True)


def split_indices(n: int, val_ratio: float) -> Tuple[List[int], List[int]]:
    idx = list(range(n))
    random.shuffle(idx)
    n_val = max(1, int(n * val_ratio)) if n > 1 else 0
    return idx[n_val:], idx[:n_val]


def save_pair(out_dir: str, split: str, name: str, ir_img: np.ndarray, rgb_img: np.ndarray,
              img_size: int):
    ir_resized = cv2.resize(ir_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    rgb_resized = cv2.resize(rgb_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out_dir, split, "ir", f"{name}.png"), ir_resized)
    cv2.imwrite(os.path.join(out_dir, split, "rgb", f"{name}.png"),
                cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2BGR) if rgb_resized.ndim == 3 else rgb_resized)


class Manifest:
    """Tracks provenance of every converted sample (real IR vs synthetic proxy)."""

    def __init__(self, output_dir: str):
        self.path = os.path.join(output_dir, "manifest.csv")
        self.rows = []

    def add(self, name: str, split: str, dataset: str, ir_type: str,
            source_ir: str, source_rgb: str):
        self.rows.append({
            "name": name, "split": split, "dataset": dataset, "ir_type": ir_type,
            "source_ir": source_ir, "source_rgb": source_rgb,
        })

    def write(self):
        if not self.rows:
            return
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerows(self.rows)


# ---------------------------------------------------------------------------
# FLIR ADAS  (real thermal + co-located RGB; index-matched, not pixel-aligned)
# ---------------------------------------------------------------------------

def prepare_flir(source: str, output: str, img_size: int, val_ratio: float, limit: int | None):
    """
    Expected raw layout (FLIR ADAS v1/v2):
        source/{train,val}/thermal_8_bit/*.jpeg
        source/{train,val}/RGB/*.jpg
    FLIR's thermal and RGB images are co-located captures but NOT pixel-
    aligned (different FOV/resolution) - we index-match by sorted filename
    order within each split, which is the standard approach used in FLIR
    colorization literature.
    """
    manifest = Manifest(output)
    ensure_dirs(output)
    count = 0

    for raw_split, out_split in (("train", "train"), ("val", "val")):
        thermal_dir = os.path.join(source, raw_split, "thermal_8_bit")
        rgb_dir = os.path.join(source, raw_split, "RGB")
        if not os.path.isdir(thermal_dir) or not os.path.isdir(rgb_dir):
            continue

        thermal_files = list_images(thermal_dir)
        rgb_files = list_images(rgb_dir)
        n = min(len(thermal_files), len(rgb_files))
        if limit:
            n = min(n, limit)

        for i in range(n):
            ir = cv2.imread(thermal_files[i], cv2.IMREAD_GRAYSCALE)
            rgb = cv2.imread(rgb_files[i], cv2.IMREAD_COLOR)
            if ir is None or rgb is None:
                continue
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            name = f"flir_{raw_split}_{i:05d}"
            save_pair(output, out_split, name, ir, rgb, img_size)
            manifest.add(name, out_split, "flir", "real_thermal", thermal_files[i], rgb_files[i])
            count += 1

    manifest.write()
    return count


# ---------------------------------------------------------------------------
# KAIST Multispectral Pedestrian  (real LWIR, filename-paired)
# ---------------------------------------------------------------------------

def prepare_kaist(source: str, output: str, img_size: int, val_ratio: float, limit: int | None):
    """
    Expected raw layout (kaist-rgbt):
        source/setXX/VYYY/lwir/I*.jpg
        source/setXX/VYYY/visible/I*.jpg
    Pairs are matched by identical filename within each set/V folder.
    """
    manifest = Manifest(output)
    ensure_dirs(output)

    pairs = []
    for lwir_dir in glob.glob(os.path.join(source, "set*", "V*", "lwir")):
        vis_dir = lwir_dir.replace("lwir", "visible")
        if not os.path.isdir(vis_dir):
            continue
        lwir_files = {os.path.basename(p): p for p in list_images(lwir_dir)}
        vis_files = {os.path.basename(p): p for p in list_images(vis_dir)}
        common = sorted(set(lwir_files) & set(vis_files))
        for fname in common:
            pairs.append((lwir_files[fname], vis_files[fname]))

    if limit:
        pairs = pairs[:limit]

    train_idx, val_idx = split_indices(len(pairs), val_ratio)
    count = 0
    for split_name, indices in (("train", train_idx), ("val", val_idx)):
        for i in indices:
            ir_path, rgb_path = pairs[i]
            ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
            rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
            if ir is None or rgb is None:
                continue
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            name = f"kaist_{i:05d}"
            save_pair(output, split_name, name, ir, rgb, img_size)
            manifest.add(name, split_name, "kaist", "real_lwir", ir_path, rgb_path)
            count += 1

    manifest.write()
    return count


# ---------------------------------------------------------------------------
# LLVIP  (real thermal, paired infrared/ visible/ dirs with matching filenames)
# ---------------------------------------------------------------------------

def prepare_llvip(source: str, output: str, img_size: int, val_ratio: float, limit: int | None):
    """
    Expected raw layout (LLVIP release):
        source/infrared/train/*.jpg   source/visible/train/*.jpg
        source/infrared/test/*.jpg    source/visible/test/*.jpg
    LLVIP ships its own train/test split, which we map: train->train, test->val.
    """
    manifest = Manifest(output)
    ensure_dirs(output)
    count = 0

    for raw_split, out_split in (("train", "train"), ("test", "val")):
        ir_dir = os.path.join(source, "infrared", raw_split)
        vis_dir = os.path.join(source, "visible", raw_split)
        if not os.path.isdir(ir_dir) or not os.path.isdir(vis_dir):
            continue

        ir_files = {os.path.basename(p): p for p in list_images(ir_dir)}
        vis_files = {os.path.basename(p): p for p in list_images(vis_dir)}
        common = sorted(set(ir_files) & set(vis_files))
        if limit:
            common = common[:limit]

        for fname in common:
            ir = cv2.imread(ir_files[fname], cv2.IMREAD_GRAYSCALE)
            rgb = cv2.imread(vis_files[fname], cv2.IMREAD_COLOR)
            if ir is None or rgb is None:
                continue
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            name = f"llvip_{out_split}_{os.path.splitext(fname)[0]}"
            save_pair(output, out_split, name, ir, rgb, img_size)
            manifest.add(name, out_split, "llvip", "real_thermal", ir_files[fname], vis_files[fname])
            count += 1

    manifest.write()
    return count


# ---------------------------------------------------------------------------
# Synthetic IR-proxy generator, shared by SpaceNet / xView (no real IR band)
# ---------------------------------------------------------------------------

def synthetic_ir_proxy(rgb: np.ndarray) -> np.ndarray:
    """
    Thermal sensors respond differently than human-perceived luminance -
    vegetation/water/asphalt have characteristically different apparent
    'heat' contrast at night. We approximate this with a weighted-channel
    transform (more weight on red/NIR-correlated band, suppressed blue,
    which is closer to how vegetation/water/asphalt separate thermally)
    rather than plain grayscale, then apply a mild contrast curve typical
    of 8-bit thermal sensor output. This is a clearly-labeled PROXY, not
    real sensor data - see manifest.csv `ir_type=synthetic_proxy`.
    """
    r, g, b = cv2.split(rgb.astype(np.float32))
    proxy = 0.55 * r + 0.35 * g + 0.10 * b
    proxy = np.clip(proxy, 0, 255)
    proxy = cv2.normalize(proxy, None, 0, 255, cv2.NORM_MINMAX)
    proxy = np.clip(proxy, 0, 255)
    gamma = 0.85
    proxy = ((proxy / 255.0) ** gamma) * 255
    return proxy.astype(np.uint8)


# ---------------------------------------------------------------------------
# SpaceNet  (RGB satellite imagery, no thermal band -> synthetic proxy)
# ---------------------------------------------------------------------------

def prepare_spacenet(source: str, output: str, img_size: int, val_ratio: float, limit: int | None):
    """
    Expected raw layout (any SpaceNet AOI export):
        source/**/*.tif  or  source/**/*.png / *.jpg   (RGB or 8-band MUL imagery)
    We take any 3-band-readable image as the RGB target and derive a
    synthetic IR proxy (see synthetic_ir_proxy) since SpaceNet's standard
    RGB-PS product has no thermal channel.
    """
    manifest = Manifest(output)
    ensure_dirs(output)

    files = list_images(source)
    if limit:
        files = files[:limit]
    train_idx, val_idx = split_indices(len(files), val_ratio)

    count = 0
    for split_name, indices in (("train", train_idx), ("val", val_idx)):
        for i in indices:
            path = files[i]
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ir_proxy = synthetic_ir_proxy(rgb)
            name = f"spacenet_{i:05d}"
            save_pair(output, split_name, name, ir_proxy, rgb, img_size)
            manifest.add(name, split_name, "spacenet", "synthetic_proxy", "derived_from_rgb", path)
            count += 1

    manifest.write()
    return count


# ---------------------------------------------------------------------------
# EuroSAT  (Sentinel-2: real NIR band 8 if multispectral .tif provided,
#           else falls back to synthetic proxy from the RGB jpg release)
# ---------------------------------------------------------------------------

def prepare_eurosat(source: str, output: str, img_size: int, val_ratio: float, limit: int | None):
    """
    EuroSAT has two public releases:
      - EuroSATallBands (.tif, 13 Sentinel-2 bands incl. real NIR = band 8)
      - EuroSAT RGB-only (.jpg, no NIR band)
    This handler auto-detects which one `source` points to.
    """
    manifest = Manifest(output)
    ensure_dirs(output)

    tif_files = list_images(source) if source.lower().endswith((".tif", ".tiff")) else glob.glob(
        os.path.join(source, "**", "*.tif"), recursive=True
    )
    use_real_nir = len(tif_files) > 0
    files = tif_files if use_real_nir else list_images(source)

    if limit:
        files = files[:limit]
    train_idx, val_idx = split_indices(len(files), val_ratio)

    count = 0
    for split_name, indices in (("train", train_idx), ("val", val_idx)):
        for i in indices:
            path = files[i]
            if use_real_nir:
                # Sentinel-2 band order in EuroSATallBands .tif stacks: B1..B12 (no B10)
                # Band 8 (NIR, index 7 zero-based) is the real near-infrared channel.
                stack = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if stack is None or stack.ndim < 3 or stack.shape[2] < 8:
                    continue
                nir = stack[:, :, 7]
                ir = cv2.normalize(nir.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                # true-color RGB from bands 4,3,2 (B04=R, B03=G, B02=B), 1-indexed -> idx 3,2,1
                rgb_stack = stack[:, :, [3, 2, 1]].astype(np.float32)
                rgb = cv2.normalize(rgb_stack, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                ir_type = "real_nir_sentinel2"
            else:
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ir = synthetic_ir_proxy(rgb)
                ir_type = "synthetic_proxy"

            name = f"eurosat_{i:05d}"
            save_pair(output, split_name, name, ir, rgb, img_size)
            manifest.add(name, split_name, "eurosat", ir_type, path, path)
            count += 1

    manifest.write()
    return count


# ---------------------------------------------------------------------------
# xView  (RGB satellite imagery, no thermal band -> synthetic proxy)
# ---------------------------------------------------------------------------

def prepare_xview(source: str, output: str, img_size: int, val_ratio: float, limit: int | None):
    """
    Expected raw layout: source/**/*.tif or *.png (large GeoTIFF satellite
    scenes). Same synthetic-proxy treatment as SpaceNet since xView ships
    RGB-only imagery.
    Large xView scenes are tiled into img_size chunks rather than resized,
    to avoid destroying the fine detail object detection relies on.
    """
    manifest = Manifest(output)
    ensure_dirs(output)

    files = list_images(source)
    tiles = []
    for path in files:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        for y in range(0, h - img_size + 1, img_size):
            for x in range(0, w - img_size + 1, img_size):
                tiles.append((path, x, y))
        if limit and len(tiles) >= limit:
            break

    if limit:
        tiles = tiles[:limit]
    train_idx, val_idx = split_indices(len(tiles), val_ratio)

    # cache loaded images to avoid re-reading large GeoTIFFs per tile
    cache = {}
    count = 0
    for split_name, indices in (("train", train_idx), ("val", val_idx)):
        for i in indices:
            path, x, y = tiles[i]
            if path not in cache:
                cache[path] = cv2.imread(path, cv2.IMREAD_COLOR)
            img = cache[path]
            crop = img[y:y + img_size, x:x + img_size]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            ir_proxy = synthetic_ir_proxy(rgb)
            name = f"xview_{i:05d}"
            save_pair(output, split_name, name, ir_proxy, rgb, img_size)
            manifest.add(name, split_name, "xview", "synthetic_proxy",
                         f"{path}@{x},{y}", f"{path}@{x},{y}")
            count += 1
    cache.clear()

    manifest.write()
    return count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

HANDLERS = {
    "flir": prepare_flir,
    "kaist": prepare_kaist,
    "llvip": prepare_llvip,
    "spacenet": prepare_spacenet,
    "eurosat": prepare_eurosat,
    "xview": prepare_xview,
}


def main():
    p = argparse.ArgumentParser(description="Convert raw IR/satellite datasets into IRIS's common train/val/ir/rgb layout")
    p.add_argument("--dataset", required=True, choices=list(HANDLERS.keys()))
    p.add_argument("--source", required=True, help="Path to the raw downloaded dataset")
    p.add_argument("--output", default="./datasets/processed", help="Output root (matches training/dataset.py)")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--val_split", type=float, default=0.15,
                    help="Used only for datasets without a built-in split (kaist/spacenet/eurosat/xview)")
    p.add_argument("--limit", type=int, default=None, help="Cap number of samples (useful for a quick test run)")
    args = p.parse_args()

    if not os.path.isdir(args.source):
        raise SystemExit(f"Source directory not found: {args.source}")

    handler = HANDLERS[args.dataset]
    print(f"Converting '{args.dataset}' from {args.source} -> {args.output} (img_size={args.img_size})")
    count = handler(args.source, args.output, args.img_size, args.val_split, args.limit)
    print(f"Done. Converted {count} pairs. See {os.path.join(args.output, 'manifest.csv')} for provenance.")


if __name__ == "__main__":
    main()
