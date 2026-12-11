"""
IRIS Training - training/dataset.py

Real PyTorch Dataset classes for IR -> RGB colorization training.

Expected directory layout (works directly with FLIR ADAS, KAIST Multispectral,
LLVIP after running datasets/prepare_dataset.py to normalize them into this
common layout):

    data_root/
        train/
            ir/      0001.png, 0002.png, ...
            rgb/     0001.png, 0002.png, ...   (same filenames = paired)
        val/
            ir/...
            rgb/...

For datasets that are inherently unpaired (used by CycleGAN), use
UnpairedIRRGBDataset instead, which does NOT assume matching filenames.

Both datasets:
  - load IR as single-channel grayscale, normalized to [-1, 1]
  - load RGB, convert to LAB, return L (as the IR proxy at train time we
    actually use the dataset's own IR file, not RGB's L, to mirror real
    inference conditions) and target a*b* channels normalized to [-1, 1]
  - apply real data augmentation (random crop, flip, rotation) via
    albumentations if installed, otherwise a torchvision-only fallback
"""

from __future__ import annotations
import os
import glob
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import albumentations as A
    _HAS_ALBUMENTATIONS = True
except Exception:
    _HAS_ALBUMENTATIONS = False


IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")


def _list_images(folder: str):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def _build_augmentation(crop_size: int, train: bool):
    if _HAS_ALBUMENTATIONS:
        if train:
            return A.Compose([
                A.RandomCrop(crop_size, crop_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.3),
                A.RandomBrightnessContrast(p=0.2, brightness_limit=0.1, contrast_limit=0.1),
            ], additional_targets={"rgb": "image"})
        return A.Compose([
            A.CenterCrop(crop_size, crop_size),
        ], additional_targets={"rgb": "image"})
    return None  # fallback path used in __getitem__ when albumentations is absent


def _fallback_crop_flip(ir: np.ndarray, rgb: np.ndarray, crop_size: int, train: bool):
    h, w = ir.shape[:2]
    ch, cw = min(crop_size, h), min(crop_size, w)
    if train:
        top = random.randint(0, h - ch)
        left = random.randint(0, w - cw)
    else:
        top, left = (h - ch) // 2, (w - cw) // 2
    ir_c = ir[top:top + ch, left:left + cw]
    rgb_c = rgb[top:top + ch, left:left + cw]
    if train and random.random() < 0.5:
        ir_c = np.fliplr(ir_c).copy()
        rgb_c = np.fliplr(rgb_c).copy()
    return ir_c, rgb_c


class PairedIRRGBDataset(Dataset):
    """
    Paired dataset: data_root/<split>/ir/<name> <-> data_root/<split>/rgb/<name>
    Use for U-Net, Pix2Pix, and Conditional GAN (supervised) training.
    """

    def __init__(self, data_root: str, split: str = "train", crop_size: int = 256):
        self.ir_dir = os.path.join(data_root, split, "ir")
        self.rgb_dir = os.path.join(data_root, split, "rgb")
        self.train = split == "train"
        self.crop_size = crop_size

        if not os.path.isdir(self.ir_dir) or not os.path.isdir(self.rgb_dir):
            raise FileNotFoundError(
                f"Expected '{self.ir_dir}' and '{self.rgb_dir}' to exist. "
                f"Run datasets/prepare_dataset.py first to build this layout."
            )

        ir_files = {os.path.basename(p): p for p in _list_images(self.ir_dir)}
        rgb_files = {os.path.basename(p): p for p in _list_images(self.rgb_dir)}
        common = sorted(set(ir_files) & set(rgb_files))
        if not common:
            raise ValueError(
                f"No matching IR/RGB filename pairs found in {self.ir_dir} / {self.rgb_dir}"
            )
        self.pairs = [(ir_files[n], rgb_files[n]) for n in common]
        self.aug = _build_augmentation(crop_size, self.train)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ir_path, rgb_path = self.pairs[idx]
        ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        # resize so crop_size always fits, then crop/augment
        h, w = ir.shape
        scale = self.crop_size / min(h, w)
        if scale > 1.0:
            ir = cv2.resize(ir, (int(w * scale) + 1, int(h * scale) + 1))
            rgb = cv2.resize(rgb, (ir.shape[1], ir.shape[0]))

        if self.aug is not None:
            augmented = self.aug(image=ir, rgb=rgb)
            ir, rgb = augmented["image"], augmented["rgb"]
        else:
            ir, rgb = _fallback_crop_flip(ir, rgb, self.crop_size, self.train)

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_target, a, b = cv2.split(lab)  # we discard l_target; IR itself is the conditioning input

        ir_t = torch.from_numpy(ir.astype(np.float32) / 255.0 * 2 - 1).unsqueeze(0)
        ab_t = torch.from_numpy(
            np.stack([a, b]).astype(np.float32) / 255.0 * 2 - 1
        )
        return {"ir": ir_t, "ab": ab_t, "path": ir_path}


class UnpairedIRRGBDataset(Dataset):
    """
    Unpaired dataset for CycleGAN: data_root/<split>/ir/* and data_root/<split>/rgb/*
    with no filename correspondence assumed. Each __getitem__ randomly pairs
    one IR sample with one RGB sample.
    """

    def __init__(self, data_root: str, split: str = "train", crop_size: int = 256):
        self.ir_dir = os.path.join(data_root, split, "ir")
        self.rgb_dir = os.path.join(data_root, split, "rgb")
        self.train = split == "train"
        self.crop_size = crop_size

        self.ir_files = _list_images(self.ir_dir)
        self.rgb_files = _list_images(self.rgb_dir)
        if not self.ir_files or not self.rgb_files:
            raise FileNotFoundError(f"No images found under {self.ir_dir} or {self.rgb_dir}")

    def __len__(self):
        return max(len(self.ir_files), len(self.rgb_files))

    def __getitem__(self, idx):
        ir_path = self.ir_files[idx % len(self.ir_files)]
        rgb_path = random.choice(self.rgb_files)

        ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        ir = cv2.resize(ir, (self.crop_size, self.crop_size))
        rgb = cv2.resize(rgb, (self.crop_size, self.crop_size))

        if self.train and random.random() < 0.5:
            ir = np.fliplr(ir).copy()
            rgb = np.fliplr(rgb).copy()

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        _, a, b = cv2.split(lab)

        ir_t = torch.from_numpy(ir.astype(np.float32) / 255.0 * 2 - 1).unsqueeze(0)
        ab_t = torch.from_numpy(np.stack([a, b]).astype(np.float32) / 255.0 * 2 - 1)
        return {"ir": ir_t, "ab": ab_t, "ir_path": ir_path, "rgb_path": rgb_path}


def build_dataloaders(data_root: str, batch_size: int = 16, crop_size: int = 256,
                       num_workers: int = 4, paired: bool = True):
    from torch.utils.data import DataLoader

    cls = PairedIRRGBDataset if paired else UnpairedIRRGBDataset
    train_ds = cls(data_root, split="train", crop_size=crop_size)
    val_ds = cls(data_root, split="val", crop_size=crop_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader
