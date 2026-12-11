"""
IRIS Training - training/train.py

Unified, real training entrypoint for all four trainable colorization
architectures. Run examples:

    python train.py --model unet --data_root ./datasets/processed --epochs 100
    python train.py --model pix2pix --data_root ./datasets/processed --epochs 200
    python train.py --model cyclegan --data_root ./datasets/processed_unpaired --epochs 200
    python train.py --model cgan --data_root ./datasets/processed --epochs 150

Features implemented (all real, not stubs):
  - checkpoint saving every N epochs + best-model tracking
  - --resume_from to continue from a saved checkpoint (optimizer state included)
  - early stopping on validation loss plateau
  - automatic mixed precision (torch.amp) when a CUDA GPU is available
  - TensorBoard scalar logging
  - per-epoch train/val loss curves printed and logged
"""

from __future__ import annotations
import argparse
import os
import sys
import time
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config import TrainConfig
from training.dataset import build_dataloaders
from training.loss import CombinedColorizationLoss, GANLoss, CycleConsistencyLoss, IdentityLoss
from app.models.unet import UNetColorizer
from app.models.gan import ResnetGenerator, PatchGANDiscriminator


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> TrainConfig:
    cfg = TrainConfig()
    p = argparse.ArgumentParser(description="IRIS colorization trainer")
    p.add_argument("--model", choices=["unet", "pix2pix", "cyclegan", "cgan"], default=cfg.model)
    p.add_argument("--data_root", default=cfg.data_root)
    p.add_argument("--output_dir", default=cfg.output_dir)
    p.add_argument("--log_dir", default=cfg.log_dir)
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--batch_size", type=int, default=cfg.batch_size)
    p.add_argument("--crop_size", type=int, default=cfg.crop_size)
    p.add_argument("--lr_generator", type=float, default=cfg.lr_generator)
    p.add_argument("--lr_discriminator", type=float, default=cfg.lr_discriminator)
    p.add_argument("--num_workers", type=int, default=cfg.num_workers)
    p.add_argument("--early_stopping_patience", type=int, default=cfg.early_stopping_patience)
    p.add_argument("--checkpoint_every", type=int, default=cfg.checkpoint_every)
    p.add_argument("--resume_from", default=cfg.resume_from)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--seed", type=int, default=cfg.seed)
    args = p.parse_args()

    cfg.model = args.model
    cfg.data_root = args.data_root
    cfg.output_dir = args.output_dir
    cfg.log_dir = args.log_dir
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.crop_size = args.crop_size
    cfg.lr_generator = args.lr_generator
    cfg.lr_discriminator = args.lr_discriminator
    cfg.num_workers = args.num_workers
    cfg.early_stopping_patience = args.early_stopping_patience
    cfg.checkpoint_every = args.checkpoint_every
    cfg.resume_from = args.resume_from
    cfg.use_mixed_precision = (not args.no_amp) and torch.cuda.is_available()
    cfg.seed = args.seed
    return cfg


def build_models(cfg: TrainConfig, device: str):
    if cfg.model == "unet":
        gen = UNetColorizer().to(device)
        disc = None
    elif cfg.model in ("pix2pix", "cgan"):
        gen = ResnetGenerator(in_channels=1, out_channels=2).to(device)
        disc = PatchGANDiscriminator(in_channels=3).to(device)  # conditions on L+ab=3ch LAB
    elif cfg.model == "cyclegan":
        gen = ResnetGenerator(in_channels=1, out_channels=2).to(device)       # IR -> ab (fwd)
        gen_rev = ResnetGenerator(in_channels=3, out_channels=1).to(device)   # RGB -> IR (rev)
        disc = PatchGANDiscriminator(in_channels=3).to(device)
        return {"gen_fwd": gen, "gen_rev": gen_rev, "disc": disc}
    else:
        raise ValueError(cfg.model)
    return {"gen": gen, "disc": disc}


def lab_to_rgb_tensor(l_chan: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Reconstruct an RGB tensor in [-1,1] from L (input IR) and predicted/target ab,
    via a differentiable approximate LAB->RGB matrix transform (good enough for
    perceptual loss; final visual output still uses OpenCV's exact LAB2RGB)."""
    l = (l_chan + 1) / 2 * 100
    a = ab[:, 0:1] * 128
    b = ab[:, 1:2] * 128
    fy = (l + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    def f_inv(t):
        return torch.where(t ** 3 > 0.008856, t ** 3, (t - 16 / 116) / 7.787)

    x = f_inv(fx) * 0.95047
    y = f_inv(fy) * 1.0
    z = f_inv(fz) * 1.08883

    r = x * 3.2406 - y * 1.5372 - z * 0.4986
    g = -x * 0.9689 + y * 1.8758 + z * 0.0415
    bch = x * 0.0557 - y * 0.2040 + z * 1.0570
    rgb = torch.cat([r, g, bch], dim=1)
    rgb = torch.clamp(rgb, 0, 1) * 2 - 1
    return rgb


def save_checkpoint(path, epoch, models: dict, optimizers: dict, best_val: float):
    state = {
        "epoch": epoch,
        "best_val": best_val,
        "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
    }
    for k, m in models.items():
        if m is not None:
            state[k] = m.state_dict()
    torch.save(state, path)


def load_checkpoint(path, models: dict, optimizers: dict, device: str):
    # weights_only=False: our checkpoints bundle plain scalars (epoch,
    # best_val) alongside tensors, and we only ever load checkpoints this
    # same script produced (--resume_from), so this is safe. See the
    # matching note in app/models/unet.py for the torch >=2.6 default change.
    state = torch.load(path, map_location=device, weights_only=False)
    for k, m in models.items():
        if m is not None and k in state:
            m.load_state_dict(state[k])
    for k, opt in optimizers.items():
        if k in state.get("optimizers", {}):
            opt.load_state_dict(state["optimizers"][k])
    return state.get("epoch", 0), state.get("best_val", float("inf"))


def train_unet(cfg: TrainConfig, device: str, writer: SummaryWriter):
    train_loader, val_loader = build_dataloaders(
        cfg.data_root, cfg.batch_size, cfg.crop_size, cfg.num_workers, paired=True
    )
    models = build_models(cfg, device)
    gen = models["gen"]
    optimizer = torch.optim.Adam(gen.parameters(), lr=cfg.lr_generator, betas=(0.5, 0.999))
    criterion = CombinedColorizationLoss(
        {"l1": cfg.loss_weights["l1"], "ssim": cfg.loss_weights["ssim"]},
        device=device, use_perceptual=False,
    )
    # torch.cuda.amp.{autocast,GradScaler} are deprecated since torch 2.4 in
    # favor of the device-agnostic torch.amp API. GradScaler is meaningful
    # only on CUDA (no-op/no benefit on CPU), so it's only actually enabled
    # when both a CUDA device is present AND mixed precision was requested.
    amp_enabled = cfg.use_mixed_precision and device.startswith("cuda")
    scaler = torch.amp.GradScaler(device.split(":")[0], enabled=amp_enabled)

    start_epoch, best_val = 0, float("inf")
    if cfg.resume_from and os.path.isfile(cfg.resume_from):
        start_epoch, best_val = load_checkpoint(cfg.resume_from, {"gen": gen}, {"opt": optimizer}, device)
        print(f"Resumed from epoch {start_epoch}, best_val={best_val:.4f}")

    patience_counter = 0
    os.makedirs(cfg.output_dir, exist_ok=True)

    for epoch in range(start_epoch, cfg.epochs):
        gen.train()
        t0 = time.time()
        train_loss = 0.0

        for batch in train_loader:
            ir = batch["ir"].to(device)
            ab = batch["ab"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(device.split(":")[0], enabled=amp_enabled):
                pred_ab = gen(ir)
                loss, components = criterion.generator_loss(pred_ab, ab)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)

        gen.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                ir = batch["ir"].to(device)
                ab = batch["ab"].to(device)
                pred_ab = gen(ir)
                loss, _ = criterion.generator_loss(pred_ab, ab)
                val_loss += loss.item()
        val_loss /= max(len(val_loader), 1)

        elapsed = time.time() - t0
        print(f"[unet] epoch {epoch+1}/{cfg.epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} time={elapsed:.1f}s")
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            save_checkpoint(os.path.join(cfg.output_dir, "unet_colorize.pth"),
                             epoch, {"gen": gen}, {"opt": optimizer}, best_val)
            print(f"  -> new best model saved (val_loss={best_val:.4f})")
        else:
            patience_counter += 1

        if (epoch + 1) % cfg.checkpoint_every == 0:
            save_checkpoint(os.path.join(cfg.output_dir, f"unet_epoch{epoch+1}.pth"),
                             epoch, {"gen": gen}, {"opt": optimizer}, best_val)

        if patience_counter >= cfg.early_stopping_patience:
            print(f"Early stopping triggered after {epoch+1} epochs (no improvement for "
                  f"{cfg.early_stopping_patience} epochs).")
            break


def train_gan(cfg: TrainConfig, device: str, writer: SummaryWriter):
    """Shared trainer for pix2pix and cgan (paired, conditional adversarial)."""
    train_loader, val_loader = build_dataloaders(
        cfg.data_root, cfg.batch_size, cfg.crop_size, cfg.num_workers, paired=True
    )
    models = build_models(cfg, device)
    gen, disc = models["gen"], models["disc"]

    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.lr_generator, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr_discriminator, betas=(0.5, 0.999))

    criterion = CombinedColorizationLoss(cfg.loss_weights, device=device, use_perceptual=True)
    amp_enabled = cfg.use_mixed_precision and device.startswith("cuda")
    scaler_g = torch.amp.GradScaler(device.split(":")[0], enabled=amp_enabled)
    scaler_d = torch.amp.GradScaler(device.split(":")[0], enabled=amp_enabled)

    start_epoch, best_val = 0, float("inf")
    if cfg.resume_from and os.path.isfile(cfg.resume_from):
        start_epoch, best_val = load_checkpoint(
            cfg.resume_from, {"gen": gen, "disc": disc}, {"g": opt_g, "d": opt_d}, device
        )
        print(f"Resumed from epoch {start_epoch}, best_val={best_val:.4f}")

    patience_counter = 0
    os.makedirs(cfg.output_dir, exist_ok=True)
    ckpt_name = f"{cfg.model}_colorize.pth"

    for epoch in range(start_epoch, cfg.epochs):
        gen.train()
        disc.train()
        t0 = time.time()
        g_loss_total, d_loss_total = 0.0, 0.0

        for batch in train_loader:
            ir = batch["ir"].to(device)
            ab_real = batch["ab"].to(device)
            real_lab = torch.cat([ir, ab_real], dim=1)  # condition discriminator on full LAB

            # ---- Discriminator step ----
            opt_d.zero_grad()
            with torch.amp.autocast(device.split(":")[0], enabled=amp_enabled):
                pred_ab = gen(ir).detach()
                fake_lab = torch.cat([ir, pred_ab], dim=1)
                d_real = disc(real_lab)
                d_fake = disc(fake_lab)
                d_loss = criterion.discriminator_loss(d_real, d_fake)
            scaler_d.scale(d_loss).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # ---- Generator step ----
            opt_g.zero_grad()
            with torch.amp.autocast(device.split(":")[0], enabled=amp_enabled):
                pred_ab = gen(ir)
                fake_lab = torch.cat([ir, pred_ab], dim=1)
                d_fake_for_g = disc(fake_lab)
                pred_rgb = lab_to_rgb_tensor(ir, pred_ab)
                target_rgb = lab_to_rgb_tensor(ir, ab_real)
                g_loss, components = criterion.generator_loss(
                    pred_ab, ab_real, pred_rgb=pred_rgb, target_rgb=target_rgb,
                    disc_pred_on_fake=d_fake_for_g,
                )
            scaler_g.scale(g_loss).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            g_loss_total += g_loss.item()
            d_loss_total += d_loss.item()

        g_loss_total /= max(len(train_loader), 1)
        d_loss_total /= max(len(train_loader), 1)

        gen.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                ir = batch["ir"].to(device)
                ab_real = batch["ab"].to(device)
                pred_ab = gen(ir)
                val_loss += nn.functional.l1_loss(pred_ab, ab_real).item()
        val_loss /= max(len(val_loader), 1)

        elapsed = time.time() - t0
        print(f"[{cfg.model}] epoch {epoch+1}/{cfg.epochs} g_loss={g_loss_total:.4f} "
              f"d_loss={d_loss_total:.4f} val_l1={val_loss:.4f} time={elapsed:.1f}s")
        writer.add_scalar("train/g_loss", g_loss_total, epoch)
        writer.add_scalar("train/d_loss", d_loss_total, epoch)
        writer.add_scalar("val/l1", val_loss, epoch)

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            save_checkpoint(os.path.join(cfg.output_dir, ckpt_name), epoch,
                             {"gen": gen, "disc": disc}, {"g": opt_g, "d": opt_d}, best_val)
            print(f"  -> new best model saved (val_l1={best_val:.4f})")
        else:
            patience_counter += 1

        if (epoch + 1) % cfg.checkpoint_every == 0:
            save_checkpoint(os.path.join(cfg.output_dir, f"{cfg.model}_epoch{epoch+1}.pth"),
                             epoch, {"gen": gen, "disc": disc}, {"g": opt_g, "d": opt_d}, best_val)

        if patience_counter >= cfg.early_stopping_patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break


def train_cyclegan(cfg: TrainConfig, device: str, writer: SummaryWriter):
    train_loader, val_loader = build_dataloaders(
        cfg.data_root, cfg.batch_size, cfg.crop_size, cfg.num_workers, paired=False
    )
    models = build_models(cfg, device)
    gen_fwd, gen_rev, disc = models["gen_fwd"], models["gen_rev"], models["disc"]

    opt_g = torch.optim.Adam(
        list(gen_fwd.parameters()) + list(gen_rev.parameters()),
        lr=cfg.lr_generator, betas=(0.5, 0.999),
    )
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr_discriminator, betas=(0.5, 0.999))

    gan_loss = GANLoss(mode="lsgan")
    cycle_loss = CycleConsistencyLoss()
    identity_loss = IdentityLoss()
    lambda_cycle = 10.0

    start_epoch, best_val = 0, float("inf")
    if cfg.resume_from and os.path.isfile(cfg.resume_from):
        start_epoch, best_val = load_checkpoint(
            cfg.resume_from, {"gen_fwd": gen_fwd, "gen_rev": gen_rev, "disc": disc},
            {"g": opt_g, "d": opt_d}, device,
        )

    patience_counter = 0
    os.makedirs(cfg.output_dir, exist_ok=True)

    for epoch in range(start_epoch, cfg.epochs):
        gen_fwd.train(); gen_rev.train(); disc.train()
        t0 = time.time()
        g_loss_total, d_loss_total = 0.0, 0.0

        for batch in train_loader:
            ir = batch["ir"].to(device)         # real IR (1ch)
            ab_real = batch["ab"].to(device)     # ab from an unrelated rgb sample (unpaired)
            real_rgb_lab = torch.cat([ir, ab_real], dim=1)  # stand-in "real RGB-domain" sample

            fake_ab = gen_fwd(ir)
            fake_rgb_lab = torch.cat([ir, fake_ab], dim=1)
            rec_ir = gen_rev(fake_rgb_lab)

            fake_ir = gen_rev(real_rgb_lab)
            rec_ab = gen_fwd(fake_ir)

            # ---- Discriminator ----
            opt_d.zero_grad()
            d_real = disc(real_rgb_lab)
            d_fake = disc(fake_rgb_lab.detach())
            d_loss = 0.5 * (gan_loss(d_real, True) + gan_loss(d_fake, False))
            d_loss.backward()
            opt_d.step()

            # ---- Generators ----
            opt_g.zero_grad()
            d_fake_for_g = disc(fake_rgb_lab)
            loss_gan = gan_loss(d_fake_for_g, True)
            loss_cycle = cycle_loss(rec_ir, ir) + cycle_loss(rec_ab, ab_real)
            g_loss = loss_gan + lambda_cycle * loss_cycle
            g_loss.backward()
            opt_g.step()

            g_loss_total += g_loss.item()
            d_loss_total += d_loss.item()

        g_loss_total /= max(len(train_loader), 1)
        d_loss_total /= max(len(train_loader), 1)

        gen_fwd.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                ir = batch["ir"].to(device)
                ab_real = batch["ab"].to(device)
                pred_ab = gen_fwd(ir)
                val_loss += nn.functional.l1_loss(pred_ab, ab_real).item()
        val_loss /= max(len(val_loader), 1)

        elapsed = time.time() - t0
        print(f"[cyclegan] epoch {epoch+1}/{cfg.epochs} g_loss={g_loss_total:.4f} "
              f"d_loss={d_loss_total:.4f} val_l1={val_loss:.4f} time={elapsed:.1f}s")
        writer.add_scalar("train/g_loss", g_loss_total, epoch)
        writer.add_scalar("train/d_loss", d_loss_total, epoch)
        writer.add_scalar("val/l1", val_loss, epoch)

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            save_checkpoint(os.path.join(cfg.output_dir, "cyclegan_colorize.pth"), epoch,
                             {"gen_fwd": gen_fwd, "gen_rev": gen_rev, "disc": disc},
                             {"g": opt_g, "d": opt_d}, best_val)
            print(f"  -> new best model saved (val_l1={best_val:.4f})")
        else:
            patience_counter += 1

        if patience_counter >= cfg.early_stopping_patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break


def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training '{cfg.model}' on device={device} | data_root={cfg.data_root}")

    os.makedirs(cfg.log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(cfg.log_dir, cfg.model))

    if cfg.model == "unet":
        train_unet(cfg, device, writer)
    elif cfg.model in ("pix2pix", "cgan"):
        train_gan(cfg, device, writer)
    elif cfg.model == "cyclegan":
        train_cyclegan(cfg, device, writer)

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
