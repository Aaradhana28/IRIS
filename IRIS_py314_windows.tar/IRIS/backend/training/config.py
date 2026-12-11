"""
IRIS Training - training/config.py
Hyperparameter defaults for each trainable model. Override any of these
via CLI flags in train.py (e.g. --epochs 100 --lr 0.0001).
"""

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    model: str = "unet"                  # unet | pix2pix | cyclegan | cgan
    data_root: str = "./datasets/processed"
    output_dir: str = "./weights"
    log_dir: str = "./runs"

    epochs: int = 100
    batch_size: int = 16
    crop_size: int = 256
    lr_generator: float = 2e-4
    lr_discriminator: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    num_workers: int = 4

    loss_weights: dict = field(default_factory=lambda: {
        "l1": 100.0, "ssim": 10.0, "perceptual": 5.0, "gan": 1.0,
    })

    use_mixed_precision: bool = True
    early_stopping_patience: int = 15
    checkpoint_every: int = 5
    resume_from: str | None = None
    seed: int = 42
