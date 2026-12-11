"""
IRIS Backend - app/models/unet.py

A real, trainable U-Net architecture for grayscale(IR) -> RGB colorization.
Input:  (B, 1, H, W)  single-channel IR image, normalized to [-1, 1]
Output: (B, 2, H, W)  predicted a*b* channels in LAB space, [-1, 1]
        (L channel comes from the input itself, ab is predicted - this is
        the standard, stable formulation used by most colorization nets
        since it constrains the model to only learn chrominance, not
        luminance, which avoids washed-out / flickering outputs.)

This is fully trainable end-to-end with train.py / loss.py / dataset.py.
Until trained on real IR/RGB pairs (FLIR, KAIST, LLVIP, SpaceNet), its
weights are randomly initialized and used only as architecture scaffolding;
see app/core/colorizer.py for the pretrained fallback path used for demos.
"""

import torch
import torch.nn as nn


def conv_block(in_ch, out_ch, dropout=0.0):
    layers = [
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class UNetColorizer(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 2, base_filters: int = 64):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = conv_block(in_channels, f)
        self.enc2 = conv_block(f, f * 2)
        self.enc3 = conv_block(f * 2, f * 4)
        self.enc4 = conv_block(f * 4, f * 8, dropout=0.3)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = conv_block(f * 8, f * 16, dropout=0.4)

        # Decoder
        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, 2, stride=2)
        self.dec4 = conv_block(f * 16, f * 8)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, 2, stride=2)
        self.dec3 = conv_block(f * 8, f * 4)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, 2, stride=2)
        self.dec2 = conv_block(f * 4, f * 2)

        self.up1 = nn.ConvTranspose2d(f * 2, f, 2, stride=2)
        self.dec1 = conv_block(f * 2, f)

        self.out_conv = nn.Conv2d(f, out_channels, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = self.out_conv(d1)
        return self.tanh(out)


def _extract_state_dict(state: dict, key_candidates=("gen", "model", "state_dict")) -> dict:
    """
    train.py saves full training checkpoints shaped like
        {"epoch": ..., "best_val": ..., "optimizers": {...}, "gen": <state_dict>}
    while a bare `torch.save(model.state_dict())` has no such wrapper.
    This normalizes both into a plain state_dict so inference loading
    works regardless of which one produced the file.
    """
    if not all(isinstance(v, torch.Tensor) for v in state.values()):
        for k in key_candidates:
            if k in state:
                return state[k]
    return state


def build_unet(checkpoint_path: str | None = None, device: str = "cpu") -> UNetColorizer:
    model = UNetColorizer()
    if checkpoint_path:
        import os
        if os.path.isfile(checkpoint_path):
            # weights_only=False is required here because train.py's checkpoint
            # wraps the state_dict together with plain Python scalars (epoch,
            # best_val) and optimizer state. torch >=2.6 defaults torch.load to
            # weights_only=True, which would reject this dict. This is safe
            # specifically because these checkpoints are produced by our own
            # training/train.py, not loaded from an untrusted source.
            raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state = _extract_state_dict(raw, key_candidates=("gen",))
            model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
