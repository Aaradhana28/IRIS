"""
IRIS Backend - app/models/gan.py

Shared GAN building blocks for the Pix2Pix, CycleGAN, and Conditional-GAN
colorization variants. Real, trainable PyTorch modules (ResNet-based
generator + PatchGAN discriminator) - the standard architecture used in
the original pix2pix/CycleGAN papers, adapted for 1-channel IR input.
"""

import torch
import torch.nn as nn


class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3),
            nn.InstanceNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3),
            nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    """
    Generic conditional generator used by Pix2Pix / CycleGAN / cGAN.
    in_channels: 1 (IR) or 1+num_classes (cGAN with a class-map condition)
    out_channels: 2 (ab channels) or 3 (full RGB) depending on usage
    """

    def __init__(self, in_channels=1, out_channels=2, base_filters=64, n_blocks=6):
        super().__init__()
        f = base_filters

        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, f, kernel_size=7),
            nn.InstanceNorm2d(f),
            nn.ReLU(inplace=True),
        ]

        # downsample x2
        in_f = f
        for _ in range(2):
            out_f = in_f * 2
            model += [
                nn.Conv2d(in_f, out_f, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        for _ in range(n_blocks):
            model.append(ResnetBlock(in_f))

        # upsample x2
        for _ in range(2):
            out_f = in_f // 2
            model += [
                nn.ConvTranspose2d(in_f, out_f, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_f, out_channels, kernel_size=7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator - classifies overlapping patches as real/fake."""

    def __init__(self, in_channels=3, base_filters=64):
        super().__init__()

        def block(in_f, out_f, stride=2, norm=True):
            layers = [nn.Conv2d(in_f, out_f, 4, stride=stride, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        f = base_filters
        layers = []
        layers += block(in_channels, f, norm=False)
        layers += block(f, f * 2)
        layers += block(f * 2, f * 4)
        layers += block(f * 4, f * 8, stride=1)
        layers += [nn.Conv2d(f * 8, 1, 4, stride=1, padding=1)]

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def _extract_state_dict(state: dict, key_candidates=("gen", "gen_fwd", "model", "state_dict")) -> dict:
    """See app/models/unet.py for why this normalization is needed - train.py
    saves a wrapped checkpoint dict, not a bare state_dict."""
    if not all(isinstance(v, torch.Tensor) for v in state.values()):
        for k in key_candidates:
            if k in state:
                return state[k]
    return state


def build_generator(checkpoint_path: str | None, device: str = "cpu",
                     in_channels=1, out_channels=2) -> ResnetGenerator:
    model = ResnetGenerator(in_channels=in_channels, out_channels=out_channels)
    if checkpoint_path:
        import os
        if os.path.isfile(checkpoint_path):
            # See the matching comment in app/models/unet.py::build_unet for
            # why weights_only=False is required and safe here.
            raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state = _extract_state_dict(raw)
            model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
