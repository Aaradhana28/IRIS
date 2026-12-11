# IRIS — Architecture

## 1. End-to-end data flow

```
                 ┌───────────────────────────────────────────────────────┐
                 │                     Flask REST API                    │
                 │                                                         │
  Upload (IR) ──►│ /api/upload                                            │
                 │     │                                                   │
                 │     ▼                                                   │
                 │ /api/enhance ──► EnhancementPipeline (app/core/enhancement.py)
                 │     │            denoise → bilateral → CLAHE/hist-eq →   │
                 │     │            gamma → adaptive contrast → multiscale →│
                 │     │            unsharp mask → edge enhance             │
                 │     ▼                                                   │
                 │ /api/colorize ──► colorizer.py model dispatch            │
                 │     │             (unet | pix2pix | cyclegan | cgan |    │
                 │     │              deoldify-heuristic)                  │
                 │     ▼                                                   │
                 │ /api/detect ──► detection.py                            │
                 │     │           YOLOv8 (COCO subset) +                  │
                 │     │           Hough lines (road/bridge) +             │
                 │     │           contour analysis (building) +           │
                 │     │           HSV segmentation (vegetation/water)     │
                 │     ▼                                                   │
                 │ /api/evaluate ──► metrics.py                            │
                 │                   PSNR, SSIM, MSE, LPIPS, entropy,      │
                 │                   sharpness, contrast, histogram        │
                 └───────────────────────────────────────────────────────┘
```

Each stage is a separate, independently-callable endpoint so the frontend's
`PipelineStepper` can show real progress and the result of any stage can be
downloaded individually.

## 2. Colorization formulation

All trainable models predict in **LAB color space**, not raw RGB:

- Input: the IR image *is* treated as the L (lightness) channel, normalized to `[-1, 1]`.
- Output: the network predicts only the **a, b** (chrominance) channels.
- Reconstruction: `RGB = LAB→RGB(L_input, a_pred, b_pred)` via OpenCV's exact
  (non-differentiable) conversion at inference time.

This constrains the network to learn *only color*, not luminance — which is
the standard approach in colorization literature (Zhang et al., *Colorful
Image Colorization*) and avoids the washed-out / flickering artifacts that
come from letting a network also reconstruct brightness it already has
perfect information about from the input.

### 2.1 U-Net (`app/models/unet.py`)

Classic encoder-decoder with skip connections, 4 downsampling stages
(64→128→256→512 filters), dropout in the two deepest blocks, `Tanh` output
activation matching the `[-1, 1]` ab range.

```
loss = λ_L1 · L1(ab_pred, ab_true) + λ_SSIM · (1 − SSIM(ab_pred, ab_true))
```

Why U-Net first: fastest to train, most stable, best structural fidelity
for hard edges (roads/buildings) — the right default before reaching for
adversarial training.

### 2.2 Pix2Pix (`app/models/gan.py` — `ResnetGenerator` + `PatchGANDiscriminator`)

Conditional GAN: generator is a 6-block ResNet (not U-Net) with two
downsample/upsample stages; discriminator is a 70×70 PatchGAN classifying
overlapping patches as real/fake instead of the whole image at once.

```
L_total = λ_L1 · L1(ab_pred, ab_true)
        + λ_perc · PerceptualLoss_VGG16(ab_pred, ab_true)
        + λ_GAN  · GANLoss_LSGAN(D(IR, ab_pred))
```

Trade-off vs. U-Net: sharper, more realistic textures, but needs the
discriminator to co-train and is more prone to instability/mode collapse on
small datasets.

### 2.3 CycleGAN

Two generators (`G: IR→RGB`, `F: RGB→IR`) and two discriminators, trained
with **no paired data** using cycle-consistency:

```
L_cycle = ||F(G(IR)) − IR||₁ + ||G(F(RGB)) − RGB||₁
L_identity = ||G(RGB) − RGB||₁  (when fed an already-RGB image)
L_total = L_GAN(G) + L_GAN(F) + λ_cycle · L_cycle + λ_id · L_identity
```

Use when paired IR/RGB satellite scenes are scarce or hard to register —
trades pixel-level color accuracy guarantees for not needing alignment.

### 2.4 Conditional GAN (cGAN)

Same generator/discriminator backbone as Pix2Pix, but the generator input
is concatenated with a coarse land-cover class map
(`vegetation | road | building | water`, one-hot or label-encoded) so the
network's color choice is conditioned on semantic class, not just texture —
intended to reduce "wrong color for the right structure" errors (e.g. a
building roof colored like vegetation). Requires class-labeled training
data (EuroSAT is a natural source).

### 2.5 Heuristic colorizer (`deoldify` slot)

Not a neural network. Estimates land-cover class per-pixel from local
texture variance + gradient magnitude + intensity, then alpha-blends five
class palettes (water/vegetation/road/urban/bare-soil) modulated by the
original IR intensity, finished with a light bilateral filter. See
`app/core/colorizer.py::HeuristicColorizer` for the exact weighting
functions. Used as a zero-training-required fallback since this project's
development environment has no general internet access to download real
pretrained colorization weights — swap in a real checkpoint by pointing
`Config.AVAILABLE_MODELS["deoldify"]["checkpoint"]` at one.

## 3. Confidence scoring policy

`colorizer.colorize()` returns `(rgb, confidence)`. Confidence is **not** a
model-internal softmax score — it's a policy decision:

| Condition | Confidence |
|---|---|
| Trainable model, checkpoint file exists | 0.85 |
| Trainable model, **no** checkpoint (random init) | 0.30 |
| Heuristic colorizer | 0.78 (fixed — it's deterministic, not learned) |

This is enforced in code, not just documentation, so the API can never
silently present an untrained network's output as reliable.

## 4. Object detection strategy

YOLOv8 is pretrained on COCO, which has no `road`/`building`/`vegetation`/
`water`/`bridge`/`airport` classes — only a few of IRIS's 8 target classes
map onto COCO at all (`car`, `boat→ship`, `airplane→airport`). Rather than
report fabricated confidence for classes YOLO was never trained on, IRIS
runs **dedicated classical-CV detectors** for the satellite-specific
classes:

- **road / bridge**: `cv2.HoughLinesP` on Canny edges; long lines classified
  as bridges, shorter as roads.
- **building**: Otsu threshold → contour extraction → rectangularity filter
  (`area / (w·h)` close to 1).
- **vegetation / water**: HSV color-range segmentation on the colorized
  output, contour extraction.

Every reported detection therefore traces to a concrete, inspectable signal
in the actual image.

## 5. Training infrastructure (`training/`)

- `dataset.py` — `PairedIRRGBDataset` (U-Net/Pix2Pix/cGAN) and
  `UnpairedIRRGBDataset` (CycleGAN), with `albumentations`-based augmentation
  when available, otherwise a numpy-only crop/flip fallback.
- `loss.py` — L1, perceptual (VGG16), differentiable SSIM, LSGAN/vanilla GAN
  loss, cycle-consistency, identity loss.
- `train.py` — single CLI entrypoint for all four trainable architectures;
  AMP mixed precision, TensorBoard logging, checkpoint/resume, early
  stopping.
- `validation.py` — ground-truth-aware evaluation (PSNR/SSIM/MSE against
  real targets, not just training loss), inference timing, GPU memory,
  qualitative sample grid.
- `predict.py` — CLI inference that calls the *exact same* `app/core/*`
  modules the production API uses, so there is no drift between "demo
  script" and "real product" behavior.

## 6. Why LAB instead of direct RGB regression

Predicting RGB directly forces the network to also reconstruct luminance,
which it already has (it's the input). This wastes capacity and tends to
produce desaturated, inconsistent brightness. Predicting only chrominance
in LAB space, with L taken directly from the input, is the standard
technique used by most colorization literature and keeps training focused
on the actually-ambiguous part of the problem: what color something is,
not how bright it is.
