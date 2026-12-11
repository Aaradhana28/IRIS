# IRIS — REST API Reference

Base URL: `http://localhost:5000/api` (or `/api` behind the Nginx proxy in
the Docker Compose setup).

All responses are JSON with a `success: boolean` field. All POST endpoints
accept `Content-Type: application/json` except `/upload`, which is
`multipart/form-data`.

Pipeline endpoints (`/enhance`, `/colorize`, `/detect`, `/evaluate`) share a
`job_id` returned by `/upload` and must be called in order — each stage
reads the output of the previous one from an in-memory job cache.

---

### `GET /api/health`

Liveness check.

```json
{ "success": true, "service": "IRIS Backend", "status": "healthy", "device": "cpu" }
```

---

### `POST /api/upload`

Form field `file`: image file (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, ≤25MB).

```bash
curl -F "file=@scene.png" http://localhost:5000/api/upload
```

```json
{ "success": true, "job_id": "1993a5303a64", "width": 512, "height": 512 }
```

---

### `POST /api/enhance`

```json
{
  "job_id": "1993a5303a64",
  "options": {
    "denoise": true, "bilateral_filter": true, "clahe": true,
    "histogram_eq": false, "gamma_correction": true, "gamma_value": 1.2,
    "adaptive_contrast": true, "multiscale": false,
    "unsharp_mask": true, "edge_enhance": false
  }
}
```
`options` is optional — omit it to use `Config.ENHANCEMENT_DEFAULTS`.

```json
{ "success": true, "job_id": "1993a5303a64", "options_applied": { "...": "..." },
  "download_url": "/api/download/1993a5303a64/enhanced" }
```

---

### `POST /api/colorize`

```json
{ "job_id": "1993a5303a64", "model": "unet" }
```
`model` ∈ `unet | pix2pix | cyclegan | cgan | deoldify` (default: `unet`).
Must be called after `/enhance` (or it falls back to the raw upload).

```json
{ "success": true, "job_id": "1993a5303a64", "model": "unet",
  "confidence_score": 0.3, "download_url": "/api/download/1993a5303a64/colorized" }
```

> `confidence_score` is `0.85` only if a real trained checkpoint exists for
> the chosen model, `0.3` for an untrained network, `0.78` for the
> deterministic `deoldify` heuristic. See `docs/ARCHITECTURE.md §3`.

---

### `POST /api/detect`

```json
{ "job_id": "1993a5303a64" }
```
Must be called after `/colorize`.

```json
{
  "success": true, "job_id": "1993a5303a64", "count": 12,
  "detections": [
    { "class": "road", "confidence": 0.79, "bbox": [10, 220, 480, 240], "source": "hough_cv" },
    { "class": "building", "confidence": 0.81, "bbox": [40, 40, 100, 100], "source": "contour_cv" },
    { "class": "vegetation", "confidence": 0.74, "bbox": [0, 0, 512, 512], "source": "hsv_segmentation" }
  ]
}
```
`source` ∈ `yolov8 | hough_cv | contour_cv | hsv_segmentation` — tells you
exactly which detector produced each box (see `docs/ARCHITECTURE.md §4`).

---

### `POST /api/evaluate`

```json
{ "job_id": "1993a5303a64" }
```
Must be called after `/colorize`. Also appends a record to `/api/history`.

```json
{
  "success": true, "job_id": "1993a5303a64",
  "report": {
    "psnr_enhanced_vs_original": 22.19,
    "ssim_enhanced_vs_original": 0.96,
    "mse_enhanced_vs_original": 392.9,
    "lpips_colorized_vs_original": 0.41,
    "brightness": 91.9, "contrast": 19.8, "sharpness": 8548.3, "entropy": 5.53,
    "color_histogram": { "r": [/* 32 bins */], "g": [/* ... */], "b": [/* ... */] }
  }
}
```
`lpips_colorized_vs_original` is `null` if the `lpips` package isn't installed.

---

### `GET /api/download/<job_id>/<stage>`

`stage` ∈ `original | enhanced | colorized`. Returns the PNG as an attachment.

```bash
curl -OJ http://localhost:5000/api/download/1993a5303a64/colorized
```

---

### `GET /api/history`

Returns the most recent 200 evaluated jobs (persisted to `outputs/history.json`).

```json
{ "success": true, "history": [ { "job_id": "...", "model_used": "unet",
  "confidence_score": 0.85, "num_detections": 12, "metrics": { "...": "..." },
  "timestamp": 1735300000.0 } ] }
```

---

### `GET /api/settings`

```json
{
  "success": true,
  "enhancement_defaults": { "...": "..." },
  "available_models": {
    "unet": { "name": "U-Net Colorization", "mode": "trainable",
              "description": "...", "is_trained": false },
    "deoldify": { "name": "DeOldify-style NoGAN", "mode": "pretrained",
                  "description": "...", "is_trained": true }
  },
  "detection_classes": ["road", "building", "car", "vegetation", "water", "ship", "airport", "bridge"],
  "device": "cpu"
}
```

---

### `POST /api/settings`

```json
{ "enhancement_defaults": { "clahe": false, "multiscale": true } }
```
Partially updates the in-process enhancement defaults (not persisted across
a restart — that would need a config file or DB, see Future Improvements).

```json
{ "success": true, "enhancement_defaults": { "...": "merged result..." } }
```

---

## Error format

Every endpoint returns the same shape on failure:

```json
{ "success": false, "error": "Unknown job_id. Upload an image first." }
```

| Code | Meaning |
|---|---|
| 400 | Bad request (missing field, wrong stage order, unsupported file type) |
| 404 | Unknown `job_id`, or requested download doesn't exist yet |
| 413 | Upload exceeds 25MB |
| 500 | Unhandled server error (logged to `backend/logs/iris_backend.log`) |
