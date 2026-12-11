# IRIS — Infrared Reconstruction & Intelligent Spectral Imaging System

**Bharatiya Antariksh Hackathon 2026** · Infrared Image Colorization and Enhancement for Improved Object Interpretation

IRIS turns grayscale, low-contrast satellite infrared imagery into enhanced,
realistically colorized RGB scenes — improving both human interpretability
and downstream object detection for nighttime and adverse-weather captures.

```
IR image  →  Enhance  →  Colorize  →  Detect  →  Evaluate  →  RGB + report
```

---

## Why this exists

Satellite IR sensors are essential at night and in bad weather, but raw
thermal/IR frames are grayscale, low-contrast, noisy, and hard for humans —
and for automated object detectors — to interpret. IRIS applies classical
CV enhancement plus deep-learning colorization to reconstruct plausible,
structurally faithful color, then runs object detection on the result and
reports real, computed quality metrics.

## What's actually real here (read this first)

This project is built to be honest about what is trained vs. not, rather
than impressive-looking but fake:

- **Classical enhancement** (CLAHE, denoising, bilateral filtering, unsharp
  masking, etc.) is fully real and works on any image today.
- **Colorization** has 5 model slots. `unet`, `pix2pix`, `cyclegan`, `cgan`
  are real, trainable PyTorch architectures — until *you* train them on
  FLIR/KAIST/LLVIP/SpaceNet data (see [Training](#training-your-own-models)
  below), their checkpoints don't exist and the API reports a deliberately
  low confidence score rather than pretending an untrained network's output
  is reliable. `deoldify` is a deterministic, real signal-processing
  heuristic colorizer (land-cover-aware, no neural net) used as a
  no-training-required fallback for demos.
- **Object detection** never fabricates a detection. It runs real Hough-line,
  contour, and HSV-segmentation detectors on the actual image, plus YOLOv8
  (COCO classes only) if `ultralytics` is installed.
- **Metrics** (PSNR/SSIM/MSE/LPIPS/entropy/sharpness) are computed on the
  actual images every time — never invented.
- **Dataset provenance**: `datasets/prepare_dataset.py` tags every converted
  sample as real sensor IR or synthetic proxy in `manifest.csv`, since
  SpaceNet/xView/EuroSAT-RGB have no thermal sensor at all.

## Tech stack

| Layer | Stack |
|---|---|
| Backend | Python 3.11, Flask, PyTorch, OpenCV, NumPy, Pillow, scikit-image |
| Models | U-Net, Pix2Pix (PatchGAN), CycleGAN, Conditional GAN, heuristic colorizer |
| Frontend | React 19, Vite, Tailwind CSS, Framer Motion, Recharts, Lucide, Axios |
| Deployment | Docker, Docker Compose, Nginx (frontend), Gunicorn (backend) |

## Project structure

```
IRIS/
├── backend/
│   ├── app/                  # Flask application
│   │   ├── core/              enhancement.py, colorizer.py, detection.py, metrics.py
│   │   ├── models/             unet.py, gan.py — PyTorch architectures
│   │   ├── routes/api.py      REST endpoints
│   │   └── utils/              logger.py, files.py
│   ├── training/              config.py, dataset.py, loss.py, train.py,
│   │                          validation.py, predict.py
│   ├── datasets/prepare_dataset.py
│   ├── weights/ uploads/ outputs/ logs/   (gitignored, created at runtime)
│   ├── requirements.txt
│   ├── Dockerfile
│   └── run.py
├── frontend/
│   ├── src/
│   │   ├── pages/             Dashboard, Process, Results, Analytics, Settings, About
│   │   ├── components/        Navbar, UploadArea, BeforeAfterSlider, PipelineStepper, StatCard
│   │   ├── context/           ThemeContext (dark mode), JobContext (pipeline state)
│   │   └── api/client.js      typed wrapper around every backend endpoint
│   ├── Dockerfile
│   └── nginx.conf
├── docs/                      ARCHITECTURE.md, API.md
├── docker-compose.yml
└── README.md
```

## Quick start (local, no Docker)

**Backend**
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py            # http://localhost:5000
```

**Frontend** (separate terminal)
```bash
cd frontend
npm install
cp .env.example .env      # VITE_API_URL=http://localhost:5000/api
npm run dev                # http://localhost:5173
```

## Quick start (Docker Compose)

```bash
docker compose up --build
# frontend → http://localhost:8080
# backend  → http://localhost:5000
```

> Note: the Docker setup in this repo has been written and locally
> sanity-checked (import paths, `npm ci` lockfile consistency, gunicorn
> entrypoint) but could not be executed end-to-end in the environment this
> was authored in, since it had no Docker engine available. Please run
> `docker compose up --build` yourself and open an issue/PR if anything
> needs adjusting for your host.

## Training your own models

```bash
cd backend
python datasets/prepare_dataset.py --dataset llvip --source /path/to/LLVIP --output ./datasets/processed
python training/train.py --model unet --data_root ./datasets/processed --epochs 100
python training/validation.py --model unet --checkpoint weights/unet_colorize.pth --data_root ./datasets/processed
python training/predict.py --input ./some_ir_image.png --model unet
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for model/loss details and
[docs/API.md](docs/API.md) for the full REST API reference.

## Datasets supported

| Dataset | IR type | Get it from |
|---|---|---|
| FLIR ADAS | real thermal | flir.com/oem/adas/adas-dataset-form |
| KAIST Multispectral | real LWIR | soonminhwang.github.io/rgbt-ped-detection |
| LLVIP | real thermal | bupt-ai-cz.github.io/LLVIP |
| SpaceNet | synthetic proxy | spacenet.ai/datasets (public AWS S3) |
| EuroSAT | real Sentinel-2 NIR (multispectral release) or proxy (RGB release) | github.com/phelber/EuroSAT |
| xView | synthetic proxy | xviewdataset.org |

## Future improvements

- Real pretrained colorization weights (current `deoldify` slot is a
  heuristic fallback since this environment has no general internet access
  to fetch hub weights — swap in a real checkpoint once trained).
- Pixel-aligned IR/RGB capture for FLIR-style datasets (current FLIR ADAS
  handling index-matches rather than pixel-registers, per the dataset's own
  documented limitation).
- ONNX export for edge/embedded deployment.
- Grad-CAM explainability overlay in the frontend.
- Batch/ZIP upload and PDF report export.

## License

MIT — see [LICENSE](LICENSE).
