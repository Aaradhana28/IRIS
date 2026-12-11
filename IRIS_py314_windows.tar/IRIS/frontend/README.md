# IRIS Frontend

React + Vite + Tailwind dashboard for the IRIS infrared colorization platform.
See the [root README](../README.md) for full project context.

## Pages

| Route | Purpose |
|---|---|
| `/` | Dashboard — hero, summary stats, recent jobs |
| `/process` | Upload an IR image, tune enhancement, pick a colorization model, run the pipeline |
| `/results` | Before/after slider, detections, per-job quality metrics, download |
| `/analytics` | Trend charts across all processed jobs (Recharts) |
| `/settings` | Default enhancement options, device info, detection class list |
| `/about` | Pipeline explanation, model comparison, honesty policy |

## Develop

```bash
npm install
cp .env.example .env     # point VITE_API_URL at your running backend
npm run dev
```

## Build

```bash
npm run build             # outputs to dist/
npm run preview           # serve the production build locally
```

## Stack

React 19 · Vite · Tailwind CSS (glassmorphism + spectrum-gradient design
system in `tailwind.config.js`) · Framer Motion · Recharts · Lucide Icons ·
Axios (`src/api/client.js` wraps every backend endpoint) · React Router.

State is split between `ThemeContext` (dark mode) and `JobContext`
(in-progress pipeline job state shared between Process → Results).
