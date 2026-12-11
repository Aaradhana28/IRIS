import { useEffect, useState } from "react";
import { Save, Cpu, Check } from "lucide-react";
import { api } from "../api/client";

const TOGGLES = [
  { key: "denoise", label: "Denoise", desc: "Non-local means denoising for sensor speckle" },
  { key: "bilateral_filter", label: "Bilateral filter", desc: "Edge-preserving smoothing" },
  { key: "clahe", label: "CLAHE", desc: "Contrast-limited adaptive histogram equalization" },
  { key: "histogram_eq", label: "Histogram equalization", desc: "Global contrast stretch (used when CLAHE is off)" },
  { key: "gamma_correction", label: "Gamma correction", desc: "Brightness curve adjustment" },
  { key: "adaptive_contrast", label: "Adaptive contrast", desc: "Local mean/std contrast normalization" },
  { key: "multiscale", label: "Multiscale enhancement", desc: "Gaussian-pyramid detail boosting" },
  { key: "unsharp_mask", label: "Unsharp mask", desc: "Sharpens structural edges" },
  { key: "edge_enhance", label: "Edge enhancement", desc: "Laplacian edge emphasis" },
];

export default function Settings() {
  const [options, setOptions] = useState({});
  const [device, setDevice] = useState("cpu");
  const [classes, setClasses] = useState([]);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    api.getSettings().then((r) => {
      setOptions(r.data.enhancement_defaults || {});
      setDevice(r.data.device || "cpu");
      setClasses(r.data.detection_classes || []);
    });
  }, []);

  const save = async () => {
    await api.updateSettings(options);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  return (
    <div className="mx-auto max-w-4xl px-6 py-10">
      <h1 className="text-2xl font-semibold mb-1">Settings</h1>
      <p className="text-ink-500 mb-8">Default enhancement options applied to every new job. Override per-job on the Process page.</p>

      <div className="glass rounded-xl2 shadow-glass p-6 mb-6">
        <h2 className="font-semibold mb-4">Enhancement defaults</h2>
        <div className="grid sm:grid-cols-2 gap-3">
          {TOGGLES.map((t) => (
            <label key={t.key} className="flex items-start gap-3 rounded-xl border border-ink-900/10 dark:border-white/10 px-4 py-3 cursor-pointer hover:border-spectrum-blue/40 transition-colors">
              <input
                type="checkbox"
                checked={!!options[t.key]}
                onChange={(e) => setOptions((o) => ({ ...o, [t.key]: e.target.checked }))}
                className="mt-0.5 h-4 w-4 accent-spectrum-blue"
              />
              <span>
                <span className="text-sm font-medium block">{t.label}</span>
                <span className="text-xs text-ink-500">{t.desc}</span>
              </span>
            </label>
          ))}
        </div>

        <button
          onClick={save}
          className="mt-6 inline-flex items-center gap-2 rounded-full bg-spectrum-gradient text-white px-5 py-2.5 text-sm font-medium"
        >
          {saved ? <Check size={15} /> : <Save size={15} />}
          {saved ? "Saved" : "Save defaults"}
        </button>
      </div>

      <div className="grid sm:grid-cols-2 gap-6">
        <div className="glass rounded-xl2 shadow-glass p-6">
          <h2 className="font-semibold mb-3 flex items-center gap-2"><Cpu size={16} className="text-spectrum-blue" /> Inference device</h2>
          <p className="text-sm text-ink-500">
            The backend is currently running on <span className="font-mono font-medium text-ink-900 dark:text-white">{device.toUpperCase()}</span>.
            GPU is used automatically when available.
          </p>
        </div>
        <div className="glass rounded-xl2 shadow-glass p-6">
          <h2 className="font-semibold mb-3">Detection classes</h2>
          <div className="flex flex-wrap gap-1.5">
            {classes.map((c) => (
              <span key={c} className="text-xs font-mono px-2 py-1 rounded-full bg-spectrum-blue/10 text-spectrum-blue">{c}</span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
