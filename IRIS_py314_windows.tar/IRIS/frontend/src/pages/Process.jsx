import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import { Sparkles, ChevronRight } from "lucide-react";
import UploadArea from "../components/UploadArea";
import PipelineStepper from "../components/PipelineStepper";
import { api } from "../api/client";
import { useJob } from "../context/JobContext";

const ENHANCE_TOGGLES = [
  { key: "denoise", label: "Denoise" },
  { key: "bilateral_filter", label: "Bilateral filter" },
  { key: "clahe", label: "CLAHE" },
  { key: "histogram_eq", label: "Histogram equalization" },
  { key: "gamma_correction", label: "Gamma correction" },
  { key: "adaptive_contrast", label: "Adaptive contrast" },
  { key: "multiscale", label: "Multiscale enhancement" },
  { key: "unsharp_mask", label: "Unsharp mask" },
  { key: "edge_enhance", label: "Edge enhancement" },
];

export default function Process() {
  const navigate = useNavigate();
  const { job, setJob, updateJob, resetJob } = useJob();
  const [models, setModels] = useState({});
  const [options, setOptions] = useState({});
  const [selectedModel, setSelectedModel] = useState("unet");
  const [step, setStep] = useState(0);
  const [loadingStep, setLoadingStep] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.getSettings().then((r) => {
      setModels(r.data.available_models || {});
      setOptions(r.data.enhancement_defaults || {});
      setSelectedModel(r.data.available_models?.unet ? "unet" : Object.keys(r.data.available_models || {})[0]);
    }).catch(() => setError("Could not reach the IRIS backend. Is it running?"));
  }, []);

  const handleFile = async (file) => {
    setError(null);
    resetJob();
    setStep(0);
    setLoadingStep(0);
    try {
      const res = await api.upload(file);
      setJob({ jobId: res.data.job_id, width: res.data.width, height: res.data.height });
      setStep(1);
    } catch (e) {
      setError(e.response?.data?.error || "Upload failed");
    } finally {
      setLoadingStep(null);
    }
  };

  const runPipeline = async () => {
    if (!job?.jobId) return;
    setError(null);
    try {
      setLoadingStep(1);
      const enh = await api.enhance(job.jobId, options);
      updateJob({ enhancedUrl: api.imageUrl(job.jobId, "enhanced") + `?t=${Date.now()}` });
      setStep(2);

      setLoadingStep(2);
      const col = await api.colorize(job.jobId, selectedModel);
      updateJob({
        colorizedUrl: api.imageUrl(job.jobId, "colorized") + `?t=${Date.now()}`,
        confidence: col.data.confidence_score,
        model: selectedModel,
      });
      setStep(3);

      setLoadingStep(3);
      const det = await api.detect(job.jobId);
      updateJob({ detections: det.data.detections });
      setStep(4);

      setLoadingStep(4);
      const ev = await api.evaluate(job.jobId);
      updateJob({ report: ev.data.report });
      setStep(5);

      navigate("/results");
    } catch (e) {
      setError(e.response?.data?.error || "Pipeline step failed");
    } finally {
      setLoadingStep(null);
    }
  };

  return (
    <div className="mx-auto max-w-5xl px-6 py-10">
      <h1 className="text-2xl font-semibold mb-1">Process an image</h1>
      <p className="text-ink-500 mb-8">Upload an infrared scene, tune enhancement, choose a colorization model, and run the full pipeline.</p>

      <div className="mb-8 glass rounded-xl2 shadow-glass p-5">
        <PipelineStepper currentStep={step} loadingStep={loadingStep} />
      </div>

      {error && (
        <div className="mb-6 rounded-xl bg-red-50 text-red-700 px-4 py-3 text-sm border border-red-200">
          {error}
        </div>
      )}

      <UploadArea onFile={handleFile} busy={loadingStep === 0} />

      {job?.jobId && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-8 grid md:grid-cols-2 gap-6">
          <div className="glass rounded-xl2 shadow-glass p-6">
            <h2 className="font-semibold mb-4 flex items-center gap-2">
              <Sparkles size={16} className="text-spectrum-blue" /> Enhancement options
            </h2>
            <div className="space-y-2.5">
              {ENHANCE_TOGGLES.map((t) => (
                <label key={t.key} className="flex items-center justify-between text-sm">
                  <span>{t.label}</span>
                  <input
                    type="checkbox"
                    checked={!!options[t.key]}
                    onChange={(e) => setOptions((o) => ({ ...o, [t.key]: e.target.checked }))}
                    className="h-4 w-4 accent-spectrum-blue"
                  />
                </label>
              ))}
            </div>
          </div>

          <div className="glass rounded-xl2 shadow-glass p-6">
            <h2 className="font-semibold mb-4">Colorization model</h2>
            <div className="space-y-2">
              {Object.entries(models).map(([key, m]) => (
                <button
                  key={key}
                  onClick={() => setSelectedModel(key)}
                  className={`w-full text-left rounded-xl border px-4 py-3 transition-colors ${
                    selectedModel === key
                      ? "border-spectrum-blue bg-spectrum-blue/5"
                      : "border-ink-900/10 dark:border-white/10 hover:border-spectrum-blue/40"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-sm">{m.name}</span>
                    <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded-full ${
                      m.is_trained ? "bg-green-100 text-green-700" : "bg-amber-100 text-amber-700"
                    }`}>
                      {m.is_trained ? "trained" : "untrained"}
                    </span>
                  </div>
                  <p className="text-xs text-ink-500 mt-1">{m.description}</p>
                </button>
              ))}
            </div>

            <button
              onClick={runPipeline}
              disabled={loadingStep !== null}
              className="mt-6 w-full inline-flex items-center justify-center gap-2 rounded-full bg-spectrum-gradient text-white px-5 py-3 font-medium disabled:opacity-60"
            >
              Run pipeline <ChevronRight size={16} />
            </button>
          </div>
        </motion.div>
      )}
    </div>
  );
}
