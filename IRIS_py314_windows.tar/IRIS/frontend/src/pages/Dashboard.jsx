import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Cpu, Layers, ScanSearch, Gauge } from "lucide-react";
import { api } from "../api/client";

export default function Dashboard() {
  const [history, setHistory] = useState([]);
  const [device, setDevice] = useState("cpu");

  useEffect(() => {
    api.history().then((r) => setHistory(r.data.history || [])).catch(() => {});
    api.getSettings().then((r) => setDevice(r.data.device)).catch(() => {});
  }, []);

  const totalJobs = history.length;
  const avgConfidence = totalJobs
    ? (history.reduce((s, h) => s + (h.confidence_score || 0), 0) / totalJobs).toFixed(2)
    : "—";
  const avgDetections = totalJobs
    ? Math.round(history.reduce((s, h) => s + (h.num_detections || 0), 0) / totalJobs)
    : "—";

  return (
    <div className="mx-auto max-w-7xl px-6 py-10">
      <motion.section
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="relative overflow-hidden rounded-xl2 bg-spectrum-ir text-white px-8 py-14 md:px-14 md:py-20"
      >
        <div className="absolute inset-0 bg-spectrum-gradient opacity-20" />
        <div className="relative max-w-2xl">
          <span className="inline-block text-xs font-mono tracking-widest text-spectrum-sky uppercase mb-4">
            Bharatiya Antariksh Hackathon 2026
          </span>
          <h1 className="text-4xl md:text-5xl font-semibold leading-tight">
            Infrared in. <span className="spectrum-text bg-gradient-to-r from-spectrum-sky to-spectrum-amber bg-clip-text text-transparent">Interpretable color out.</span>
          </h1>
          <p className="mt-5 text-white/70 text-lg max-w-xl">
            IRIS reconstructs realistic, structurally faithful color from satellite
            infrared imagery — enhancing, colorizing, and interpreting scenes that
            are otherwise unreadable to the human eye or to downstream object detectors.
          </p>
          <Link
            to="/process"
            className="mt-8 inline-flex items-center gap-2 rounded-full bg-white text-ink-900 px-6 py-3 font-medium hover:bg-spectrum-sky hover:text-white transition-colors"
          >
            Process an image <ArrowRight size={16} />
          </Link>
        </div>
      </motion.section>

      <section className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-8">
        {[
          { label: "Jobs processed", value: totalJobs, icon: Layers, accent: "blue" },
          { label: "Avg. confidence", value: avgConfidence, icon: Gauge, accent: "amber" },
          { label: "Avg. detections / image", value: avgDetections, icon: ScanSearch, accent: "ink" },
          { label: "Inference device", value: device.toUpperCase(), icon: Cpu, accent: "blue" },
        ].map((s) => (
          <div key={s.label} className="glass rounded-xl2 shadow-glass p-5">
            <span className={`grid h-9 w-9 place-items-center rounded-lg mb-3 ${
              s.accent === "amber" ? "bg-spectrum-amber/10 text-spectrum-amber" : "bg-spectrum-blue/10 text-spectrum-blue"
            }`}>
              <s.icon size={16} />
            </span>
            <p className="font-mono text-2xl font-semibold">{s.value}</p>
            <p className="text-xs text-ink-500 mt-1">{s.label}</p>
          </div>
        ))}
      </section>

      <section className="mt-10">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-xl font-semibold">Recent jobs</h2>
          <Link to="/analytics" className="text-sm text-spectrum-blue font-medium">View analytics →</Link>
        </div>

        {history.length === 0 ? (
          <div className="glass rounded-xl2 shadow-glass p-10 text-center text-ink-500">
            No jobs yet. <Link to="/process" className="text-spectrum-blue font-medium">Process your first image</Link> to see it here.
          </div>
        ) : (
          <div className="glass rounded-xl2 shadow-glass divide-y divide-ink-900/5 dark:divide-white/5 overflow-hidden">
            {history.slice(0, 6).map((h) => (
              <div key={h.job_id + h.timestamp} className="flex items-center justify-between px-5 py-4">
                <div>
                  <p className="font-medium font-mono text-sm">{h.job_id}</p>
                  <p className="text-xs text-ink-500">{h.model_used} · {h.num_detections} detections</p>
                </div>
                <span className="text-sm font-mono text-spectrum-blue">
                  {(h.confidence_score * 100).toFixed(0)}%
                </span>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
