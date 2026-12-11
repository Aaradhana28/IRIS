import { Link, Navigate } from "react-router-dom";
import { Download, ScanSearch, BarChart3, ArrowLeft } from "lucide-react";
import BeforeAfterSlider from "../components/BeforeAfterSlider";
import StatCard from "../components/StatCard";
import { useJob } from "../context/JobContext";
import { api } from "../api/client";

const CLASS_COLORS = {
  road: "#6B7280", building: "#2F6FED", car: "#FF7A45", vegetation: "#22C55E",
  water: "#0EA5E9", ship: "#A855F7", airport: "#F59E0B", bridge: "#EF4444",
};

export default function Results() {
  const { job } = useJob();

  if (!job?.jobId) {
    return <Navigate to="/process" replace />;
  }

  const detections = job.detections || [];
  const report = job.report || {};

  return (
    <div className="mx-auto max-w-6xl px-6 py-10">
      <div className="flex items-center justify-between mb-6">
        <div>
          <Link to="/process" className="text-sm text-ink-500 inline-flex items-center gap-1 mb-2 hover:text-spectrum-blue">
            <ArrowLeft size={14} /> Process another image
          </Link>
          <h1 className="text-2xl font-semibold">Results</h1>
          <p className="text-ink-500 text-sm mt-1 font-mono">job {job.jobId} · model {job.model}</p>
        </div>
        <div className="flex gap-2">
          <a
            href={api.downloadUrl(job.jobId, "colorized")}
            download
            className="inline-flex items-center gap-2 rounded-full bg-spectrum-gradient text-white px-5 py-2.5 text-sm font-medium"
          >
            <Download size={15} /> Download result
          </a>
        </div>
      </div>

      <div className="grid lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          {job.enhancedUrl && job.colorizedUrl && (
            <BeforeAfterSlider
              beforeSrc={job.enhancedUrl}
              afterSrc={job.colorizedUrl}
              beforeLabel="Enhanced IR"
              afterLabel="AI Colorized"
            />
          )}

          <div className="glass rounded-xl2 shadow-glass p-6">
            <h2 className="font-semibold mb-4 flex items-center gap-2">
              <ScanSearch size={16} className="text-spectrum-blue" /> Detected objects ({detections.length})
            </h2>
            {detections.length === 0 ? (
              <p className="text-sm text-ink-500">No objects detected above the confidence threshold.</p>
            ) : (
              <div className="grid sm:grid-cols-2 gap-2">
                {detections.map((d, i) => (
                  <div key={i} className="flex items-center justify-between rounded-lg border border-ink-900/10 dark:border-white/10 px-3 py-2 text-sm">
                    <span className="flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ background: CLASS_COLORS[d.class] || "#6B7280" }} />
                      {d.class}
                    </span>
                    <span className="font-mono text-xs text-ink-500">{(d.confidence * 100).toFixed(0)}% · {d.source}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="space-y-4">
          <StatCard label="AI confidence" value={(job.confidence * 100).toFixed(0)} unit="%" accent="blue" />
          <StatCard label="PSNR" value={report.psnr_enhanced_vs_original ?? "—"} unit="dB" accent="ink" />
          <StatCard label="SSIM" value={report.ssim_enhanced_vs_original ?? "—"} accent="ink" />
          <StatCard label="Sharpness" value={report.sharpness ?? "—"} accent="amber" />
          <StatCard label="Entropy" value={report.entropy ?? "—"} unit="bits" accent="ink" />

          <Link
            to="/analytics"
            className="glass rounded-xl2 shadow-glass p-5 flex items-center justify-between text-sm font-medium hover:border-spectrum-blue/40 border border-transparent transition-colors"
          >
            <span className="flex items-center gap-2"><BarChart3 size={16} className="text-spectrum-blue" /> View full analytics</span>
            <ArrowLeft size={14} className="rotate-180" />
          </Link>
        </div>
      </div>
    </div>
  );
}
