import { useEffect, useState } from "react";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  BarChart, Bar, PieChart, Pie, Cell, Legend,
} from "recharts";
import { api } from "../api/client";

const PIE_COLORS = ["#2F6FED", "#6FA8FF", "#FF7A45", "#22C55E", "#A855F7"];

export default function Analytics() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.history().then((r) => setHistory(r.data.history || [])).finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="mx-auto max-w-6xl px-6 py-10 text-ink-500">Loading analytics…</div>;
  }

  if (history.length === 0) {
    return (
      <div className="mx-auto max-w-6xl px-6 py-10">
        <div className="glass rounded-xl2 shadow-glass p-10 text-center text-ink-500">
          No processed jobs yet. Analytics will appear here once you've run the pipeline at least once.
        </div>
      </div>
    );
  }

  const chronological = [...history].reverse();
  const trend = chronological.map((h, i) => ({
    index: i + 1,
    psnr: h.metrics?.psnr_enhanced_vs_original ?? null,
    ssim: h.metrics?.ssim_enhanced_vs_original ?? null,
    confidence: h.confidence_score != null ? Math.round(h.confidence_score * 100) : null,
  }));

  const modelCounts = {};
  history.forEach((h) => {
    const m = h.model_used || "unknown";
    modelCounts[m] = (modelCounts[m] || 0) + 1;
  });
  const modelData = Object.entries(modelCounts).map(([name, value]) => ({ name, value }));

  const detectionData = chronological.map((h, i) => ({
    index: i + 1,
    detections: h.num_detections ?? 0,
  }));

  return (
    <div className="mx-auto max-w-6xl px-6 py-10 space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Analytics</h1>
        <p className="text-ink-500 text-sm mt-1">Aggregated quality metrics across {history.length} processed jobs.</p>
      </div>

      <div className="glass rounded-xl2 shadow-glass p-6">
        <h2 className="font-semibold mb-4">Confidence &amp; PSNR over time</h2>
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={trend}>
            <CartesianGrid strokeDasharray="3 3" stroke="#C7CCD6" opacity={0.4} />
            <XAxis dataKey="index" tick={{ fontSize: 12 }} />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip />
            <Line type="monotone" dataKey="confidence" name="Confidence %" stroke="#2F6FED" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="psnr" name="PSNR (dB)" stroke="#FF7A45" strokeWidth={2} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="grid md:grid-cols-2 gap-6">
        <div className="glass rounded-xl2 shadow-glass p-6">
          <h2 className="font-semibold mb-4">Detections per job</h2>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={detectionData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#C7CCD6" opacity={0.4} />
              <XAxis dataKey="index" tick={{ fontSize: 12 }} />
              <YAxis tick={{ fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="detections" fill="#2F6FED" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="glass rounded-xl2 shadow-glass p-6">
          <h2 className="font-semibold mb-4">Model usage</h2>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={modelData} dataKey="value" nameKey="name" innerRadius={50} outerRadius={80} paddingAngle={3}>
                {modelData.map((_, i) => (
                  <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
                ))}
              </Pie>
              <Legend />
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
