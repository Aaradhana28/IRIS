import { Satellite, Cpu, ShieldCheck } from "lucide-react";

const PIPELINE = ["Upload", "Enhance", "Colorize", "Detect", "Evaluate"];

const MODELS = [
  { name: "U-Net", note: "Fast, stable, best default once trained on paired IR/RGB data." },
  { name: "Pix2Pix GAN", note: "U-Net generator + PatchGAN discriminator for sharper textures." },
  { name: "CycleGAN", note: "Unpaired training when matched IR/RGB scenes are scarce." },
  { name: "Conditional GAN", note: "Conditions on a land-cover class map for semantic color consistency." },
  { name: "Heuristic (DeOldify-style slot)", note: "Deterministic land-cover-aware colorizer used as a no-training fallback." },
];

export default function About() {
  return (
    <div className="mx-auto max-w-4xl px-6 py-10 space-y-8">
      <div>
        <span className="grid h-12 w-12 place-items-center rounded-2xl bg-spectrum-gradient text-white mb-4">
          <Satellite size={20} />
        </span>
        <h1 className="text-2xl font-semibold">About IRIS</h1>
        <p className="text-ink-500 mt-2 leading-relaxed">
          IRIS — Infrared Reconstruction &amp; Intelligent Spectral Imaging System — enhances,
          colorizes, and interprets satellite infrared imagery so that nighttime and
          adverse-weather captures become as readable as a daytime RGB scene, both to
          human analysts and to downstream object detectors. Built for the Bharatiya
          Antariksh Hackathon 2026.
        </p>
      </div>

      <div className="glass rounded-xl2 shadow-glass p-6">
        <h2 className="font-semibold mb-4">Pipeline</h2>
        <div className="flex flex-wrap items-center gap-2 text-sm">
          {PIPELINE.map((step, i) => (
            <span key={step} className="flex items-center gap-2">
              <span className="px-3 py-1.5 rounded-full bg-spectrum-blue/10 text-spectrum-blue font-medium">{step}</span>
              {i < PIPELINE.length - 1 && <span className="text-ink-300">→</span>}
            </span>
          ))}
        </div>
      </div>

      <div className="glass rounded-xl2 shadow-glass p-6">
        <h2 className="font-semibold mb-4 flex items-center gap-2"><Cpu size={16} className="text-spectrum-blue" /> Colorization models</h2>
        <div className="space-y-3">
          {MODELS.map((m) => (
            <div key={m.name} className="flex gap-3 text-sm">
              <span className="font-medium w-44 shrink-0">{m.name}</span>
              <span className="text-ink-500">{m.note}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="glass rounded-xl2 shadow-glass p-6">
        <h2 className="font-semibold mb-3 flex items-center gap-2"><ShieldCheck size={16} className="text-spectrum-blue" /> Honest reporting</h2>
        <p className="text-sm text-ink-500 leading-relaxed">
          IRIS never reports a confident result from an untrained network. Every model in
          the Process page is labeled <span className="font-mono text-xs bg-ink-900/5 dark:bg-white/10 px-1.5 py-0.5 rounded">trained</span> or
          <span className="font-mono text-xs bg-ink-900/5 dark:bg-white/10 px-1.5 py-0.5 rounded mx-1">untrained</span>
          based on whether a real checkpoint exists, and detection results only come from
          signal genuinely present in the image — not fabricated confidence scores.
        </p>
      </div>
    </div>
  );
}
