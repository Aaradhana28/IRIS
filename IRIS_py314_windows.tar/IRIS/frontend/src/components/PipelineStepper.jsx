import { Check, Loader2 } from "lucide-react";

const STEPS = ["Upload", "Enhance", "Colorize", "Detect", "Evaluate"];

export default function PipelineStepper({ currentStep, loadingStep }) {
  return (
    <div className="flex items-center w-full">
      {STEPS.map((step, i) => {
        const done = i < currentStep;
        const active = i === currentStep;
        const loading = loadingStep === i;
        return (
          <div key={step} className="flex items-center flex-1 last:flex-none">
            <div className="flex flex-col items-center gap-1.5">
              <div
                className={`grid h-9 w-9 place-items-center rounded-full text-sm font-medium transition-colors
                  ${done ? "bg-spectrum-gradient text-white" : active ? "bg-spectrum-blue text-white" : "bg-ink-900/5 text-ink-500 dark:bg-white/10"}`}
              >
                {loading ? <Loader2 size={16} className="animate-spin" /> : done ? <Check size={16} /> : i + 1}
              </div>
              <span className={`text-xs ${active || done ? "text-ink-900 dark:text-white font-medium" : "text-ink-500"}`}>
                {step}
              </span>
            </div>
            {i < STEPS.length - 1 && (
              <div className={`flex-1 h-[2px] mx-2 rounded-full ${done ? "bg-spectrum-gradient" : "bg-ink-900/10 dark:bg-white/10"}`} />
            )}
          </div>
        );
      })}
    </div>
  );
}
