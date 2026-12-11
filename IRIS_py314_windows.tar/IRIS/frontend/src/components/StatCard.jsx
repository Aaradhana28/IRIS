export default function StatCard({ label, value, unit, icon: Icon, accent = "blue" }) {
  const accentClasses = {
    blue: "text-spectrum-blue bg-spectrum-blue/10",
    amber: "text-spectrum-amber bg-spectrum-amber/10",
    ink: "text-ink-700 bg-ink-900/5",
  };

  return (
    <div className="glass rounded-xl2 shadow-glass p-5 flex items-start justify-between">
      <div>
        <p className="text-xs font-medium text-ink-500 uppercase tracking-wide">{label}</p>
        <p className="mt-1 font-mono text-2xl font-semibold text-ink-900 dark:text-white">
          {value}
          {unit && <span className="text-sm text-ink-500 ml-1">{unit}</span>}
        </p>
      </div>
      {Icon && (
        <span className={`grid h-10 w-10 place-items-center rounded-xl ${accentClasses[accent]}`}>
          <Icon size={18} />
        </span>
      )}
    </div>
  );
}
