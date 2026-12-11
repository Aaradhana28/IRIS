import { useRef, useState } from "react";

export default function BeforeAfterSlider({ beforeSrc, afterSrc, beforeLabel = "Before", afterLabel = "After" }) {
  const [pos, setPos] = useState(50);
  const containerRef = useRef(null);
  const dragging = useRef(false);

  const updateFromClientX = (clientX) => {
    const rect = containerRef.current.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPos(Math.min(100, Math.max(0, pct)));
  };

  return (
    <div
      ref={containerRef}
      className="relative w-full aspect-video rounded-xl2 overflow-hidden shadow-glass-lg select-none touch-none"
      onMouseDown={(e) => {
        dragging.current = true;
        updateFromClientX(e.clientX);
      }}
      onMouseMove={(e) => dragging.current && updateFromClientX(e.clientX)}
      onMouseUp={() => (dragging.current = false)}
      onMouseLeave={() => (dragging.current = false)}
      onTouchStart={(e) => updateFromClientX(e.touches[0].clientX)}
      onTouchMove={(e) => updateFromClientX(e.touches[0].clientX)}
    >
      <img src={afterSrc} alt={afterLabel} className="absolute inset-0 w-full h-full object-cover" draggable={false} />
      <img
        src={beforeSrc}
        alt={beforeLabel}
        draggable={false}
        className="absolute inset-0 w-full h-full object-cover"
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
      />

      <div className="absolute top-0 bottom-0" style={{ left: `${pos}%` }}>
        <div className="absolute -translate-x-1/2 h-full w-[2px] bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.15)]" />
        <div className="absolute -translate-x-1/2 -translate-y-1/2 top-1/2 grid h-9 w-9 place-items-center rounded-full bg-white shadow-glass-lg cursor-ew-resize">
          <div className="h-3 w-3 rounded-full bg-spectrum-gradient" />
        </div>
      </div>

      <span className="absolute top-3 left-3 px-2.5 py-1 rounded-full text-xs font-medium bg-black/60 text-white backdrop-blur">
        {beforeLabel}
      </span>
      <span className="absolute top-3 right-3 px-2.5 py-1 rounded-full text-xs font-medium bg-black/60 text-white backdrop-blur">
        {afterLabel}
      </span>
    </div>
  );
}
