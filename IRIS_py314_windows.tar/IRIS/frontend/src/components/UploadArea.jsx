import { useCallback, useRef, useState } from "react";
import { motion } from "framer-motion";
import { UploadCloud, Image as ImageIcon } from "lucide-react";

export default function UploadArea({ onFile, busy }) {
  const [dragOver, setDragOver] = useState(false);
  const [preview, setPreview] = useState(null);
  const inputRef = useRef(null);

  const handleFile = useCallback(
    (file) => {
      if (!file) return;
      setPreview(URL.createObjectURL(file));
      onFile(file);
    },
    [onFile]
  );

  const onDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    handleFile(file);
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={onDrop}
      onClick={() => inputRef.current?.click()}
      className={`glass rounded-xl2 shadow-glass cursor-pointer transition-all duration-200 p-10
        flex flex-col items-center justify-center text-center gap-3 min-h-[280px]
        border-2 border-dashed ${dragOver ? "border-spectrum-blue scale-[1.01]" : "border-ink-300/60"}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp"
        className="hidden"
        onChange={(e) => handleFile(e.target.files?.[0])}
      />

      {preview ? (
        <img src={preview} alt="Selected IR upload preview" className="max-h-48 rounded-lg shadow-glass object-contain" />
      ) : (
        <span className="grid h-16 w-16 place-items-center rounded-2xl bg-spectrum-gradient-soft text-spectrum-blue">
          <UploadCloud size={28} />
        </span>
      )}

      <div>
        <p className="font-display font-semibold text-ink-900 dark:text-white">
          {busy ? "Uploading..." : preview ? "Replace image" : "Drop an infrared image here"}
        </p>
        <p className="text-sm text-ink-500 mt-1 flex items-center justify-center gap-1.5">
          <ImageIcon size={14} /> PNG, JPG, TIFF or BMP &middot; up to 25MB
        </p>
      </div>
    </motion.div>
  );
}
