import React, { useState } from 'react';
import { ImageOff, ZoomIn, ZoomOut } from 'lucide-react';
import { getSafeAssetFileUrl } from '../api/client';

interface ImageCompareSliderProps {
  beforeAssetId?: number | null;
  afterAssetId?: number | null;
  beforeLabel?: string;
  afterLabel?: string;
}

export const ImageCompareSlider: React.FC<ImageCompareSliderProps> = ({
  beforeAssetId,
  afterAssetId,
  beforeLabel = 'Original Crop',
  afterLabel = 'RGBA Cutout',
}) => {
  const [splitPercent, setSplitPercent] = useState(50);
  const [zoom, setZoom] = useState(1);

  const beforeUrl = getSafeAssetFileUrl(beforeAssetId);
  const afterUrl = getSafeAssetFileUrl(afterAssetId);

  if (!beforeUrl || !afterUrl) {
    return (
      <div className="rounded-xl border border-slate-800 bg-[#070B14]/70 h-64 flex flex-col items-center justify-center text-xs text-slate-500 gap-2">
        <ImageOff className="w-5 h-5 text-slate-600" />
        <span>Both original crop and extracted RGBA assets are required for interactive comparison.</span>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-[#0D1322] p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-white">Before / After Extraction Comparison</span>
          <span className="font-mono text-slate-400">
            ({beforeLabel} vs. {afterLabel})
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            aria-label="Zoom out image comparison"
            onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
            className="p-1.5 rounded border border-slate-700 hover:bg-slate-800 text-slate-300"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="font-mono text-[11px] text-slate-300 w-10 text-center tabular-nums">
            {zoom.toFixed(2)}x
          </span>
          <button
            type="button"
            aria-label="Zoom in image comparison"
            onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
            className="p-1.5 rounded border border-slate-700 hover:bg-slate-800 text-slate-300"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="relative h-72 w-full overflow-hidden rounded-lg border border-slate-800 checkerboard-bg select-none">
        {/* After image (RGBA cutout over checkerboard) */}
        <img
          src={afterUrl}
          alt={afterLabel}
          style={{ transform: `scale(${zoom})` }}
          className="absolute inset-0 w-full h-full object-contain transition-transform duration-150"
        />
        {/* Before image clipped to splitPercent */}
        <div
          className="absolute inset-0 overflow-hidden bg-slate-950"
          style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
        >
          <img
            src={beforeUrl}
            alt={beforeLabel}
            style={{ transform: `scale(${zoom})` }}
            className="w-full h-full object-contain transition-transform duration-150"
          />
        </div>
        {/* Divider handle line */}
        <div
          className="absolute inset-y-0 w-0.5 bg-blue-400 shadow-[0_0_8px_rgba(59,130,246,0.9)] pointer-events-none"
          style={{ left: `${splitPercent}%` }}
        />
        <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/70 text-[10px] font-medium text-slate-200">
          {beforeLabel}
        </span>
        <span className="absolute top-2 right-2 px-2 py-0.5 rounded bg-black/70 text-[10px] font-medium text-blue-300">
          {afterLabel}
        </span>
      </div>

      <div className="flex items-center gap-3">
        <span className="text-[11px] text-slate-400">Split</span>
        <input
          type="range"
          min={0}
          max={100}
          value={splitPercent}
          onChange={(e) => setSplitPercent(Number(e.target.value))}
          aria-label="Before after comparison split slider"
          className="flex-1 accent-blue-500 cursor-ew-resize"
        />
        <span className="font-mono text-[11px] text-slate-300 w-9 text-right tabular-nums">
          {splitPercent}%
        </span>
      </div>
    </div>
  );
};
