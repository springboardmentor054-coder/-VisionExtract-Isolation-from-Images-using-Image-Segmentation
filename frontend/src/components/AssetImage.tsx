import React, { useState } from 'react';
import { ImageOff } from 'lucide-react';
import { getSafeAssetFileUrl } from '../api/client';

interface AssetImageProps {
  assetId?: number | null;
  alt: string;
  checkerboard?: boolean;
  className?: string;
}

export const AssetImage: React.FC<AssetImageProps> = ({
  assetId,
  alt,
  checkerboard = false,
  className = 'w-full h-44',
}) => {
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const src = getSafeAssetFileUrl(assetId);

  if (!src || failed) {
    return (
      <div
        className={`flex flex-col items-center justify-center rounded-lg border border-slate-800 bg-slate-900/70 text-slate-500 text-xs gap-1.5 ${className}`}
      >
        <ImageOff className="w-5 h-5 text-slate-600" />
        <span>No asset image</span>
      </div>
    );
  }

  return (
    <div
      className={`relative overflow-hidden rounded-lg border border-slate-800 flex items-center justify-center ${
        checkerboard ? 'checkerboard-bg' : 'bg-slate-950'
      } ${className}`}
    >
      {!loaded && (
        <div className="absolute inset-0 bg-slate-900 animate-pulse" aria-hidden="true" />
      )}
      <img
        src={src}
        alt={alt}
        loading="lazy"
        onLoad={() => setLoaded(true)}
        onError={() => setFailed(true)}
        className={`max-h-full max-w-full object-contain transition-opacity duration-200 ${
          loaded ? 'opacity-100' : 'opacity-0'
        }`}
      />
    </div>
  );
};
