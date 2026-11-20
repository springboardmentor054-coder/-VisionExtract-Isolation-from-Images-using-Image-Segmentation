import React, { useState } from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Clock,
  ImageOff,
  Layers,
  ShieldAlert,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { getSafeAssetFileUrl } from '../api/client';
import type {
  AgentExecutionLog,
  Product,
  ProductAsset,
  ProductObservation,
  SegmentationQualityGateStatus,
} from '../types/api';
import { AssetImage } from './AssetImage';
import { ImageCompareSlider } from './ImageCompareSlider';
import { ReviewStatusBadge, SignalMeter } from './StatusBadge';

interface ExtractionEvidenceGalleryProps {
  title?: string;
  product?: Product | null;
  observation?: ProductObservation | null;
  assets: ProductAsset[];
  agentLogs?: AgentExecutionLog[];
  frameWidth?: number | null;
  frameHeight?: number | null;
}

const GATE_BADGES: Record<
  SegmentationQualityGateStatus,
  { label: string; className: string; icon: React.ReactNode }
> = {
  CATALOG_READY: {
    label: 'CATALOG_READY',
    className: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
    icon: <CheckCircle2 className="w-3.5 h-3.5" />,
  },
  NEEDS_REVIEW: {
    label: 'NEEDS_REVIEW',
    className: 'border-amber-500/40 bg-amber-500/15 text-amber-300',
    icon: <AlertTriangle className="w-3.5 h-3.5" />,
  },
  EXTRACTION_FAILED: {
    label: 'EXTRACTION_FAILED',
    className: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    icon: <ShieldAlert className="w-3.5 h-3.5" />,
  },
};

export const ExtractionEvidenceGallery: React.FC<ExtractionEvidenceGalleryProps> = ({
  title = 'Extraction Evidence Gallery',
  product,
  observation,
  assets,
  agentLogs = [],
  frameWidth,
  frameHeight,
}) => {
  const [sourceZoom, setSourceZoom] = useState(1);

  const pickAsset = (type: ProductAsset['asset_type']) =>
    assets.find((a) => a.asset_type === type && a.is_primary) ||
    assets.find((a) => a.asset_type === type);

  const sourceFrameAsset = pickAsset('SOURCE_FRAME');
  const cropAsset = pickAsset('ORIGINAL_CROP');
  const maskAsset = pickAsset('SEGMENTATION_MASK');
  const rgbaAsset = pickAsset('RGBA_CUTOUT');

  const summary = (product?.quality_summary_json ?? {}) as Record<string, unknown>;
  const gateDetails = (summary.quality_gate ?? {}) as Record<string, unknown>;
  const rawGateStatus =
    (summary.quality_gate_status as SegmentationQualityGateStatus | undefined) ||
    (observation?.mask_is_valid === false
      ? 'EXTRACTION_FAILED'
      : observation?.needs_review
      ? 'NEEDS_REVIEW'
      : 'NEEDS_REVIEW');
  const gateBadge = GATE_BADGES[rawGateStatus] ?? GATE_BADGES.NEEDS_REVIEW;

  const sourceFrameUrl = getSafeAssetFileUrl(sourceFrameAsset?.id);
  const srcW = sourceFrameAsset?.width || frameWidth || 1280;
  const srcH = sourceFrameAsset?.height || frameHeight || 576;

  const coverage =
    typeof gateDetails.mask_coverage_ratio === 'number'
      ? gateDetails.mask_coverage_ratio
      : observation?.mask_coverage_ratio ?? null;
  const borderLeak =
    typeof gateDetails.border_leakage_ratio === 'number'
      ? gateDetails.border_leakage_ratio
      : null;
  const gateReasons = Array.isArray(gateDetails.reasons)
    ? (gateDetails.reasons as string[])
    : [];

  return (
    <div className="glass-panel rounded-2xl p-5 space-y-5" data-testid="extraction-evidence-gallery">
      {/* Header & Quality Gate Status */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-white">{title}</h2>
            <span
              data-testid="quality-gate-badge"
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${gateBadge.className}`}
            >
              {gateBadge.icon}
              Gate: {gateBadge.label}
            </span>
            {product && <ReviewStatusBadge status={product.review_status} />}
          </div>
          <div className="flex flex-wrap items-center gap-3 mt-1.5 text-[11px] text-slate-400 font-mono">
            {observation ? (
              <>
                <span className="inline-flex items-center gap-1">
                  <Clock className="w-3 h-3 text-slate-500" />
                  Frame #{observation.frame_index} · t={observation.timestamp_sec.toFixed(2)}s
                </span>
                <span>Track #{observation.track_id ?? '—'}</span>
                <span>Class: {observation.coco_class_name}</span>
                <span>
                  BBox [{Math.round(observation.bbox_x1)},{Math.round(observation.bbox_y1)}→
                  {Math.round(observation.bbox_x2)},{Math.round(observation.bbox_y2)}]
                </span>
              </>
            ) : (
              <span>No representative observation linked</span>
            )}
          </div>
        </div>
        <div className="text-[11px] text-slate-400 bg-slate-900/70 border border-slate-800 rounded-lg px-2.5 py-1.5">
          Heuristic stage telemetry — not calibrated probabilities
        </div>
      </div>

      {/* Quality Gate Breakdown Banner */}
      {gateReasons.length > 0 && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200 space-y-1">
          <div className="font-semibold text-amber-100">Quality Gate Findings</div>
          <ul className="list-disc list-inside space-y-0.5 text-[11px]">
            {gateReasons.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Four Real Artifact Cards: Source Frame + BBox, Crop, Mask, RGBA */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {/* 1. Source Frame with Real BBox Overlay */}
        <div className="rounded-xl border border-slate-800 bg-[#070B14] p-3 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">Source Frame + BBox</span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                aria-label="Zoom out source frame"
                onClick={() => setSourceZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
                className="p-1 rounded border border-slate-700 text-slate-300 hover:text-white"
              >
                <ZoomOut className="w-3 h-3" />
              </button>
              <span className="font-mono text-[10px] text-slate-400 w-9 text-center">
                {sourceZoom.toFixed(2)}x
              </span>
              <button
                type="button"
                aria-label="Zoom in source frame"
                onClick={() => setSourceZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
                className="p-1 rounded border border-slate-700 text-slate-300 hover:text-white"
              >
                <ZoomIn className="w-3 h-3" />
              </button>
            </div>
          </div>
          <div className="relative h-48 rounded-lg bg-[#04070E] border border-slate-800 overflow-hidden flex items-center justify-center">
            {sourceFrameUrl ? (
              <div
                className="relative w-full h-full transition-transform duration-150"
                style={{ transform: `scale(${sourceZoom})` }}
              >
                <img
                  src={sourceFrameUrl}
                  alt="Source video frame"
                  className="w-full h-full object-contain"
                />
                {observation && srcW > 0 && srcH > 0 && (
                  <svg
                    viewBox={`0 0 ${srcW} ${srcH}`}
                    preserveAspectRatio="xMidYMid meet"
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  >
                    <rect
                      x={observation.bbox_x1}
                      y={observation.bbox_y1}
                      width={Math.max(2, observation.bbox_x2 - observation.bbox_x1)}
                      height={Math.max(2, observation.bbox_y2 - observation.bbox_y1)}
                      fill="rgba(34, 211, 238, 0.12)"
                      stroke="#22d3ee"
                      strokeWidth={Math.max(2, srcW * 0.004)}
                    />
                  </svg>
                )}
              </div>
            ) : (
              <div className="flex flex-col items-center gap-1.5 text-slate-500 text-xs">
                <ImageOff className="w-5 h-5" />
                <span>Source frame unavailable</span>
              </div>
            )}
          </div>
        </div>

        {/* 2. Cropped Object */}
        <div className="rounded-xl border border-slate-800 bg-[#070B14] p-3 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">Original Crop</span>
            <span className="font-mono text-[10px] text-slate-400">
              {cropAsset ? `${cropAsset.width}×${cropAsset.height}` : '—'}
            </span>
          </div>
          <AssetImage assetId={cropAsset?.id} alt="Original object crop" className="w-full h-48" />
        </div>

        {/* 3. Segmentation Mask */}
        <div className="rounded-xl border border-slate-800 bg-[#070B14] p-3 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">Segmentation Mask</span>
            <span className="font-mono text-[10px] text-slate-400">
              {coverage !== null ? `Cov ${(coverage * 100).toFixed(1)}%` : '—'}
            </span>
          </div>
          <AssetImage assetId={maskAsset?.id} alt="Segmentation mask" className="w-full h-48" />
        </div>

        {/* 4. RGBA Cutout */}
        <div className="rounded-xl border border-slate-800 bg-[#070B14] p-3 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">Transparent RGBA Cutout</span>
            <span className="font-mono text-[10px] text-slate-400">
              {rgbaAsset ? `${rgbaAsset.width}×${rgbaAsset.height}` : '—'}
            </span>
          </div>
          <AssetImage
            assetId={rgbaAsset?.id}
            alt="Transparent RGBA cutout"
            checkerboard
            className="w-full h-48"
          />
        </div>
      </div>

      {/* Interactive Crop vs. RGBA Comparison Slider */}
      <ImageCompareSlider
        beforeAssetId={cropAsset?.id}
        afterAssetId={rgbaAsset?.id}
        beforeLabel="Original Crop"
        afterLabel="RGBA Cutout"
      />

      {/* Quality Gate Signals & Agent Actions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl border border-slate-800 bg-[#070B14] p-4 space-y-2.5">
          <div className="text-xs font-semibold text-white">Observation & Segmentation Signals</div>
          {observation ? (
            <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
              <SignalMeter label="Sharpness" value={observation.sharpness_score} />
              <SignalMeter label="Exposure" value={observation.exposure_score} />
              <SignalMeter label="Non-Truncation" value={observation.truncation_score} />
              <SignalMeter label="Visibility" value={observation.visibility_score} />
              <SignalMeter
                label="Seg Agreement IoU"
                value={observation.segmentation_iou_agreement ?? 0}
              />
              <SignalMeter label="Mask Coverage" value={coverage ?? 0} />
              <div className="col-span-2 flex flex-wrap gap-3 pt-1 text-[11px] font-mono text-slate-400">
                <span>
                  Mask Valid:{' '}
                  <strong
                    className={
                      observation.mask_is_valid ? 'text-emerald-300' : 'text-rose-300'
                    }
                  >
                    {observation.mask_is_valid === null
                      ? 'unknown'
                      : observation.mask_is_valid
                      ? 'Yes'
                      : 'No'}
                  </strong>
                </span>
                <span>
                  Border Leak Proxy:{' '}
                  <strong className="text-slate-200">
                    {borderLeak !== null ? `${(borderLeak * 100).toFixed(1)}%` : '—'}
                  </strong>
                </span>
                <span>
                  Area Ratio:{' '}
                  <strong className="text-slate-200">
                    {(observation.visible_area_ratio * 100).toFixed(2)}%
                  </strong>
                </span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-500">No observation telemetry recorded.</div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#070B14] p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-white">
            <Bot className="w-3.5 h-3.5 text-cyan-400" />
            <span>Agent Actions ({agentLogs.length})</span>
          </div>
          {agentLogs.length === 0 ? (
            <div className="text-xs text-slate-500">
              No autonomous agent steps recorded for this candidate yet.
            </div>
          ) : (
            <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
              {agentLogs.map((log) => (
                <div
                  key={log.id}
                  className="rounded-lg border border-slate-800/90 bg-[#0D1322] px-2.5 py-2 text-[11px]"
                >
                  <div className="flex items-center justify-between gap-2 font-mono">
                    <span className="text-cyan-300 font-semibold">
                      #{log.step_index} {log.selected_action}
                    </span>
                    <span className={log.succeeded ? 'text-emerald-400' : 'text-rose-400'}>
                      {log.state_after} · {log.duration_ms.toFixed(1)}ms
                    </span>
                  </div>
                  <div className="text-slate-400 mt-0.5 line-clamp-2">{log.decision_reason}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
