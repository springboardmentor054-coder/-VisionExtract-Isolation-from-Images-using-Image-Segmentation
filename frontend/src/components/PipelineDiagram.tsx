import React, { useState } from 'react';
import {
  Bot,
  CheckSquare,
  Download,
  Film,
  Fingerprint,
  Info,
  Layers,
  ScanText,
  Scissors,
  Sparkles,
} from 'lucide-react';

interface PipelineStageSpec {
  id: string;
  title: string;
  shortDesc: string;
  modelOrEngine: string;
  detail: string;
  icon: React.FC<{ className?: string }>;
}

const PIPELINE_STAGES: PipelineStageSpec[] = [
  {
    id: 'upload',
    title: 'Upload & Validate',
    shortDesc: 'MP4/MOV/AVI/MKV',
    modelOrEngine: 'VideoProcessingService + Security',
    detail:
      'Streams video chunks (up to 500 MB), verifies binary container magic bytes, validates OpenCV decode integrity, computes SHA-256 hash to prevent duplicates, and queues a PersistentVideoWorker job.',
    icon: Film,
  },
  {
    id: 'detection',
    title: 'Detection',
    shortDesc: 'YOLOv8',
    modelOrEngine: 'YOLOv8n-seg / SKU-110K Fine-tuned',
    detail:
      'Runs YOLO object detection across sampled video frames with confidence filtering and configurable retail-shelf vs. COCO vocabulary modes.',
    icon: Sparkles,
  },
  {
    id: 'tracking',
    title: 'Tracking',
    shortDesc: 'ByteTrack IDs',
    modelOrEngine: 'Ultralytics ByteTrack',
    detail:
      'Associates detections across frames using high- and low-confidence box association to maintain continuous track IDs and frame-quality metrics.',
    icon: Layers,
  },
  {
    id: 'segmentation',
    title: 'Segmentation',
    shortDesc: 'Hybrid U-Net',
    modelOrEngine: 'ResNet34-UNet (Val IoU 0.6299) + YOLOv8-seg',
    detail:
      'Cross-checks ResNet34-UNet saliency with YOLO instance support, refines foreground boundaries via OpenCV Guided Filter, and flags IoU disagreement (< 0.55) instead of blindly blending masks.',
    icon: Scissors,
  },
  {
    id: 'ocr',
    title: 'OCR & Color',
    shortDesc: 'EasyOCR + LAB',
    modelOrEngine: 'ProductUnderstandingEngine',
    detail:
      'Enhances packaging crops via LAB-space CLAHE + 2x upscaling, runs EasyOCR and QR decoding, and extracts grounded brand/quantity/color attributes (explicitly preserving "unknown" when unreadable).',
    icon: ScanText,
  },
  {
    id: 'identity',
    title: 'Identity Match',
    shortDesc: '512-D ResNet34',
    modelOrEngine: 'ProductIdentityEngine',
    detail:
      'Computes L2-normalized 512-D embeddings, 24-bin LAB color histograms, and spatio-temporal velocity vetoes to merge fragmented tracks or escalate ambiguous duplicate candidates.',
    icon: Fingerprint,
  },
  {
    id: 'agent',
    title: 'Agent Decisions',
    shortDesc: 'Bounded FSM',
    modelOrEngine: 'ProductExtractionAgent',
    detail:
      'Inspects evidence snapshots and selects bounded corrective actions (select_alternative_frame, retry_segmentation at 384px, rerun_ocr, flag_conflicts) before accepting or escalating.',
    icon: Bot,
  },
  {
    id: 'review',
    title: 'Human Review',
    shortDesc: 'HTTP 409 Safe',
    modelOrEngine: 'ReviewWorkbench + Optimistic Locking',
    detail:
      'Human reviewers verify escalated products and ambiguous duplicates, editing attributes with expected_version concurrency protection while keeping initial AI predictions intact.',
    icon: CheckSquare,
  },
  {
    id: 'export',
    title: 'Catalog Export',
    shortDesc: 'JSON / CSV / ZIP',
    modelOrEngine: 'Catalog Exports API',
    detail:
      'Streams approved or scoped catalog records cleanly as structured JSON, tabular CSV, or ZIP packages containing transparent RGBA PNG cutouts and manifest metadata.',
    icon: Download,
  },
];

export const PipelineDiagram: React.FC = () => {
  const [activeId, setActiveId] = useState<string>('agent');
  const activeStage = PIPELINE_STAGES.find((s) => s.id === activeId) || PIPELINE_STAGES[0];

  return (
    <section className="glass-panel rounded-xl p-5 space-y-4" aria-label="System processing pipeline">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-white">
            VisionExtract Autonomous Processing Architecture
          </h2>
          <p className="text-xs text-slate-400">
            Interactive reference blueprint — click any stage to inspect models, safeguards, and outputs. (Live per-job progress is tracked separately on active jobs.)
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-1 rounded-full bg-violet-500/15 text-violet-300 border border-violet-500/30 self-start">
          <Info className="w-3 h-3" /> Architecture Overview
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-9 gap-2">
        {PIPELINE_STAGES.map((stage, idx) => {
          const Icon = stage.icon;
          const isSelected = stage.id === activeStage.id;
          return (
            <button
              key={stage.id}
              type="button"
              onClick={() => setActiveId(stage.id)}
              aria-pressed={isSelected}
              className={`relative text-left rounded-lg p-3 border transition-all ${
                isSelected
                  ? 'border-blue-400 bg-blue-500/15 shadow-lg shadow-blue-500/10'
                  : 'border-slate-800 bg-[#070B14]/80 hover:border-slate-600'
              }`}
            >
              <div className="flex items-center justify-between mb-1.5">
                <Icon className={`w-4 h-4 ${isSelected ? 'text-blue-300' : 'text-slate-400'}`} />
                <span className="font-mono text-[10px] text-slate-500">0{idx + 1}</span>
              </div>
              <div className="text-xs font-semibold text-white leading-tight">{stage.title}</div>
              <div className="text-[10px] text-slate-400 mt-0.5 truncate">{stage.shortDesc}</div>
            </button>
          );
        })}
      </div>

      <div className="rounded-lg border border-slate-800 bg-[#070B14]/90 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-semibold text-white">{activeStage.title}</span>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-blue-300 border border-slate-700">
              {activeStage.modelOrEngine}
            </span>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">{activeStage.detail}</p>
        </div>
      </div>
    </section>
  );
};
