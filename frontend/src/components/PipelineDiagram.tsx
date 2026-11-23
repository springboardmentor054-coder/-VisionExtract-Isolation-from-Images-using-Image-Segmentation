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
    modelOrEngine: 'VideoProcessingService + BoundedFrameCache',
    detail:
      'Streams video chunks (up to 500 MB), verifies binary container magic bytes, validates OpenCV decode integrity, retains sampled frames in a bounded cache, and computes SHA-256 hashes.',
    icon: Film,
  },
  {
    id: 'detection',
    title: 'Detection',
    shortDesc: 'YOLO11 + YOLOE',
    modelOrEngine: 'YOLO11s-seg + Open-Vocab YOLOE Fallback',
    detail:
      'Runs YOLO11 instance segmentation across sampled video frames with confidence filtering and open-vocabulary YOLOE recovery for non-COCO retail items.',
    icon: Sparkles,
  },
  {
    id: 'tracking',
    title: 'Tracking',
    shortDesc: 'ByteTrack IDs',
    modelOrEngine: 'Ultralytics ByteTrack',
    detail:
      'Associates detections across frames using Kalman motion prediction to maintain continuous track IDs, co-occurrence graphs, and frame-quality metrics.',
    icon: Layers,
  },
  {
    id: 'segmentation',
    title: 'Segmentation',
    shortDesc: 'SAM 2.1 + U-Net',
    modelOrEngine: 'SAM 2.1-b Batched + ResNet34-UNet Fallback',
    detail:
      'Batches same-frame ROIs through SAM 2.1-b, arbitrates mask quality against YOLO11-seg, skips redundant U-Net passes when masks agree, and flags low-IoU disagreements.',
    icon: Scissors,
  },
  {
    id: 'ocr',
    title: 'OCR & Color',
    shortDesc: 'EasyOCR + GS1',
    modelOrEngine: 'ProductUnderstandingEngine',
    detail:
      'Applies adaptive CLAHE preprocessing, 0°/180° multi-orientation EasyOCR, and 1D EAN/UPC GS1 Modulo-10 barcode verification while rejecting incomplete OCR fragments.',
    icon: ScanText,
  },
  {
    id: 'identity',
    title: 'Identity Match',
    shortDesc: '512-D + Cannot-Link',
    modelOrEngine: 'ProductIdentityEngine',
    detail:
      'Computes foreground-masked 512-D embeddings, LAB color histograms, and spatial-temporal cannot-link constraints to prevent false merges of simultaneous objects.',
    icon: Fingerprint,
  },
  {
    id: 'agent',
    title: 'Agent Decisions',
    shortDesc: 'Policy + Ollama',
    modelOrEngine: 'ProductExtractionAgent',
    detail:
      'Executes 8 schema-validated tools via deterministic Policy FSM or pluggable local Ollama LLM with adversarial OCR prompt-injection blocking and automatic fallback.',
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
    <section
      className="obsidian-panel rounded-lg p-5 space-y-4"
      aria-label="System processing pipeline"
    >
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="font-display text-sm font-semibold text-white">
            VisionExtract Autonomous Processing Architecture
          </h2>
          <p className="text-xs text-[#71717A]">
            Interactive reference blueprint — click any stage to inspect models, safeguards, and outputs.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider px-2.5 py-1 rounded-sm bg-[#D4FF00]/10 text-[#D4FF00] border border-[#D4FF00]/30 self-start">
          <Info className="w-3 h-3" /> V4 Pipeline Blueprint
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
              className={`relative text-left rounded-md p-3 border transition-all ${
                isSelected
                  ? 'border-[#D4FF00] bg-[#18181D]'
                  : 'border-[#222228] bg-[#0C0C0F] hover:border-[#3A3A46]'
              }`}
            >
              <div className="flex items-center justify-between mb-1.5">
                <Icon className={`w-4 h-4 ${isSelected ? 'text-[#D4FF00]' : 'text-[#71717A]'}`} />
                <span className="font-mono text-[10px] text-[#71717A]">0{idx + 1}</span>
              </div>
              <div className="text-xs font-semibold text-white leading-tight">{stage.title}</div>
              <div className="font-mono text-[10px] text-[#71717A] mt-0.5 truncate">
                {stage.shortDesc}
              </div>
            </button>
          );
        })}
      </div>

      <div className="rounded-md border border-[#222228] bg-[#0C0C0F] p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-display text-sm font-semibold text-white">
              {activeStage.title}
            </span>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded-sm bg-[#18181D] text-[#D4FF00] border border-[#2A2A32]">
              {activeStage.modelOrEngine}
            </span>
          </div>
          <p className="text-xs text-[#A1A1AA] leading-relaxed">{activeStage.detail}</p>
        </div>
      </div>
    </section>
  );
};
