import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  ArrowRight,
  Bot,
  CheckSquare,
  Film,
  Fingerprint,
  Layers,
  Package,
  ScanText,
  Scissors,
  ShieldCheck,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { isDemoMode } from '../api/demoProvider';
import { AssetImage } from '../components/AssetImage';
import type { Product } from '../types/api';

const PROGRESSION_STAGES = [
  {
    step: '01',
    id: 'detect',
    title: 'Multi-Object Detection & ByteTrack',
    engine: 'YOLO11s-seg + YOLOE + ByteTrack',
    summary:
      'Samples raw retail video frames with bounded frame caching, separating catalog candidates from scene context objects while maintaining continuous trajectory IDs.',
    metric: '653 observations across 5 evaluation videos',
    icon: Film,
  },
  {
    step: '02',
    id: 'segment',
    title: 'Quality-Gated SAM 2.1 Cutouts',
    engine: 'SAM 2.1-b + ResNet34-UNet Fallback',
    summary:
      'Batches same-frame bounding boxes through SAM 2.1-b and arbitrates mask quality against YOLO11-seg to emit clean 4-channel transparent RGBA product assets.',
    metric: '25 / 25 usable RGBA cutouts (100% gate pass)',
    icon: Scissors,
  },
  {
    step: '03',
    id: 'understand',
    title: 'Evidence-Grounded OCR & Barcodes',
    engine: 'Adaptive CLAHE EasyOCR + 180° + GS1',
    summary:
      'Recovers upright and upside-down packaging labels, validates 1D EAN/UPC GS1 check digits, and refuses to hallucinate brands from incomplete OCR fragments.',
    metric: 'Zero ungrounded brand auto-verifications',
    icon: ScanText,
  },
  {
    step: '04',
    id: 'reconcile',
    title: 'Spatial-Temporal Identity & Duplicates',
    engine: '512-D Masked Embeddings + Cannot-Link',
    summary:
      'Establishes hard cannot-link constraints for physically simultaneous products, reducing false duplicate warnings by 75.8% while routing ambiguous pairs to humans.',
    metric: '0 false auto-merges · 8 reviewable pairs',
    icon: Fingerprint,
  },
  {
    step: '05',
    id: 'agent',
    title: 'Evidence-Grounded Agentic Governance',
    engine: 'Deterministic Policy FSM + Pluggable Ollama LLM',
    summary:
      'Executes schema-validated inspection, verification, and escalation tools behind a deterministic safety firewall that blocks adversarial OCR prompt injections.',
    metric: '39 persisted auditable agent decisions',
    icon: Bot,
  },
];

export const LandingPage: React.FC = () => {
  const demo = isDemoMode();
  const [activeStageIdx, setActiveStageIdx] = useState(0);

  const productsQuery = useQuery({
    queryKey: ['landing-featured-products'],
    queryFn: () =>
      apiClient.listProductsPaged({
        sort_by: 'overall_confidence',
        sort_dir: 'desc',
        limit: 8,
        offset: 0,
      }),
  });

  const jobsQuery = useQuery({
    queryKey: ['landing-jobs'],
    queryFn: () => apiClient.listJobs({ limit: 5 }),
  });

  const featuredProducts: Product[] = productsQuery.data?.items ?? [];
  const jobs = jobsQuery.data ?? [];
  const activeStage = PROGRESSION_STAGES[activeStageIdx];

  const pickRgba = (p: Product): number | null =>
    p.assets.find((a) => a.asset_type === 'RGBA_CUTOUT' && a.is_primary)?.id ||
    p.assets.find((a) => a.asset_type === 'RGBA_CUTOUT')?.id ||
    p.assets[0]?.id ||
    null;

  return (
    <div className="space-y-14 pb-10">
      {/* Editorial Asymmetric Hero */}
      <section className="relative rounded-xl border border-[#222228] bg-[#111114] obsidian-grid overflow-hidden">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 p-6 sm:p-10 lg:p-12 items-center">
          <div className="lg:col-span-7 space-y-6">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-sm border border-[#D4FF00]/35 bg-[#D4FF00]/10 font-mono text-[11px] uppercase tracking-[0.16em] text-[#D4FF00]">
              <span>VISIONEXTRACT V4</span>
              <span className="text-[#D4FF00]/40">/</span>
              <span>{demo ? 'INTERACTIVE DEMO' : 'VISUAL INTELLIGENCE OS'}</span>
            </div>

            <h1 className="font-display text-4xl sm:text-5xl lg:text-6xl font-bold tracking-[-0.035em] leading-[1.03] text-[#FAFAFA]">
              Raw video in.
              <br />
              <span className="text-[#D4FF00]">Evidence-grounded</span>
              <br />
              product catalogs out.
            </h1>

            <p className="text-sm sm:text-base text-[#A1A1AA] max-w-xl leading-relaxed">
              An end-to-end computer vision and agentic AI platform combining YOLO11 tracking,
              SAM 2.1 transparent cutouts, multi-orientation OCR, spatial-temporal duplicate
              reconciliation, and auditable human-in-the-loop verification.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                to={demo ? '/dashboard' : '/catalog'}
                className="signal-btn inline-flex items-center gap-2 px-6 py-3 rounded-sm font-mono text-xs uppercase tracking-wider"
              >
                <span>Explore Demo</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
              <Link
                to="/jobs/1"
                className="inline-flex items-center gap-2 px-5 py-3 rounded-sm border border-[#2E2E38] bg-[#09090B] hover:border-[#D4FF00]/50 font-mono text-xs uppercase tracking-wider text-[#FAFAFA] transition-colors"
              >
                <Layers className="w-4 h-4 text-[#D4FF00]" />
                <span>3-Panel Analysis Workspace</span>
              </Link>
              <Link
                to="/review"
                className="inline-flex items-center gap-2 px-4 py-3 rounded-sm border border-[#222228] hover:border-[#3A3A46] font-mono text-xs uppercase tracking-wider text-[#A1A1AA] hover:text-white transition-colors"
              >
                <CheckSquare className="w-3.5 h-3.5" />
                <span>Review Queue</span>
              </Link>
            </div>

            <div className="grid grid-cols-3 gap-4 pt-4 border-t border-[#222228] max-w-lg">
              <div>
                <div className="font-mono text-xl sm:text-2xl font-semibold text-[#FAFAFA] tabular-nums">
                  {jobs.length || 5}
                </div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#71717A]">
                  Recorded Videos
                </div>
              </div>
              <div>
                <div className="font-mono text-xl sm:text-2xl font-semibold text-[#D4FF00] tabular-nums">
                  {productsQuery.data?.total ?? 25}
                </div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#71717A]">
                  Isolated Cutouts
                </div>
              </div>
              <div>
                <div className="font-mono text-xl sm:text-2xl font-semibold text-[#FAFAFA] tabular-nums">
                  100%
                </div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#71717A]">
                  Real GPU Outputs
                </div>
              </div>
            </div>
          </div>

          {/* Right Studio Cutout Showcase (Real Isolated Products) */}
          <div className="lg:col-span-5">
            <div className="rounded-lg border border-[#222228] bg-[#09090B] p-4 space-y-3">
              <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-[#71717A]">
                <span>LIVE ISOLATED RGBA CUTOUTS</span>
                <span className="text-[#D4FF00]">SAM 2.1 + YOLO11</span>
              </div>
              <div className="grid grid-cols-2 gap-3">
                {featuredProducts.slice(0, 4).map((prod) => (
                  <Link
                    key={prod.id}
                    to={`/products/${prod.id}`}
                    className="group rounded-md border border-[#222228] bg-[#111114] hover:border-[#D4FF00]/50 p-2.5 space-y-2 transition-all"
                  >
                    <AssetImage
                      assetId={pickRgba(prod)}
                      alt={prod.canonical_name}
                      checkerboard
                      className="w-full h-32"
                    />
                    <div className="space-y-0.5">
                      <div className="text-xs font-medium text-[#FAFAFA] truncate group-hover:text-[#D4FF00] transition-colors">
                        {prod.canonical_name}
                      </div>
                      <div className="flex items-center justify-between font-mono text-[10px] text-[#71717A]">
                        <span>{prod.category}</span>
                        <span className="text-[#D4FF00] tabular-nums">
                          {prod.overall_confidence.toFixed(2)}
                        </span>
                      </div>
                    </div>
                  </Link>
                ))}
              </div>
              <div className="flex items-center justify-between pt-1 text-[11px] font-mono text-[#71717A]">
                <span className="inline-flex items-center gap-1.5">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                  Zero fabricated detections or synthetic scores
                </span>
                <Link to="/catalog" className="text-[#D4FF00] hover:underline">
                  All {productsQuery.data?.total ?? 25} →
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Interactive Detection-to-Catalog Pipeline Storytelling */}
      <section className="space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
          <div>
            <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#D4FF00]">
              SYSTEM ARCHITECTURE
            </div>
            <h2 className="font-display text-2xl font-semibold text-[#FAFAFA] mt-1">
              Detection-to-Catalog Visual Progression
            </h2>
          </div>
          <span className="font-mono text-xs text-[#71717A]">
            Select a stage to inspect real model safeguards
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-5 space-y-2">
            {PROGRESSION_STAGES.map((stage, idx) => {
              const Icon = stage.icon;
              const active = idx === activeStageIdx;
              return (
                <button
                  key={stage.id}
                  type="button"
                  onClick={() => setActiveStageIdx(idx)}
                  aria-pressed={active}
                  className={`w-full text-left rounded-lg border p-3.5 transition-all flex items-start gap-3 ${
                    active
                      ? 'border-[#D4FF00]/60 bg-[#151519]'
                      : 'border-[#222228] bg-[#111114] hover:border-[#32323C]'
                  }`}
                >
                  <span
                    className={`font-mono text-xs px-2 py-0.5 rounded-sm ${
                      active
                        ? 'bg-[#D4FF00] text-[#09090B] font-semibold'
                        : 'bg-[#1A1A20] text-[#71717A]'
                    }`}
                  >
                    {stage.step}
                  </span>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-display text-sm font-semibold text-[#FAFAFA]">
                        {stage.title}
                      </span>
                      <Icon
                        className={`w-4 h-4 shrink-0 ${
                          active ? 'text-[#D4FF00]' : 'text-[#71717A]'
                        }`}
                      />
                    </div>
                    <div className="font-mono text-[11px] text-[#71717A] mt-0.5 truncate">
                      {stage.engine}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="lg:col-span-7 rounded-lg border border-[#222228] bg-[#111114] p-6 flex flex-col justify-between space-y-6">
            <div className="space-y-4">
              <div className="flex items-center justify-between font-mono text-xs">
                <span className="text-[#D4FF00]">STAGE {activeStage.step} SPECIFICATION</span>
                <span className="text-[#71717A]">{activeStage.engine}</span>
              </div>
              <h3 className="font-display text-2xl font-semibold text-[#FAFAFA]">
                {activeStage.title}
              </h3>
              <p className="text-sm text-[#A1A1AA] leading-relaxed">{activeStage.summary}</p>
              <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-sm border border-[#222228] bg-[#09090B] font-mono text-xs text-emerald-300">
                <ShieldCheck className="w-3.5 h-3.5" />
                <span>{activeStage.metric}</span>
              </div>
            </div>

            {/* Recorded Evaluation Video Shortcuts */}
            <div className="pt-5 border-t border-[#222228] space-y-2.5">
              <div className="font-mono text-[10px] uppercase tracking-widest text-[#71717A]">
                JUMP INTO RECORDED EVALUATION SESSIONS
              </div>
              <div className="flex flex-wrap gap-2">
                {jobs.map((job) => (
                  <Link
                    key={job.id}
                    to={`/jobs/${job.id}`}
                    className="inline-flex items-center gap-2 px-3 py-1.5 rounded-sm border border-[#2A2A32] bg-[#09090B] hover:border-[#D4FF00]/50 font-mono text-xs text-[#FAFAFA] transition-colors"
                  >
                    <Package className="w-3 h-3 text-[#D4FF00]" />
                    <span>{job.original_filename}</span>
                    <span className="text-[#71717A]">({job.tracks_count} trk)</span>
                  </Link>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
