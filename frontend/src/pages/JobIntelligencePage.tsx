import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  ArrowLeft,
  ArrowRightLeft,
  Bot,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Fingerprint,
  Layers,
  Package,
  ScanText,
  Scissors,
  ShieldCheck,
} from 'lucide-react';
import { apiClient, getSafeJobVideoUrl } from '../api/client';
import { AssetImage } from '../components/AssetImage';
import { PageHeader } from '../components/DesignSystem';
import { ErrorBanner } from '../components/ErrorBanner';
import { ExtractionEvidenceGallery } from '../components/ExtractionEvidenceGallery';
import { JobStatusBadge, ReviewStatusBadge, SignalMeter } from '../components/StatusBadge';
import { useToast } from '../components/ToastContext';
import {
  VideoOverlayCanvas,
  findSynchronizedSampledFrame,
} from '../components/VideoOverlayCanvas';
import { useReviewerSession } from '../context/ReviewerSessionContext';
import type { ProductObservation } from '../types/api';

export const JobIntelligencePage: React.FC = () => {
  const { jobId } = useParams();
  const id = Number(jobId);
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const { operatorLabel } = useReviewerSession();

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const [containerSize, setContainerSize] = useState({ width: 0, height: 0 });
  const [videoNaturalSize, setVideoNaturalSize] = useState({ width: 0, height: 0 });
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [showContextObjects, setShowContextObjects] = useState(true);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [selectedObsId, setSelectedObsId] = useState<number | null>(null);
  const [centerMode, setCenterMode] = useState<'video' | 'segmentation'>('video');

  // Reset selections when switching video jobs
  useEffect(() => {
    setSelectedTrackId(null);
    setSelectedObsId(null);
    setCurrentTimeSec(0);
  }, [id]);

  const allJobsQuery = useQuery({
    queryKey: ['workspace-all-jobs'],
    queryFn: () => apiClient.listJobs({ limit: 12 }),
  });

  const summaryQuery = useQuery({
    queryKey: ['job-summary', id],
    queryFn: () => apiClient.getJobSummary(id),
    enabled: Number.isFinite(id),
  });

  const obsQuery = useQuery({
    queryKey: ['job-observations-all', id],
    queryFn: () => apiClient.getJobObservations(id, false, 1500),
    enabled: Number.isFinite(id),
  });

  const assetsQuery = useQuery({
    queryKey: ['job-assets-all', id],
    queryFn: () => apiClient.getJobAssets(id, 1500),
    enabled: Number.isFinite(id),
  });

  const agentQuery = useQuery({
    queryKey: ['job-agent-history', id],
    queryFn: () => apiClient.getJobAgentHistory(id),
    enabled: Number.isFinite(id),
  });

  useEffect(() => {
    const el = stageRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      setContainerSize({ width: rect.width, height: rect.height });
    };
    update();
    const obs = new ResizeObserver(update);
    obs.observe(el);
    return () => obs.disconnect();
  }, [summaryQuery.data, centerMode]);

  const summary = summaryQuery.data;
  const allObservations = obsQuery.data ?? [];
  const allAssets = assetsQuery.data ?? [];
  const agentLogs = agentQuery.data ?? [];
  const timeline = summary?.sampled_timeline ?? [];

  useEffect(() => {
    if (selectedTrackId === null && summary?.tracks.length) {
      const firstCandidate =
        summary.tracks.find((t) => t.is_catalog_candidate) ?? summary.tracks[0];
      setSelectedTrackId(firstCandidate.track_id);
      setSelectedObsId(firstCandidate.representative_observation_id);
    }
  }, [summary, selectedTrackId]);

  const sync = useMemo(
    () => findSynchronizedSampledFrame(timeline, currentTimeSec),
    [timeline, currentTimeSec]
  );

  const activeFrameObservations = useMemo(() => {
    if (!sync.isOnSampledFrame || sync.activeFrameIndex === null) return [];
    return allObservations.filter((o) => o.frame_index === sync.activeFrameIndex);
  }, [allObservations, sync]);

  const jumpToSampledFrame = (timestampSec: number) => {
    setCurrentTimeSec(timestampSec);
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = timestampSec;
    }
  };

  const stepSampledFrame = (dir: -1 | 1) => {
    if (timeline.length === 0) return;
    const idx = timeline.findIndex(
      (t) => t.frame_index === (sync.activeFrameIndex ?? sync.nearestFrameIndex)
    );
    const nextIdx = Math.max(0, Math.min(timeline.length - 1, (idx < 0 ? 0 : idx) + dir));
    jumpToSampledFrame(timeline[nextIdx].timestamp_sec);
  };

  const selectedTrack =
    summary?.tracks.find((t) => t.track_id === selectedTrackId) ?? null;

  const activeObservation: ProductObservation | null = useMemo(() => {
    if (selectedObsId !== null) {
      const exact = allObservations.find((o) => o.id === selectedObsId);
      if (exact) return exact;
    }
    if (selectedTrack) {
      return (
        allObservations.find((o) => o.id === selectedTrack.representative_observation_id) ??
        allObservations.find((o) => o.track_id === selectedTrack.track_id) ??
        null
      );
    }
    return null;
  }, [allObservations, selectedObsId, selectedTrack]);

  const activeProductId =
    activeObservation?.product_id ?? selectedTrack?.product_id ?? null;

  const selectedProductQuery = useQuery({
    queryKey: ['product', activeProductId],
    queryFn: () => apiClient.getProduct(activeProductId!),
    enabled: activeProductId !== null,
  });

  const selectedOcrQuery = useQuery({
    queryKey: ['product-ocr', activeProductId],
    queryFn: () => apiClient.getProductOcr(activeProductId!),
    enabled: activeProductId !== null,
  });

  const activeAssets = useMemo(() => {
    if (!activeObservation) return [];
    const obsAssets = allAssets.filter((a) => a.observation_id === activeObservation.id);
    if (obsAssets.length > 0) return obsAssets;
    if (selectedTrack) {
      return allAssets.filter(
        (a) => a.observation_id === selectedTrack.representative_observation_id
      );
    }
    return [];
  }, [allAssets, activeObservation, selectedTrack]);

  const activeAgentLogs = useMemo(() => {
    if (activeProductId === null) return [];
    return agentLogs.filter((l) => l.product_id === activeProductId);
  }, [agentLogs, activeProductId]);

  const eligibilityMutation = useMutation({
    mutationFn: (args: { trackId: number; isCatalogCandidate: boolean }) =>
      apiClient.overrideTrackEligibility(id, args.trackId, {
        is_catalog_candidate: args.isCatalogCandidate,
        reviewer: operatorLabel,
        reason: args.isCatalogCandidate
          ? 'Promoted from context object in Analysis Workspace'
          : 'Moved to context/background in Analysis Workspace',
      }),
    onSuccess: (res) => {
      pushToast({
        title: `Track #${res.track_id} updated to ${res.role}`,
        description: res.product_id ? `Linked Product #${res.product_id}` : undefined,
        tone: 'success',
      });
      queryClient.invalidateQueries({ queryKey: ['job-summary', id] });
      queryClient.invalidateQueries({ queryKey: ['job-observations-all', id] });
      queryClient.invalidateQueries({ queryKey: ['system-metrics'] });
    },
    onError: (err) => {
      pushToast({
        title: 'Eligibility override failed',
        description: (err as Error).message,
        tone: 'error',
      });
    },
  });

  if (summaryQuery.isLoading) {
    return (
      <div className="py-16 text-center font-mono text-xs uppercase tracking-widest text-[#71717A]">
        Loading 3-panel Analysis Workspace for Session #{id}...
      </div>
    );
  }

  if (summaryQuery.isError || !summary) {
    return (
      <ErrorBanner
        title="Unable to load job intelligence"
        message={(summaryQuery.error as Error)?.message || 'Job summary unavailable'}
        onRetry={() => summaryQuery.refetch()}
      />
    );
  }

  const job = summary.job;
  const videoUrl = getSafeJobVideoUrl(job.id);
  const naturalW = videoNaturalSize.width || job.width || 1280;
  const naturalH = videoNaturalSize.height || job.height || 576;
  const activeProduct = selectedProductQuery.data;
  const activeOcr = selectedOcrQuery.data ?? [];
  const rgbaAsset =
    activeAssets.find((a) => a.asset_type === 'RGBA_CUTOUT' && a.is_primary) ||
    activeAssets.find((a) => a.asset_type === 'RGBA_CUTOUT');

  const selectTrackAndSync = (trackId: number, repObsId: number, tsSec: number) => {
    setSelectedTrackId(trackId);
    setSelectedObsId(repObsId);
    jumpToSampledFrame(tsSec);
  };

  return (
    <div className="space-y-5">
      {/* Top Session Switcher + Header */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Link
            to="/jobs"
            className="inline-flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-[#A1A1AA] hover:text-[#D4FF00]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> All Analysis Sessions
          </Link>
          <div className="flex flex-wrap items-center gap-1.5">
            {(allJobsQuery.data ?? []).map((j) => (
              <Link
                key={j.id}
                to={`/jobs/${j.id}`}
                className={`px-2.5 py-1 rounded-sm font-mono text-[10px] border transition-colors ${
                  j.id === job.id
                    ? 'border-[#D4FF00] bg-[#D4FF00]/12 text-[#D4FF00]'
                    : 'border-[#222228] bg-[#111114] text-[#A1A1AA] hover:text-white'
                }`}
              >
                #{j.id} {j.original_filename}
              </Link>
            ))}
          </div>
        </div>

        <PageHeader
          eyebrow="3-PANEL ANALYSIS WORKSPACE"
          title={job.original_filename}
          badge={`Session #${job.id} · ${summary.sampled_frames} Sampled Frames`}
          subtitle={`${naturalW}×${naturalH} · ${summary.detection_count} detections across ${summary.unique_tracks} ByteTrack trajectories (${summary.catalog_candidates} catalog candidates, ${summary.context_objects} context).`}
          actions={
            <div className="flex flex-wrap items-center gap-2">
              <JobStatusBadge status={job.status} />
              <Link
                to={`/catalog?video_job_id=${job.id}`}
                className="signal-btn inline-flex items-center gap-1.5 px-3.5 py-2 rounded-sm font-mono text-xs uppercase tracking-wider"
              >
                <Package className="w-3.5 h-3.5" />
                Catalog ({summary.quality_gated_products})
              </Link>
            </div>
          }
        />
      </div>

      {/* 3-PANEL STUDIO WORKSPACE: LEFT (Track Explorer) | CENTER (Video/Segmentation) | RIGHT (Identity & OCR Evidence) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
        {/* LEFT PANEL: Object & Track Explorer */}
        <aside
          className="xl:col-span-3 obsidian-panel rounded-lg flex flex-col overflow-hidden max-h-[600px]"
          aria-label="Object and track explorer"
        >
          <div className="px-4 py-3 border-b border-[#222228] bg-[#0C0C0F] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Layers className="w-3.5 h-3.5 text-[#D4FF00]" />
              <span className="font-mono text-[11px] uppercase tracking-wider text-white font-semibold">
                Object &amp; Track Explorer
              </span>
            </div>
            <span className="font-mono text-[10px] text-[#71717A]">{summary.tracks.length} trk</span>
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-[#1D1D22]">
            {summary.tracks.map((trk) => {
              const isSelected = trk.track_id === selectedTrackId;
              return (
                <div
                  key={trk.track_id}
                  className={`p-3 transition-colors ${
                    isSelected ? 'bg-[#D4FF00]/10 border-l-2 border-l-[#D4FF00]' : 'hover:bg-[#16161B]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() =>
                      selectTrackAndSync(
                        trk.track_id,
                        trk.representative_observation_id,
                        trk.first_timestamp_sec
                      )
                    }
                    className="w-full text-left space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-[#FAFAFA]">
                        Track #{trk.track_id} · {trk.category}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded-sm font-mono text-[9px] uppercase ${
                          trk.is_catalog_candidate
                            ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                            : 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                        }`}
                      >
                        {trk.is_catalog_candidate ? 'Product' : 'Context'}
                      </span>
                    </div>
                    <div className="flex items-center justify-between font-mono text-[10px] text-[#71717A] tabular-nums">
                      <span>
                        {trk.observation_count} obs · f{trk.first_frame_index}–f{trk.last_frame_index}
                      </span>
                      <span className="text-[#A1A1AA]">conf {trk.mean_confidence.toFixed(2)}</span>
                    </div>
                  </button>

                  <div className="mt-2 flex items-center justify-between gap-2">
                    {trk.product_id ? (
                      <Link
                        to={`/products/${trk.product_id}`}
                        className="font-mono text-[10px] text-[#D4FF00] hover:underline"
                      >
                        Product #{trk.product_id} →
                      </Link>
                    ) : (
                      <span className="font-mono text-[10px] text-[#52525B]">No catalog record</span>
                    )}
                    <button
                      type="button"
                      disabled={eligibilityMutation.isPending}
                      onClick={() =>
                        eligibilityMutation.mutate({
                          trackId: trk.track_id,
                          isCatalogCandidate: !trk.is_catalog_candidate,
                        })
                      }
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-sm border border-[#2A2A32] hover:border-[#D4FF00]/45 font-mono text-[10px] text-[#A1A1AA] hover:text-white"
                    >
                      <ArrowRightLeft className="w-2.5 h-2.5" />
                      {trk.is_catalog_candidate ? 'Set Context' : 'Promote'}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </aside>

        {/* CENTER PANEL: Video / Frame Inspection & Segmentation Viewfinder */}
        <section
          className="xl:col-span-6 obsidian-panel rounded-lg flex flex-col overflow-hidden"
          aria-label="Video and segmentation inspection stage"
        >
          <div className="px-4 py-3 border-b border-[#222228] bg-[#0C0C0F] flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1 rounded-sm border border-[#222228] bg-[#09090B] p-0.5">
              <button
                type="button"
                onClick={() => setCenterMode('video')}
                className={`px-2.5 py-1 rounded-sm font-mono text-[10px] uppercase tracking-wider transition-colors ${
                  centerMode === 'video'
                    ? 'bg-[#D4FF00] text-[#09090B] font-semibold'
                    : 'text-[#A1A1AA] hover:text-white'
                }`}
              >
                Video + BBox Overlay
              </button>
              <button
                type="button"
                onClick={() => setCenterMode('segmentation')}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-sm font-mono text-[10px] uppercase tracking-wider transition-colors ${
                  centerMode === 'segmentation'
                    ? 'bg-[#D4FF00] text-[#09090B] font-semibold'
                    : 'text-[#A1A1AA] hover:text-white'
                }`}
              >
                <Scissors className="w-3 h-3" /> Segmentation Cutout
              </button>
            </div>

            <div className="flex items-center gap-2 font-mono text-[10px]">
              <label className="inline-flex items-center gap-1.5 text-[#A1A1AA] cursor-pointer">
                <input
                  type="checkbox"
                  checked={showContextObjects}
                  onChange={(e) => setShowContextObjects(e.target.checked)}
                  className="accent-[#D4FF00]"
                />
                Context Boxes
              </label>
              <button
                type="button"
                onClick={() => stepSampledFrame(-1)}
                disabled={timeline.length === 0}
                aria-label="Previous sampled frame"
                className="p-1 rounded-sm border border-[#2A2A32] hover:border-[#D4FF00]/50 text-[#FAFAFA] disabled:opacity-40"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => stepSampledFrame(1)}
                disabled={timeline.length === 0}
                aria-label="Next sampled frame"
                className="p-1 rounded-sm border border-[#2A2A32] hover:border-[#D4FF00]/50 text-[#FAFAFA] disabled:opacity-40"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          <div className="p-4 flex-1 flex flex-col justify-between space-y-3">
            {centerMode === 'video' ? (
              <div
                ref={stageRef}
                className="relative w-full aspect-video max-h-[430px] rounded-md overflow-hidden bg-black border border-[#222228]"
                data-testid="video-intelligence-stage"
              >
                {videoUrl ? (
                  <video
                    ref={videoRef}
                    src={videoUrl}
                    controls
                    playsInline
                    preload="metadata"
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      setVideoNaturalSize({ width: v.videoWidth, height: v.videoHeight });
                    }}
                    onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
                    onSeeked={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <div className="flex items-center justify-center h-full font-mono text-xs text-[#71717A]">
                    Original video stream unavailable for this session.
                  </div>
                )}
                <VideoOverlayCanvas
                  observations={activeFrameObservations}
                  naturalWidth={naturalW}
                  naturalHeight={naturalH}
                  containerWidth={containerSize.width}
                  containerHeight={containerSize.height}
                  selectedObservationId={selectedObsId}
                  showContextObjects={showContextObjects}
                  onSelectObservation={(obs) => {
                    setSelectedObsId(obs.id);
                    setSelectedTrackId(obs.track_id ?? obs.id);
                  }}
                />
              </div>
            ) : (
              <div className="w-full h-[380px] flex flex-col items-center justify-center">
                <AssetImage
                  assetId={rgbaAsset?.id}
                  alt={activeProduct?.canonical_name || 'Selected product cutout'}
                  checkerboard
                  className="w-full h-full"
                />
              </div>
            )}

            {/* Synchronized Viewfinder Telemetry Footer */}
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] px-3 py-2 rounded-sm bg-[#0C0C0F] border border-[#222228]">
              <div>
                <span className="text-[#71717A]">t=</span>
                <span className="text-[#D4FF00] tabular-nums">{currentTimeSec.toFixed(2)}s</span>
                <span className="text-[#3F3F46] mx-2">|</span>
                {sync.isOnSampledFrame ? (
                  <span className="text-emerald-300">
                    Sampled Frame #{sync.activeFrameIndex} ({activeFrameObservations.length} det)
                  </span>
                ) : (
                  <span className="text-amber-300">
                    Nearest Sampled: #{sync.nearestFrameIndex ?? '—'} (t=
                    {sync.nearestTimestampSec?.toFixed(2) ?? '—'}s)
                  </span>
                )}
              </div>
              {activeObservation && (
                <span className="text-[#A1A1AA]">
                  BBox [{Math.round(activeObservation.bbox_x1)},{Math.round(activeObservation.bbox_y1)}→
                  {Math.round(activeObservation.bbox_x2)},{Math.round(activeObservation.bbox_y2)}]
                </span>
              )}
            </div>
          </div>
        </section>

        {/* RIGHT PANEL: Product Identity, OCR, Barcode & Confidence Evidence */}
        <aside
          className="xl:col-span-3 obsidian-panel rounded-lg flex flex-col overflow-hidden max-h-[600px]"
          aria-label="Product identity and OCR evidence panel"
        >
          <div className="px-4 py-3 border-b border-[#222228] bg-[#0C0C0F] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Fingerprint className="w-3.5 h-3.5 text-[#D4FF00]" />
              <span className="font-mono text-[11px] uppercase tracking-wider text-white font-semibold">
                Identity &amp; Evidence
              </span>
            </div>
            {activeProduct && (
              <Link
                to={`/products/${activeProduct.id}`}
                className="inline-flex items-center gap-1 font-mono text-[10px] text-[#D4FF00] hover:underline"
              >
                Detail <ExternalLink className="w-2.5 h-2.5" />
              </Link>
            )}
          </div>

          <div className="p-4 flex-1 overflow-y-auto space-y-4 text-xs">
            {activeProduct ? (
              <>
                <div className="flex items-start gap-3">
                  <AssetImage
                    assetId={rgbaAsset?.id}
                    alt={activeProduct.canonical_name}
                    checkerboard
                    className="w-16 h-16 shrink-0"
                  />
                  <div className="min-w-0 space-y-1">
                    <div className="font-display font-semibold text-sm text-white leading-tight">
                      {activeProduct.canonical_name}
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <ReviewStatusBadge status={activeProduct.review_status} />
                      <span
                        className={`font-mono text-[10px] px-1.5 py-0.5 rounded-sm border ${
                          activeProduct.is_verified_identity
                            ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                            : 'border-amber-500/35 bg-amber-500/10 text-amber-200'
                        }`}
                      >
                        {activeProduct.is_verified_identity ? 'Verified ID' : 'Unverified'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Grounded Attribute Matrix */}
                <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                  <div className="p-2 rounded-sm bg-[#0C0C0F] border border-[#222228]">
                    <div className="text-[9px] uppercase text-[#71717A]">Brand</div>
                    <div className="text-white truncate mt-0.5">{activeProduct.brand}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-[#0C0C0F] border border-[#222228]">
                    <div className="text-[9px] uppercase text-[#71717A]">Barcode</div>
                    <div className="text-white truncate mt-0.5">{activeProduct.barcode_value}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-[#0C0C0F] border border-[#222228]">
                    <div className="text-[9px] uppercase text-[#71717A]">Color</div>
                    <div className="text-white truncate mt-0.5">{activeProduct.primary_color}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-[#0C0C0F] border border-[#222228]">
                    <div className="text-[9px] uppercase text-[#71717A]">Size / Qty</div>
                    <div className="text-white truncate mt-0.5">{activeProduct.size_or_weight}</div>
                  </div>
                </div>

                {/* Real Heuristic Signals */}
                <div className="space-y-2 pt-2 border-t border-[#222228]">
                  <SignalMeter label="Pipeline Score" value={activeProduct.overall_confidence} />
                  <SignalMeter label="Identity Signal" value={activeProduct.identity_confidence} />
                  <SignalMeter
                    label="Mask Agreement IoU"
                    value={activeProduct.segmentation_quality_score}
                  />
                  <SignalMeter label="OCR Signal" value={activeProduct.ocr_confidence} />
                </div>

                {/* Real OCR Evidence Tokens */}
                <div className="space-y-2 pt-2 border-t border-[#222228]">
                  <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-[#A1A1AA]">
                    <span className="inline-flex items-center gap-1.5">
                      <ScanText className="w-3 h-3 text-[#D4FF00]" /> OCR Evidence
                    </span>
                    <span>{activeOcr.length} tokens</span>
                  </div>
                  {activeOcr.length === 0 ? (
                    <div className="p-2.5 rounded-sm bg-[#0C0C0F] border border-[#222228] font-mono text-[11px] text-[#71717A]">
                      No readable OCR tokens detected on this product.
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      {activeOcr.map((rec) => (
                        <div
                          key={rec.id}
                          className="flex items-center justify-between px-2.5 py-1.5 rounded-sm bg-[#0C0C0F] border border-[#222228] font-mono text-[11px]"
                        >
                          <span className="text-[#FAFAFA] truncate">{rec.raw_text}</span>
                          <span className="text-[#D4FF00] tabular-nums ml-2">
                            {rec.confidence.toFixed(2)}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Recorded Agent Steps for Selected Product */}
                {activeAgentLogs.length > 0 && (
                  <div className="space-y-1.5 pt-2 border-t border-[#222228]">
                    <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-[#A1A1AA]">
                      <Bot className="w-3 h-3 text-[#D4FF00]" /> Agent Governance
                    </div>
                    {activeAgentLogs.slice(0, 3).map((lg) => (
                      <div
                        key={lg.id}
                        className="p-2 rounded-sm bg-[#0C0C0F] border border-[#222228] space-y-0.5"
                      >
                        <div className="flex items-center justify-between font-mono text-[10px]">
                          <span className="text-[#D4FF00]">{lg.selected_action}</span>
                          <span className="text-[#71717A]">{lg.duration_ms.toFixed(1)}ms</span>
                        </div>
                        <div className="text-[11px] text-[#A1A1AA] line-clamp-2">
                          {lg.decision_reason}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <div className="py-12 text-center space-y-2 text-[#71717A]">
                <ShieldCheck className="w-6 h-6 mx-auto opacity-50" />
                <p className="font-mono text-xs">
                  Select a Catalog Candidate track to inspect identity, OCR, and agent evidence.
                </p>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* BOTTOM PANEL: Interactive Observation Timeline */}
      <section
        className="obsidian-panel rounded-lg p-4 space-y-3"
        aria-label="Interactive observation timeline"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="font-mono text-[11px] uppercase tracking-wider text-[#FAFAFA] font-semibold">
            Observation Timeline ({timeline.length} Persisted Sampled Frames ·{' '}
            {job.duration_sec?.toFixed(2) ?? '—'}s)
          </div>
          <span className="font-mono text-[10px] text-[#71717A]">
            Click any frame tick to scrub video and synchronize bounding-box overlays
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5" data-testid="sampled-timeline-strip">
          {timeline.map((entry) => {
            const isActive = sync.isOnSampledFrame && sync.activeFrameIndex === entry.frame_index;
            return (
              <button
                key={entry.frame_index}
                type="button"
                onClick={() => jumpToSampledFrame(entry.timestamp_sec)}
                className={`px-2.5 py-1.5 rounded-sm border font-mono text-[11px] tabular-nums transition-colors ${
                  isActive
                    ? 'bg-[#D4FF00] border-[#D4FF00] text-[#09090B] font-semibold'
                    : 'bg-[#0C0C0F] border-[#222228] text-[#A1A1AA] hover:border-[#D4FF00]/45 hover:text-white'
                }`}
              >
                f{entry.frame_index} · {entry.timestamp_sec.toFixed(2)}s ({entry.catalog_detections}/
                {entry.detections})
              </button>
            );
          })}
        </div>
      </section>

      {/* Full 4-Artifact Extraction Evidence Gallery Below */}
      {activeObservation && (
        <ExtractionEvidenceGallery
          title={`Selected Track #${selectedTrack?.track_id ?? '—'} — 4-Stage Visual Extraction Evidence`}
          product={activeProduct}
          observation={activeObservation}
          assets={activeAssets}
          agentLogs={activeAgentLogs}
          frameWidth={naturalW}
          frameHeight={naturalH}
        />
      )}
    </div>
  );
};
