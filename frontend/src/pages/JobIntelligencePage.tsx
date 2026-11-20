import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRightLeft,
  Bot,
  ChevronLeft,
  ChevronRight,
  Clock,
  Eye,
  Film,
  Layers,
  Package,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { apiClient, getSafeJobVideoUrl } from '../api/client';
import { MetricCard, PageHeader } from '../components/DesignSystem';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { ExtractionEvidenceGallery } from '../components/ExtractionEvidenceGallery';
import { JobStatusBadge, ReviewStatusBadge } from '../components/StatusBadge';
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
  }, [summaryQuery.data]);

  const summary = summaryQuery.data;
  const allObservations = obsQuery.data ?? [];
  const allAssets = assetsQuery.data ?? [];
  const agentLogs = agentQuery.data ?? [];
  const timeline = summary?.sampled_timeline ?? [];

  // Default selected track once loaded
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
      (t) =>
        t.frame_index === (sync.activeFrameIndex ?? sync.nearestFrameIndex)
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

  const activeAssets = useMemo(() => {
    if (!activeObservation) return [];
    const obsAssets = allAssets.filter((a) => a.observation_id === activeObservation.id);
    if (obsAssets.length > 0) return obsAssets;
    if (selectedTrack) {
      return allAssets.filter((a) => a.observation_id === selectedTrack.representative_observation_id);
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
          ? 'Promoted from context object in Job Intelligence UI'
          : 'Moved to context/background in Job Intelligence UI',
      }),
    onSuccess: (res) => {
      pushToast({
        title: `Track #${res.track_id} updated to ${res.role}`,
        description: res.product_id ? `Linked Product #${res.product_id}` : undefined,
        tone: 'success',
      });
      queryClient.invalidateQueries({ queryKey: ['job-summary', id] });
      queryClient.invalidateQueries({ queryKey: ['job-observations-all', id] });
      queryClient.invalidateQueries({ queryKey: ['job-assets-all', id] });
      queryClient.invalidateQueries({ queryKey: ['products'] });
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
      <div className="py-12 text-center text-xs text-slate-400">
        Loading Job #{id} intelligence workspace...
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

  return (
    <div className="space-y-6">
      <div>
        <Link
          to="/jobs"
          className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-slate-200 mb-2"
        >
          <ArrowLeft className="w-3.5 h-3.5" /> Back to Processing Jobs
        </Link>
        <PageHeader
          title={job.original_filename}
          badge={`Job #${job.id} · Mode: ${summary.catalog_mode}`}
          subtitle={`${naturalW}×${naturalH} · ${summary.total_frames} total frames (${summary.sampled_frames} sampled) · Click detections or timeline markers to inspect evidence`}
          actions={
            <div className="flex flex-wrap items-center gap-2">
              <JobStatusBadge status={job.status} />
              <Link
                to={`/catalog?video_job_id=${job.id}`}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white"
              >
                <Package className="w-3.5 h-3.5" />
                Job Catalog ({summary.quality_gated_products})
              </Link>
            </div>
          }
        />
      </div>

      {/* Stage 7 — Persisted Processing Summary */}
      <div
        className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3"
        data-testid="job-processing-summary"
      >
        <MetricCard
          label="Frames Sampled"
          value={summary.sampled_frames}
          icon={<Film className="w-3.5 h-3.5 text-cyan-400" />}
          accentClass="border-slate-800/90"
          footer={`of ${summary.total_frames} total frames`}
        />
        <MetricCard
          label="Detections"
          value={summary.detection_count}
          icon={<Eye className="w-3.5 h-3.5 text-blue-400" />}
          accentClass="border-slate-800/90"
          footer={`${summary.unique_tracks} unique ByteTrack IDs`}
        />
        <MetricCard
          label="Catalog Candidates"
          value={summary.catalog_candidates}
          icon={<Layers className="w-3.5 h-3.5 text-emerald-400" />}
          accentClass="border-emerald-500/20"
          footer={`${summary.context_objects} context excluded`}
        />
        <MetricCard
          label="Quality Gate Ready"
          value={summary.catalog_ready_products}
          icon={<Sparkles className="w-3.5 h-3.5 text-emerald-400" />}
          accentClass="border-slate-800/90"
          footer={`${summary.extraction_failed_products} failed · ${summary.review_required_products} review`}
        />
        <MetricCard
          label="Agent Retries"
          value={summary.agent_retries}
          icon={<Bot className="w-3.5 h-3.5 text-amber-400" />}
          accentClass="border-slate-800/90"
          footer={`${summary.agent_escalations} escalations (${summary.agent_steps} steps)`}
        />
        <div className="glass-panel rounded-xl p-5 border border-slate-800/90">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Processing Time</span>
            <Clock className="w-3.5 h-3.5 text-violet-400" />
          </div>
          <div className="mt-2.5 text-2xl font-bold text-white tabular-nums">
            {summary.processing_time_sec !== null
              ? `${summary.processing_time_sec.toFixed(2)}s`
              : '—'}
          </div>
          <div className="mt-2 text-xs text-slate-400">
            {summary.approved_products} approved · {summary.rejected_products} rejected
          </div>
        </div>
      </div>

      {/* Stage 2 — Synchronized Sampled-Frame Video Intelligence Player */}
      <div className="glass-panel rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-white">
              Video Intelligence Player (Sampled-Frame Inspection)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Overlays render strictly on the {summary.sampled_frames} persisted sampled frames without inventing detections between samples.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-700 bg-[#070B14] text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={showContextObjects}
                onChange={(e) => setShowContextObjects(e.target.checked)}
                className="accent-amber-400"
              />
              Show Context Objects
            </label>
            <button
              type="button"
              onClick={() => stepSampledFrame(-1)}
              disabled={timeline.length === 0}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-700 bg-[#070B14] hover:bg-slate-800 text-slate-200 disabled:opacity-40"
            >
              <ChevronLeft className="w-3.5 h-3.5" /> Prev Sampled
            </button>
            <button
              type="button"
              onClick={() => stepSampledFrame(1)}
              disabled={timeline.length === 0}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-700 bg-[#070B14] hover:bg-slate-800 text-slate-200 disabled:opacity-40"
            >
              Next Sampled <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Synchronized Status Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono px-3 py-2 rounded-lg bg-[#070B14] border border-slate-800">
          <div>
            Playback: <span className="text-cyan-300">{currentTimeSec.toFixed(2)}s</span> ·{' '}
            {sync.isOnSampledFrame ? (
              <span className="text-emerald-300">
                Sampled Frame #{sync.activeFrameIndex} (t={sync.activeTimestampSec?.toFixed(2)}s) ·{' '}
                {activeFrameObservations.length} detection(s)
              </span>
            ) : (
              <span className="text-amber-300">
                Between sampled frames — step to nearest sampled frame #
                {sync.nearestFrameIndex ?? '—'} (t={sync.nearestTimestampSec?.toFixed(2) ?? '—'}s)
              </span>
            )}
          </div>
          <div className="flex items-center gap-3 text-slate-400">
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-sm border border-emerald-400 bg-emerald-400/20 inline-block" />
              Catalog Candidate
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-sm border border-dashed border-amber-400 bg-amber-400/20 inline-block" />
              Context Object
            </span>
          </div>
        </div>

        {/* Video Container + Contained SVG Overlay */}
        <div
          ref={stageRef}
          className="relative w-full aspect-video max-h-[480px] rounded-xl overflow-hidden bg-black border border-slate-800"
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
            <div className="flex items-center justify-center h-full text-xs text-slate-500">
              Original video stream unavailable.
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

        {/* Sampled-Frame Timeline Strip */}
        <div className="space-y-1.5">
          <div className="text-[11px] font-medium text-slate-400">
            Sampled-Frame Timeline ({timeline.length} persisted samples across {job.duration_sec?.toFixed(2) ?? '—'}s)
          </div>
          <div className="flex flex-wrap gap-1.5" data-testid="sampled-timeline-strip">
            {timeline.map((entry) => {
              const isActive = sync.isOnSampledFrame && sync.activeFrameIndex === entry.frame_index;
              return (
                <button
                  key={entry.frame_index}
                  type="button"
                  onClick={() => jumpToSampledFrame(entry.timestamp_sec)}
                  className={`px-2.5 py-1 rounded-lg border text-[11px] font-mono transition-colors ${
                    isActive
                      ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-semibold'
                      : 'bg-[#070B14] border-slate-800 text-slate-300 hover:border-slate-600'
                  }`}
                >
                  f{entry.frame_index} · {entry.timestamp_sec.toFixed(2)}s ({entry.catalog_detections}/
                  {entry.detections})
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Stage 4 + Stage 3 — Track Eligibility Split & Selected Candidate Evidence Gallery */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-4 glass-panel rounded-2xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Tracked Objects ({summary.tracks.length})
            </h3>
            <span className="text-[11px] text-slate-400">Click to inspect · Override eligibility</span>
          </div>

          {summary.tracks.length === 0 ? (
            <EmptyState
              title="No detections persisted"
              description="Zero objects passed detector confidence thresholds on the sampled frames."
            />
          ) : (
            <div className="space-y-2 max-h-[760px] overflow-y-auto pr-1">
              {summary.tracks.map((trk) => {
                const isSelected = trk.track_id === selectedTrackId;
                return (
                  <div
                    key={trk.track_id}
                    onClick={() => {
                      setSelectedTrackId(trk.track_id);
                      setSelectedObsId(trk.representative_observation_id);
                      jumpToSampledFrame(trk.first_timestamp_sec);
                    }}
                    className={`rounded-xl border p-3 text-xs cursor-pointer transition-colors space-y-2 ${
                      isSelected
                        ? 'bg-cyan-500/10 border-cyan-500/40'
                        : 'bg-[#070B14] border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="font-semibold text-white">
                        Track #{trk.track_id} · <span className="capitalize">{trk.category}</span>
                      </div>
                      <span
                        className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                          trk.is_catalog_candidate
                            ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                            : 'bg-amber-500/15 border-amber-500/30 text-amber-300'
                        }`}
                      >
                        {trk.role}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono">
                      {trk.observation_count} obs · t={trk.first_timestamp_sec.toFixed(2)}–
                      {trk.last_timestamp_sec.toFixed(2)}s · conf {(trk.mean_confidence * 100).toFixed(0)}%
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <div className="flex items-center gap-1.5">
                        {trk.review_status && <ReviewStatusBadge status={trk.review_status} />}
                        {trk.quality_gate_status && (
                          <span className="text-[10px] font-mono text-slate-300 bg-slate-800 px-1.5 py-0.5 rounded">
                            {trk.quality_gate_status}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5">
                        {trk.product_id && (
                          <Link
                            to={`/products/${trk.product_id}`}
                            onClick={(e) => e.stopPropagation()}
                            className="px-2 py-1 rounded border border-slate-700 hover:bg-slate-800 text-blue-300 text-[11px]"
                          >
                            Product #{trk.product_id}
                          </Link>
                        )}
                        <button
                          type="button"
                          disabled={eligibilityMutation.isPending}
                          onClick={(e) => {
                            e.stopPropagation();
                            eligibilityMutation.mutate({
                              trackId: trk.track_id,
                              isCatalogCandidate: !trk.is_catalog_candidate,
                            });
                          }}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-700 hover:bg-slate-800 text-slate-200 text-[11px]"
                        >
                          <ArrowRightLeft className="w-3 h-3" />
                          {trk.is_catalog_candidate ? 'Move to Context' : 'Promote to Catalog'}
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="xl:col-span-8 space-y-5">
          <ExtractionEvidenceGallery
            title={
              selectedTrack
                ? `Evidence Gallery · Track #${selectedTrack.track_id} (${selectedTrack.category})`
                : 'Extraction Evidence Gallery'
            }
            product={selectedProductQuery.data ?? null}
            observation={activeObservation}
            assets={activeAssets}
            agentLogs={activeAgentLogs}
            frameWidth={naturalW}
            frameHeight={naturalH}
          />
        </div>
      </div>

      {/* Stage 6 — Job Identity & Duplicate Evidence */}
      <div className="glass-panel rounded-2xl p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-white">
              Identity & Duplicate Evidence ({summary.duplicate_candidates.length})
            </h2>
            <p className="text-xs text-slate-400">
              Exposes track pairs, visual embedding + color similarity, OCR agreement, category compatibility, simultaneous overlap safeguards, and final identity decisions.
            </p>
          </div>
          <Link
            to="/review"
            className="px-3 py-1.5 rounded-lg border border-slate-700 hover:bg-slate-800 text-xs text-slate-200"
          >
            Open Review Workbench
          </Link>
        </div>

        {summary.duplicate_candidates.length === 0 ? (
          <div className="text-xs text-slate-400 py-3">
            No cross-track auto-merges or ambiguous duplicate pairs recorded for Job #{job.id}.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {summary.duplicate_candidates.map((dup) => {
              const ev = dup.evidence_json as Record<string, unknown>;
              const simOverlap = Boolean(ev.simultaneous_frame_overlap);
              const catCompat = String(ev.category_compatibility || (ev.category_a === ev.category_b ? 'EXACT_MATCH' : 'COMPATIBLE_PROXY'));
              const vetoReasons = Array.isArray(ev.veto_reasons) ? (ev.veto_reasons as string[]) : [];
              return (
                <div
                  key={dup.id}
                  className="rounded-xl border border-slate-800 bg-[#070B14] p-3.5 text-xs space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-white">
                      Track #{dup.track_a_id ?? '—'} ↔ Track #{dup.track_b_id ?? '—'}
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                        dup.decision === 'AUTO_MERGED'
                          ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                          : 'bg-amber-500/15 border-amber-500/30 text-amber-300'
                      }`}
                    >
                      {dup.decision}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[11px] text-slate-300 font-mono">
                    <div>Emb Sim: {dup.embedding_similarity.toFixed(2)}</div>
                    <div>Color Sim: {dup.color_similarity.toFixed(2)}</div>
                    <div>OCR Agree: {dup.ocr_similarity.toFixed(2)} {ev.both_have_ocr ? '(both OCR)' : '(no OCR)'}</div>
                    <div>Category: {catCompat}</div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-[11px]">
                    <span
                      className={`px-2 py-0.5 rounded border ${
                        simOverlap
                          ? 'border-rose-500/30 bg-rose-500/10 text-rose-300'
                          : 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
                      }`}
                    >
                      {simOverlap ? 'Temporal overlap: simultaneous frames' : 'Sequential / disjoint frames'}
                    </span>
                  </div>
                  {(vetoReasons.length > 0 || dup.reason) && (
                    <div className="text-[11px] text-amber-300/90 flex items-start gap-1.5">
                      {simOverlap ? (
                        <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5 text-rose-400" />
                      ) : (
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-400" />
                      )}
                      <span>{dup.reason || vetoReasons.join('; ')}</span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
