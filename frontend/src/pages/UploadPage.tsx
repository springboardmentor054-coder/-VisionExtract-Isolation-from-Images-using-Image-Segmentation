import React, { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  FileVideo,
  Package,
  RefreshCw,
  StopCircle,
  UploadCloud,
  X,
} from 'lucide-react';
import { apiClient, type CancellableUploadHandle, uploadVideoCancellable } from '../api/client';
import { isDemoMode } from '../api/demoProvider';
import { ConfirmDialog, PageHeader, ProgressBar } from '../components/DesignSystem';
import { ErrorBanner } from '../components/ErrorBanner';
import { JobStatusBadge } from '../components/StatusBadge';
import { useToast } from '../components/ToastContext';
import type { CatalogMode, DetectorMode, VideoUploadResponse } from '../types/api';

const ACCEPTED_EXTENSIONS = ['.mp4', '.mov', '.avi', '.mkv'];
const MAX_UPLOAD_BYTES = 500 * 1024 * 1024;

const WORKER_STAGE_STEPS = [
  { key: 'QUEUED', label: 'Queued' },
  { key: 'VIDEO_DETECTION_TRACKING_AND_SEGMENTATION', label: 'Detection, Tracking & Seg' },
  { key: 'IDENTITY_OCR_AND_UNDERSTANDING', label: 'Identity & EasyOCR' },
  { key: 'AGENTIC_ORCHESTRATION', label: 'Agent Decisions' },
  { key: 'COMPLETED', label: 'Completed' },
];

export const UploadPage: React.FC = () => {
  const demo = isDemoMode();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const uploadHandleRef = useRef<CancellableUploadHandle | null>(null);
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [videoMeta, setVideoMeta] = useState<{ durationSec?: number; width?: number; height?: number }>({});
  const [dragActive, setDragActive] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [uploadPercent, setUploadPercent] = useState<number>(0);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<VideoUploadResponse | null>(null);
  const [activeJobId, setActiveJobId] = useState<number | null>(null);
  const [cancelDialogOpen, setCancelDialogOpen] = useState(false);

  const [targetFps, setTargetFps] = useState<number>(4.0);
  const [maxSampledFrames, setMaxSampledFrames] = useState<number>(24);
  const [confThreshold, setConfThreshold] = useState<number>(0.20);
  const [catalogMode, setCatalogMode] = useState<CatalogMode>('packaged_products');
  const [detectorMode, setDetectorMode] = useState<DetectorMode>('coco_seg');
  const [onlyProductCandidates, setOnlyProductCandidates] = useState<boolean>(true);
  const [allowDuplicate, setAllowDuplicate] = useState<boolean>(false);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      setVideoMeta({});
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedFile]);

  const progressQuery = useQuery({
    queryKey: ['job-progress', activeJobId],
    queryFn: () => apiClient.getJobProgress(activeJobId!),
    enabled: activeJobId !== null,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status === 'COMPLETED' || status === 'FAILED' || status === 'CANCELLED') {
        return false;
      }
      return 1000;
    },
  });

  const liveProgress = progressQuery.data;
  const isTerminal =
    liveProgress?.status === 'COMPLETED' ||
    liveProgress?.status === 'FAILED' ||
    liveProgress?.status === 'CANCELLED';

  const generatedProductsQuery = useQuery({
    queryKey: ['upload-generated-products', activeJobId],
    queryFn: () => apiClient.listProductsPaged({ video_job_id: activeJobId!, limit: 100 }),
    enabled: activeJobId !== null && liveProgress?.status === 'COMPLETED',
  });

  const jobAgentQuery = useQuery({
    queryKey: ['upload-job-agent', activeJobId],
    queryFn: () => apiClient.getJobAgentHistory(activeJobId!),
    enabled: activeJobId !== null && liveProgress?.status === 'COMPLETED',
  });

  const retryMutation = useMutation({
    mutationFn: (jobId: number) => apiClient.retryJob(jobId),
    onSuccess: (updatedJob) => {
      setActiveJobId(updatedJob.id);
      pushToast({ title: `Re-queued VideoJob #${updatedJob.id}`, tone: 'info' });
      queryClient.invalidateQueries({ queryKey: ['job-progress', updatedJob.id] });
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
    },
  });

  const cancelJobMutation = useMutation({
    mutationFn: (jobId: number) => apiClient.cancelJob(jobId),
    onSuccess: (updatedJob) => {
      setCancelDialogOpen(false);
      pushToast({
        title: `Job #${updatedJob.id} cancellation requested`,
        description: `Status: ${updatedJob.status} (${updatedJob.current_stage})`,
        tone: 'warning',
      });
      queryClient.invalidateQueries({ queryKey: ['job-progress', updatedJob.id] });
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
    },
    onError: (err) => {
      setCancelDialogOpen(false);
      setClientError((err as Error).message || 'Unable to cancel job.');
    },
  });

  const validateAndSelectFile = (file: File | null) => {
    setClientError(null);
    setUploadResult(null);
    if (!file) return;

    const lower = file.name.toLowerCase();
    const validExt = ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    if (!validExt) {
      setSelectedFile(null);
      setClientError(
        `Unsupported format for "${file.name}". Supported containers: ${ACCEPTED_EXTENSIONS.join(', ')}.`
      );
      return;
    }
    if (file.size === 0) {
      setSelectedFile(null);
      setClientError('Selected video file is empty (0 bytes).');
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(null);
      setClientError('Selected video exceeds the 500 MB backend upload limit.');
      return;
    }
    setSelectedFile(file);
  };

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setClientError('Please select a video file to upload.');
      return;
    }

    setClientError(null);
    setIsUploading(true);
    setUploadPercent(0);
    setUploadResult(null);

    const handle = uploadVideoCancellable(selectedFile, {
      target_fps: targetFps,
      max_sampled_frames: maxSampledFrames,
      conf_threshold: confThreshold,
      only_product_candidates: onlyProductCandidates,
      catalog_mode: catalogMode,
      detector_mode: detectorMode,
      allow_duplicate: allowDuplicate,
      onProgress: (pct) => setUploadPercent(pct),
    });
    uploadHandleRef.current = handle;

    try {
      const response = await handle.promise;
      setUploadPercent(100);
      setUploadResult(response);
      setActiveJobId(response.job.id);
      pushToast({
        title: response.is_duplicate
          ? `Matched existing Job #${response.duplicate_of_job_id}`
          : `Queued VideoJob #${response.job.id}`,
        tone: response.is_duplicate ? 'warning' : 'success',
      });
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
      queryClient.invalidateQueries({ queryKey: ['system-metrics'] });
    } catch (err) {
      setClientError((err as Error).message || 'Upload failed.');
    } finally {
      uploadHandleRef.current = null;
      setIsUploading(false);
    }
  };

  const activeStageIndex = (() => {
    if (!liveProgress) return 0;
    if (liveProgress.status === 'COMPLETED') return WORKER_STAGE_STEPS.length - 1;
    const idx = WORKER_STAGE_STEPS.findIndex((s) => s.key === liveProgress.current_stage);
    if (idx >= 0) return idx;
    if (liveProgress.progress_percent >= 85) return 3;
    if (liveProgress.progress_percent >= 70) return 2;
    if (liveProgress.progress_percent >= 15) return 1;
    return 0;
  })();

  const reviewCandidatesCount =
    generatedProductsQuery.data?.items.filter(
      (p) => p.review_status === 'NEEDS_REVIEW' || p.review_status === 'PENDING_REVIEW'
    ).length ?? null;

  return (
    <div className="space-y-6 max-w-5xl">
      <PageHeader
        eyebrow={demo ? 'STATIC DEMO MODE' : 'INGESTION PIPELINE'}
        title="Video Ingestion & Processing Workspace"
        badge={demo ? 'Live GPU Upload Disabled in Demo' : 'Streaming Upload + Worker Pipeline'}
        subtitle="Preview and validate raw product video, upload with live byte telemetry, and monitor real YOLO11 + ByteTrack + SAM 2.1 + EasyOCR + Agent execution."
      />

      {demo && (
        <div
          role="note"
          className="rounded-lg border border-[#D4FF00]/40 bg-[#111114] p-5 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="font-mono text-xs uppercase tracking-wider text-[#D4FF00] font-semibold">
              Live GPU Processing Requires the Local Full-Stack Application
            </div>
            <span className="font-mono text-[10px] px-2 py-0.5 rounded-sm bg-[#D4FF00]/10 text-[#D4FF00] border border-[#D4FF00]/30">
              No Fake Progress · Real Recorded Outputs Only
            </span>
          </div>
          <p className="text-xs text-[#A1A1AA] leading-relaxed">
            Video submission is disabled in this static Cloudflare Pages portfolio demo because live
            YOLO11, SAM 2.1, EasyOCR, and local LLM inference require the FastAPI backend and CUDA
            GPU runtime. Explore the five real recorded evaluation videos below:
          </p>
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <Link
              to="/jobs/1"
              className="signal-btn inline-flex items-center gap-1.5 px-3.5 py-2 rounded-sm font-mono text-xs uppercase tracking-wider"
            >
              <FileVideo className="w-3.5 h-3.5" />
              Open 3-Panel Analysis Workspace
            </Link>
            <Link
              to="/jobs"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-sm border border-[#2A2A32] bg-[#09090B] hover:border-[#D4FF00]/45 font-mono text-xs uppercase tracking-wider text-white"
            >
              Browse All 5 Recorded Jobs
            </Link>
            <Link
              to="/catalog"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-sm border border-[#2A2A32] bg-[#09090B] hover:border-[#D4FF00]/45 font-mono text-xs uppercase tracking-wider text-white"
            >
              <Package className="w-3.5 h-3.5" />
              Browse 25 Extracted Cutouts
            </Link>
          </div>
        </div>
      )}

      {clientError && <ErrorBanner title="Upload Validation / Server Error" message={clientError} />}
      {retryMutation.isError && (
        <ErrorBanner title="Retry Failed" message={(retryMutation.error as Error).message} />
      )}

      <form onSubmit={handleUploadSubmit} className="space-y-5">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Drag and Drop Zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              validateAndSelectFile(e.dataTransfer.files?.[0] ?? null);
            }}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            aria-label="Upload product video dropzone"
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className={`${
              selectedFile ? 'lg:col-span-6' : 'lg:col-span-12'
            } cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center flex flex-col items-center justify-center transition-colors ${
              dragActive
                ? 'border-blue-400 bg-blue-500/10'
                : 'border-slate-700 bg-[#0D1322] hover:border-slate-500'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp4,.mov,.avi,.mkv,video/*"
              data-testid="video-file-input"
              onChange={(e) => validateAndSelectFile(e.target.files?.[0] ?? null)}
              className="hidden"
            />
            <div className="w-12 h-12 rounded-xl bg-blue-500/15 border border-blue-500/30 flex items-center justify-center mb-3">
              <UploadCloud className="w-6 h-6 text-blue-400" />
            </div>
            {selectedFile ? (
              <div className="space-y-1.5">
                <div className="inline-flex items-center gap-2 text-sm font-semibold text-white">
                  <FileVideo className="w-4 h-4 text-blue-400" />
                  {selectedFile.name}
                </div>
                <p className="text-xs text-slate-400 font-mono tabular-nums">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                  {videoMeta.width && videoMeta.height ? ` · ${videoMeta.width}×${videoMeta.height}` : ''}
                  {videoMeta.durationSec ? ` · ${videoMeta.durationSec.toFixed(1)}s` : ''}
                </p>
                <p className="text-[11px] text-blue-300">Click or drop another file to replace</p>
              </div>
            ) : (
              <div className="space-y-1.5">
                <p className="text-sm font-semibold text-slate-200">
                  Drag and drop a product video here, or click to browse
                </p>
                <p className="text-xs text-slate-400">
                  Supported containers: MP4, MOV, AVI, MKV · Maximum upload size: 500 MB
                </p>
              </div>
            )}
          </div>

          {/* Real Browser Video Preview */}
          {selectedFile && previewUrl && (
            <div className="lg:col-span-6 glass-panel rounded-2xl p-4 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Local Video Preview</span>
                <button
                  type="button"
                  onClick={() => setSelectedFile(null)}
                  className="inline-flex items-center gap-1 text-slate-400 hover:text-white"
                >
                  <X className="w-3.5 h-3.5" /> Clear
                </button>
              </div>
              <video
                src={previewUrl}
                controls
                muted
                playsInline
                onLoadedMetadata={(e) => {
                  const vid = e.currentTarget;
                  setVideoMeta({
                    durationSec: Number.isFinite(vid.duration) ? vid.duration : undefined,
                    width: vid.videoWidth || undefined,
                    height: vid.videoHeight || undefined,
                  });
                }}
                className="w-full h-44 rounded-lg bg-black object-contain border border-slate-800"
              />
            </div>
          )}
        </div>

        {/* Pipeline Parameters */}
        <div className="glass-panel rounded-xl p-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <label htmlFor="target-fps" className="block text-xs font-medium text-slate-300 mb-1">
              Sampling Rate (FPS)
            </label>
            <input
              id="target-fps"
              type="number"
              step="0.5"
              min="0.5"
              max="30"
              value={targetFps}
              onChange={(e) => setTargetFps(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-1.5 text-sm text-white"
            />
          </div>

          <div>
            <label htmlFor="max-frames" className="block text-xs font-medium text-slate-300 mb-1">
              Max Sampled Frames
            </label>
            <input
              id="max-frames"
              type="number"
              min="1"
              max="300"
              value={maxSampledFrames}
              onChange={(e) => setMaxSampledFrames(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-1.5 text-sm text-white"
            />
          </div>

          <div>
            <label htmlFor="conf-thresh" className="block text-xs font-medium text-slate-300 mb-1">
              Detection Confidence
            </label>
            <input
              id="conf-thresh"
              type="number"
              step="0.05"
              min="0.05"
              max="0.95"
              value={confThreshold}
              onChange={(e) => setConfThreshold(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-1.5 text-sm text-white"
            />
          </div>

          <div>
            <label htmlFor="catalog-mode" className="block text-xs font-medium text-slate-300 mb-1">
              Catalog Eligibility Mode
            </label>
            <select
              id="catalog-mode"
              value={catalogMode}
              onChange={(e) => setCatalogMode(e.target.value as CatalogMode)}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-1.5 text-sm text-white"
            >
              <option value="packaged_products">Packaged Products (Default)</option>
              <option value="general_objects">General Objects</option>
              <option value="furniture_and_electronics">Furniture & Electronics</option>
            </select>
          </div>

          <div className="sm:col-span-2 lg:col-span-2">
            <label htmlFor="detector-mode" className="block text-xs font-medium text-slate-300 mb-1">
              Vision Model Pipeline
            </label>
            <select
              id="detector-mode"
              value={detectorMode}
              onChange={(e) => setDetectorMode(e.target.value as DetectorMode)}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-1.5 text-sm text-white"
            >
              <option value="coco_seg">COCO-80 Instance Seg (Default · General Scenes)</option>
              <option value="hybrid_detector_segmenter">Retail Detector v2 (3k) + U-Net Hybrid (Shelves &amp; Bottles)</option>
              <option value="retail_seg">Retail Seg v2 (3k · 16 Consumer Product Classes)</option>
            </select>
          </div>

          <div className="sm:col-span-2 lg:col-span-2 flex flex-wrap items-center gap-5 pt-4 text-xs text-slate-300">
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={onlyProductCandidates}
                onChange={(e) => setOnlyProductCandidates(e.target.checked)}
                className="rounded border-slate-600 bg-[#070B14] text-blue-500"
              />
              Separate context objects from catalog candidates
            </label>
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={allowDuplicate}
                onChange={(e) => setAllowDuplicate(e.target.checked)}
                className="rounded border-slate-600 bg-[#070B14] text-blue-500"
              />
              Allow duplicate SHA-256 re-run
            </label>
          </div>
        </div>

        {/* Live Byte Upload Progress + Cancellation */}
        {isUploading && (
          <div className="glass-panel rounded-xl p-4 space-y-3 border border-blue-500/35">
            <ProgressBar
              percent={uploadPercent}
              status="PROCESSING"
              label="Uploading video payload to FastAPI backend..."
            />
            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => uploadHandleRef.current?.abort()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 text-xs font-medium text-rose-200"
              >
                <StopCircle className="w-3.5 h-3.5" />
                Cancel Upload
              </button>
            </div>
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={demo || !selectedFile || isUploading}
            className="signal-btn inline-flex items-center gap-2 px-5 py-2.5 rounded-sm disabled:opacity-40 disabled:cursor-not-allowed font-mono text-xs uppercase tracking-wider"
          >
            <UploadCloud className="w-4 h-4" />
            {demo
              ? 'Live Upload Disabled in Demo Mode'
              : isUploading
              ? 'Uploading Video...'
              : 'Start Autonomous Extraction'}
          </button>
        </div>
      </form>

      {/* C2. Live Processing Visualization Workspace */}
      {uploadResult && (
        <section
          aria-live="polite"
          className="glass-panel rounded-xl p-6 space-y-5 border border-slate-700/80"
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              {uploadResult.is_duplicate ? (
                <AlertTriangle className="w-5 h-5 text-amber-400" />
              ) : (
                <CheckCircle2 className="w-5 h-5 text-emerald-400" />
              )}
              <div>
                <h2 className="text-base font-semibold text-white">
                  {uploadResult.is_duplicate
                    ? `Duplicate Video Matched to Job #${uploadResult.duplicate_of_job_id}`
                    : `Queued VideoJob #${uploadResult.job.id}`}
                </h2>
                <p className="text-xs text-slate-400">{uploadResult.message}</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {liveProgress && <JobStatusBadge status={liveProgress.status} />}
              {liveProgress && !isTerminal && (
                <button
                  type="button"
                  onClick={() => setCancelDialogOpen(true)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 text-xs text-rose-200"
                >
                  <StopCircle className="w-3.5 h-3.5" />
                  Cancel Job
                </button>
              )}
            </div>
          </div>

          {/* Accurate Stage Timeline */}
          {liveProgress && (
            <div className="space-y-4 pt-3 border-t border-slate-800">
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                {WORKER_STAGE_STEPS.map((step, i) => {
                  const done = liveProgress.status === 'COMPLETED' || i < activeStageIndex;
                  const active = !isTerminal && i === activeStageIndex;
                  return (
                    <div
                      key={step.key}
                      className={`rounded-lg border px-3 py-2 text-[11px] ${
                        done
                          ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
                          : active
                          ? 'border-blue-500/50 bg-blue-500/15 text-blue-200'
                          : 'border-slate-800 bg-[#070B14]/70 text-slate-500'
                      }`}
                    >
                      <div className="font-mono text-[10px] opacity-75">Stage 0{i + 1}</div>
                      <div className="font-semibold truncate mt-0.5">{step.label}</div>
                    </div>
                  );
                })}
              </div>

              <ProgressBar
                percent={liveProgress.progress_percent}
                status={liveProgress.status}
                label={`Current Worker Stage: ${liveProgress.current_stage}`}
              />

              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
                <div className="rounded-lg bg-[#070B14] border border-slate-800 p-2.5">
                  <div className="text-slate-500">Sampled Frames</div>
                  <div className="font-mono text-white font-semibold mt-0.5 tabular-nums">
                    {liveProgress.sampled_frames}
                  </div>
                </div>
                <div className="rounded-lg bg-[#070B14] border border-slate-800 p-2.5">
                  <div className="text-slate-500">Detections</div>
                  <div className="font-mono text-white font-semibold mt-0.5 tabular-nums">
                    {liveProgress.detections_count}
                  </div>
                </div>
                <div className="rounded-lg bg-[#070B14] border border-slate-800 p-2.5">
                  <div className="text-slate-500">ByteTrack IDs</div>
                  <div className="font-mono text-white font-semibold mt-0.5 tabular-nums">
                    {liveProgress.tracks_count}
                  </div>
                </div>
                <div className="rounded-lg bg-[#070B14] border border-slate-800 p-2.5">
                  <div className="text-slate-500">Products Generated</div>
                  <div className="font-mono text-white font-semibold mt-0.5 tabular-nums">
                    {generatedProductsQuery.data ? generatedProductsQuery.data.total : '—'}
                  </div>
                </div>
                <div className="rounded-lg bg-[#070B14] border border-slate-800 p-2.5">
                  <div className="text-slate-500">Review Candidates</div>
                  <div className="font-mono text-amber-300 font-semibold mt-0.5 tabular-nums">
                    {reviewCandidatesCount !== null ? reviewCandidatesCount : '—'}
                  </div>
                </div>
                <div className="rounded-lg bg-[#070B14] border border-slate-800 p-2.5">
                  <div className="text-slate-500">Duration</div>
                  <div className="font-mono text-white font-semibold mt-0.5 tabular-nums">
                    {liveProgress.processing_time_sec !== null
                      ? `${liveProgress.processing_time_sec.toFixed(2)}s`
                      : 'Running'}
                  </div>
                </div>
              </div>

              {liveProgress.status === 'FAILED' && (
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                  <span>{liveProgress.error_message || 'Job failed during processing.'}</span>
                  <button
                    type="button"
                    onClick={() => retryMutation.mutate(liveProgress.job_id)}
                    disabled={retryMutation.isPending}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-semibold shrink-0"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    Retry Job
                  </button>
                </div>
              )}

              {liveProgress.status === 'COMPLETED' && (
                <div className="space-y-3 pt-1">
                  {jobAgentQuery.data && jobAgentQuery.data.length > 0 && (
                    <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs space-y-1.5">
                      <div className="font-semibold text-slate-300">
                        Agent Actions Executed ({jobAgentQuery.data.length} logged steps):
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {jobAgentQuery.data.slice(0, 8).map((step) => (
                          <span
                            key={step.id}
                            className="font-mono text-[11px] px-2 py-0.5 rounded bg-slate-800 text-blue-300 border border-slate-700"
                          >
                            P#{step.product_id}: {step.selected_action}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-3">
                    <Link
                      to={`/jobs/${liveProgress.job_id}`}
                      className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white"
                    >
                      <FileVideo className="w-3.5 h-3.5" />
                      Video Intelligence Player
                    </Link>
                    <Link
                      to={`/catalog?video_job_id=${liveProgress.job_id}`}
                      className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
                    >
                      <Package className="w-3.5 h-3.5" />
                      Open Generated Products
                    </Link>
                    <Link
                      to={`/agent?job_id=${liveProgress.job_id}`}
                      className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-700 bg-[#070B14] hover:bg-slate-800 text-xs font-medium text-slate-200"
                    >
                      <Bot className="w-3.5 h-3.5 text-violet-400" />
                      Inspect Agent Decisions
                    </Link>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      <ConfirmDialog
        open={cancelDialogOpen}
        title={`Cancel VideoJob #${activeJobId}?`}
        description="Pending jobs cancel immediately. Active worker jobs stop safely at the next pipeline checkpoint without corrupting database records."
        confirmLabel="Confirm Cancel Job"
        busy={cancelJobMutation.isPending}
        onCancel={() => setCancelDialogOpen(false)}
        onConfirm={() => activeJobId !== null && cancelJobMutation.mutate(activeJobId)}
      />
    </div>
  );
};
