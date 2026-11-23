import rawDemoDataset from '../data/demoDataset.json';
import type {
  AgentEscalationSummary,
  AgentExecutionLog,
  AgentStatusResponse,
  AttributeCorrectionPayload,
  BulkApproveResponse,
  CorrectionHistoryEntry,
  DuplicateCandidate,
  DuplicateResolvePayload,
  HumanReviewDecisionPayload,
  JobProcessingSummary,
  JobProgress,
  JobStatus,
  OCRResult,
  PaginatedProductsResponse,
  PendingReviewQueueResponse,
  Product,
  ProductAsset,
  ProductAttribute,
  ProductIdentityEvidence,
  ProductObservation,
  ReviewStatus,
  SystemHealthResponse,
  SystemMetricsResponse,
  TrackEligibilityOverrideResponse,
  VideoJob,
} from '../types/api';

const DEMO_STORAGE_KEY = 'visionextract_v4_demo_state_v1';

interface DemoDatasetShape {
  metadata: {
    version: string;
    source: string;
    jobs_count: number;
    products_count: number;
    observations_count: number;
    assets_count: number;
    copied_assets_count: number;
    missing_assets_count: number;
    ocr_results_count: number;
    duplicate_candidates_count: number;
    agent_logs_count: number;
  };
  asset_urls: Record<string, string>;
  video_urls: Record<string, string>;
  product_embedding_dims: Record<
    string,
    { visual_embedding_dim: number; color_histogram_dim: number }
  >;
  jobs: VideoJob[];
  products: Product[];
  observations: ProductObservation[];
  assets: ProductAsset[];
  ocr_results: OCRResult[];
  attributes: ProductAttribute[];
  duplicate_candidates: DuplicateCandidate[];
  agent_logs: AgentExecutionLog[];
}

interface MutableDemoState {
  products: Product[];
  duplicate_candidates: DuplicateCandidate[];
  observations: ProductObservation[];
  nextCorrectionId: number;
  modifiedCount: number;
}

const BASE_DATASET = rawDemoDataset as unknown as DemoDatasetShape;

let _demoModeOverride: boolean | null = null;
let _memoryState: MutableDemoState | null = null;

export function isDemoMode(): boolean {
  if (_demoModeOverride !== null) {
    return _demoModeOverride;
  }
  return String(import.meta.env.VITE_DEMO_MODE || '').toLowerCase() === 'true';
}

export function setDemoModeOverride(enabled: boolean | null): void {
  _demoModeOverride = enabled;
}

function deepClone<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T;
}

function createFreshState(): MutableDemoState {
  return {
    products: deepClone(BASE_DATASET.products),
    duplicate_candidates: deepClone(BASE_DATASET.duplicate_candidates),
    observations: deepClone(BASE_DATASET.observations),
    nextCorrectionId: 1,
    modifiedCount: 0,
  };
}

function loadDemoState(): MutableDemoState {
  if (_memoryState) {
    return _memoryState;
  }
  if (typeof window !== 'undefined' && window.sessionStorage) {
    try {
      const saved = window.sessionStorage.getItem(DEMO_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as MutableDemoState;
        if (
          parsed &&
          Array.isArray(parsed.products) &&
          Array.isArray(parsed.duplicate_candidates) &&
          Array.isArray(parsed.observations)
        ) {
          _memoryState = parsed;
          return _memoryState;
        }
      }
    } catch {
      // Ignore corrupt sessionStorage and restore clean baseline
    }
  }
  _memoryState = createFreshState();
  return _memoryState;
}

function persistDemoState(state: MutableDemoState): void {
  _memoryState = state;
  if (typeof window !== 'undefined' && window.sessionStorage) {
    try {
      window.sessionStorage.setItem(DEMO_STORAGE_KEY, JSON.stringify(state));
    } catch {
      // Ignore quota errors in restricted browsers
    }
  }
}

export function resetDemoState(): void {
  _memoryState = createFreshState();
  if (typeof window !== 'undefined' && window.sessionStorage) {
    try {
      window.sessionStorage.removeItem(DEMO_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  }
}

export function getDemoModificationCount(): number {
  return loadDemoState().modifiedCount;
}

export function getDemoDatasetMetadata() {
  return BASE_DATASET.metadata;
}

export function getDemoAssetFileUrl(assetId: number | null | undefined): string | null {
  if (!assetId || !Number.isFinite(assetId) || assetId <= 0) {
    return null;
  }
  return BASE_DATASET.asset_urls[String(assetId)] ?? null;
}

export function getDemoJobVideoUrl(jobId: number | null | undefined): string | null {
  if (!jobId || !Number.isFinite(jobId) || jobId <= 0) {
    return null;
  }
  return BASE_DATASET.video_urls[String(jobId)] ?? null;
}

export interface DemoErrorFactory {
  (status: number, detail: string): Error;
}

function csvEscape(val: unknown): string {
  const s = val === null || val === undefined ? '' : String(val);
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function buildDemoCatalogExport(
  endpointPath: string,
  createError: DemoErrorFactory
): { blob: Blob; filename: string } {
  const state = loadDemoState();
  const [pathOnly, queryStr] = endpointPath.split('?');
  const qs = new URLSearchParams(queryStr || '');
  const reviewStatus = qs.get('review_status') || '';
  const jobIdParam = qs.get('video_job_id');
  const jobIdFilter = jobIdParam ? Number(jobIdParam) : null;

  let filtered = state.products.filter((p) => !p.is_archived);
  if (reviewStatus) {
    filtered = filtered.filter((p) => p.review_status === reviewStatus);
  }
  if (jobIdFilter !== null && Number.isFinite(jobIdFilter)) {
    filtered = filtered.filter((p) => p.primary_video_job_id === jobIdFilter);
  }

  if (pathOnly.endsWith('/catalog.json')) {
    const payload = {
      export_mode: 'demo_browser_local',
      dataset_source: BASE_DATASET.metadata.source,
      exported_at: new Date().toISOString(),
      total_products: filtered.length,
      products: filtered,
    };
    return {
      blob: new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }),
      filename: 'visionextract_demo_catalog.json',
    };
  }

  if (pathOnly.endsWith('/catalog.csv')) {
    const headers = [
      'id',
      'primary_video_job_id',
      'canonical_name',
      'category',
      'brand',
      'size_or_weight',
      'primary_color',
      'secondary_color',
      'barcode_value',
      'is_verified_identity',
      'review_status',
      'approval_source',
      'overall_confidence',
      'identity_confidence',
      'ocr_confidence',
      'segmentation_quality_score',
      'observation_count',
      'detected_text_summary',
      'version',
    ];
    const lines = [
      headers.join(','),
      ...filtered.map((p) =>
        headers.map((h) => csvEscape((p as unknown as Record<string, unknown>)[h])).join(',')
      ),
    ];
    return {
      blob: new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' }),
      filename: 'visionextract_demo_catalog.csv',
    };
  }

  throw createError(
    501,
    'ZIP asset archive packaging requires the local FastAPI backend. Use JSON or CSV export in static Demo Mode.'
  );
}

export function createDemoApiClient(createError: DemoErrorFactory) {
  return {
    getAuthStatus: async () => ({
      auth_enforced: false,
      public_deployment_mode: true,
      authenticated: true,
      operator_label: 'demo_visitor',
      csrf_required: false,
    }),

    loginSession: async (_token: string, operator_label: string) => ({
      authenticated: true,
      operator_label: operator_label || 'demo_visitor',
      expires_in_sec: 86400,
    }),

    logoutSession: async () => ({ authenticated: false }),

    getSystemHealth: async (): Promise<SystemHealthResponse> => ({
      status: 'ok',
      service: 'VisionExtract V4 Interactive Demo',
      version: BASE_DATASET.metadata.version,
      cuda_available: false,
      gpu_name: 'Static Demo Replay (Recorded on RTX 4050)',
      resnet_unet_checkpoint_exists: true,
      resnet_unet_recorded_val_iou: 0.6299,
      yolo_checkpoint_exists: true,
      retail_detector_checkpoint_exists: true,
      detector_mode: 'coco_seg',
      worker_id: 'static-demo-replay',
      worker_running: false,
      review_auth_enforced: false,
      public_deployment_mode: true,
      pretrained_detector_limitations:
        'Static Demo Mode replays real outputs recorded by the VisionExtract V4 GPU pipeline across five evaluation videos. Browser edits stay local to your session.',
    }),

    getSystemMetrics: async (): Promise<SystemMetricsResponse> => {
      const state = loadDemoState();
      const jobs = BASE_DATASET.jobs;
      const activeProducts = state.products.filter((p) => !p.is_archived);
      const pendingReview = activeProducts.filter(
        (p) => p.review_status === 'PENDING_REVIEW' || p.review_status === 'NEEDS_REVIEW'
      ).length;
      const approved = activeProducts.filter((p) => p.review_status === 'APPROVED');
      const autoApproved = approved.filter((p) => p.approval_source === 'AUTO_AGENT').length;
      const humanApproved = approved.filter((p) => p.approval_source === 'HUMAN_REVIEWER').length;
      const rejected = activeProducts.filter((p) => p.review_status === 'REJECTED').length;
      const pendingDups = state.duplicate_candidates.filter(
        (d) => !d.resolution_action && d.review_status !== 'APPROVED'
      ).length;

      const actionCounts = new Map<string, number>();
      let escalations = 0;
      for (const log of BASE_DATASET.agent_logs) {
        actionCounts.set(log.selected_action, (actionCounts.get(log.selected_action) || 0) + 1);
        if (
          log.state_after === 'ESCALATED_TO_HUMAN_REVIEW' ||
          log.state_after === 'FAILED_ESCALATED'
        ) {
          escalations += 1;
        }
      }

      const trendMap = new Map<
        string,
        { date: string; completed: number; failed: number; cancelled: number; active: number; total: number }
      >();
      for (const j of jobs) {
        const day = (j.created_at || '2026-11-22').slice(0, 10);
        const row = trendMap.get(day) || {
          date: day,
          completed: 0,
          failed: 0,
          cancelled: 0,
          active: 0,
          total: 0,
        };
        row.total += 1;
        if (j.status === 'COMPLETED') row.completed += 1;
        else if (j.status === 'FAILED') row.failed += 1;
        else if (j.status === 'CANCELLED') row.cancelled += 1;
        else row.active += 1;
        trendMap.set(day, row);
      }

      const completedJobs = jobs.filter((j) => j.status === 'COMPLETED').length;
      const failedJobs = jobs.filter((j) => j.status === 'FAILED').length;
      const cancelledJobs = jobs.filter((j) => j.status === 'CANCELLED').length;
      const activeJobs = jobs.length - completedJobs - failedJobs - cancelledJobs;

      return {
        total_jobs: jobs.length,
        completed_jobs: completedJobs,
        failed_jobs: failedJobs,
        cancelled_jobs: cancelledJobs,
        active_jobs: activeJobs,
        total_products: activeProducts.length,
        pending_review_products: pendingReview,
        approved_products: approved.length,
        auto_approved_products: autoApproved,
        human_approved_products: humanApproved,
        rejected_products: rejected,
        pending_duplicates: pendingDups,
        total_agent_steps: BASE_DATASET.agent_logs.length,
        total_escalations: escalations,
        review_auth_enforced: false,
        job_status_breakdown: {
          COMPLETED: completedJobs,
          FAILED: failedJobs,
          CANCELLED: cancelledJobs,
          ACTIVE: activeJobs,
        },
        agent_action_distribution: Array.from(actionCounts.entries())
          .map(([action, count]) => ({ action, count }))
          .sort((a, b) => b.count - a.count),
        job_completion_trend: Array.from(trendMap.values()).sort((a, b) =>
          a.date.localeCompare(b.date)
        ),
      };
    },

    listJobs: async (params?: {
      status?: JobStatus;
      limit?: number;
      offset?: number;
    }): Promise<VideoJob[]> => {
      let rows = [...BASE_DATASET.jobs];
      if (params?.status) {
        rows = rows.filter((j) => j.status === params.status);
      }
      const offset = params?.offset ?? 0;
      const limit = params?.limit ?? 100;
      return rows.slice(offset, offset + limit);
    },

    getJob: async (jobId: number): Promise<VideoJob> => {
      const job = BASE_DATASET.jobs.find((j) => j.id === jobId);
      if (!job) throw createError(404, `Demo VideoJob #${jobId} not found`);
      return job;
    },

    getJobProgress: async (jobId: number): Promise<JobProgress> => {
      const job = BASE_DATASET.jobs.find((j) => j.id === jobId);
      if (!job) throw createError(404, `Demo VideoJob #${jobId} not found`);
      return {
        job_id: job.id,
        status: job.status,
        current_stage: job.current_stage,
        progress_percent: job.progress_percent,
        retry_count: job.retry_count,
        max_retries: job.max_retries,
        worker_lock_id: job.worker_lock_id,
        sampled_frames: job.sampled_frames,
        detections_count: job.detections_count,
        tracks_count: job.tracks_count,
        processing_time_sec: job.processing_time_sec,
        error_message: job.error_message,
        updated_at: job.updated_at,
      };
    },

    getJobSummary: async (jobId: number): Promise<JobProcessingSummary> => {
      const state = loadDemoState();
      const job = BASE_DATASET.jobs.find((j) => j.id === jobId);
      if (!job) throw createError(404, `Demo VideoJob #${jobId} not found`);

      const jobObs = state.observations.filter((o) => o.video_job_id === jobId);
      const jobProds = state.products.filter(
        (p) => p.primary_video_job_id === jobId && !p.is_archived
      );
      const jobLogs = BASE_DATASET.agent_logs.filter((l) => l.video_job_id === jobId);
      const jobDups = state.duplicate_candidates.filter((d) => d.video_job_id === jobId);

      // Build sampled timeline
      const frameMap = new Map<
        number,
        {
          frame_index: number;
          timestamp_sec: number;
          detections: number;
          catalog_detections: number;
          context_detections: number;
        }
      >();
      for (const o of jobObs) {
        const entry = frameMap.get(o.frame_index) || {
          frame_index: o.frame_index,
          timestamp_sec: o.timestamp_sec,
          detections: 0,
          catalog_detections: 0,
          context_detections: 0,
        };
        entry.detections += 1;
        if (o.is_coco_product_candidate) entry.catalog_detections += 1;
        else entry.context_detections += 1;
        frameMap.set(o.frame_index, entry);
      }

      // Build track summaries
      const trackMap = new Map<number, ProductObservation[]>();
      for (const o of jobObs) {
        const tid = o.track_id ?? o.id;
        const list = trackMap.get(tid) || [];
        list.push(o);
        trackMap.set(tid, list);
      }

      const tracks = Array.from(trackMap.entries())
        .map(([tid, obsList]) => {
          const sorted = [...obsList].sort((a, b) => a.frame_index - b.frame_index);
          const rep = sorted.find((x) => x.is_representative_frame) || sorted[0];
          const prod = jobProds.find(
            (p) => p.id === rep.product_id || p.source_track_ids_json.includes(tid)
          );
          const isCand = Boolean(rep.is_coco_product_candidate);
          const meanConf =
            sorted.reduce((acc, x) => acc + x.detection_confidence, 0) / Math.max(1, sorted.length);
          const gateStatus = (prod?.quality_summary_json?.quality_gate_status ??
            null) as JobProcessingSummary['tracks'][number]['quality_gate_status'];
          return {
            track_id: tid,
            category: prod?.category || rep.coco_class_name,
            is_catalog_candidate: isCand,
            role: (isCand ? 'CATALOG_CANDIDATE' : 'CONTEXT_OBJECT') as
              | 'CATALOG_CANDIDATE'
              | 'CONTEXT_OBJECT',
            observation_count: sorted.length,
            first_frame_index: sorted[0].frame_index,
            last_frame_index: sorted[sorted.length - 1].frame_index,
            first_timestamp_sec: sorted[0].timestamp_sec,
            last_timestamp_sec: sorted[sorted.length - 1].timestamp_sec,
            mean_confidence: meanConf,
            representative_observation_id: rep.id,
            product_id: prod?.id ?? rep.product_id,
            review_status: prod?.review_status ?? null,
            quality_gate_status: gateStatus,
          };
        })
        .sort((a, b) => a.track_id - b.track_id);

      const catalogCandidates = tracks.filter((t) => t.is_catalog_candidate).length;
      const contextObjects = tracks.length - catalogCandidates;
      const catalogReady = jobProds.filter(
        (p) => p.quality_summary_json?.quality_gate_status === 'CATALOG_READY'
      ).length;
      const extractionFailed = jobProds.filter(
        (p) => p.quality_summary_json?.quality_gate_status === 'EXTRACTION_FAILED'
      ).length;
      const reviewReq = jobProds.filter(
        (p) => p.review_status === 'NEEDS_REVIEW' || p.review_status === 'PENDING_REVIEW'
      ).length;
      const approved = jobProds.filter((p) => p.review_status === 'APPROVED').length;
      const rejected = jobProds.filter((p) => p.review_status === 'REJECTED').length;
      const agentRetries = jobLogs.filter((l) => l.retry_number > 0).length;
      const agentEscalations = jobLogs.filter(
        (l) =>
          l.state_after === 'ESCALATED_TO_HUMAN_REVIEW' || l.state_after === 'FAILED_ESCALATED'
      ).length;

      return {
        job,
        catalog_mode: String(job.processing_params_json?.catalog_mode || 'packaged_products'),
        total_frames: job.total_frames ?? job.sampled_frames,
        sampled_frames: job.sampled_frames,
        detection_count: job.detections_count,
        unique_tracks: tracks.length,
        catalog_candidates: catalogCandidates,
        context_objects: contextObjects,
        quality_gated_products: jobProds.length,
        catalog_ready_products: catalogReady,
        extraction_failed_products: extractionFailed,
        review_required_products: reviewReq,
        approved_products: approved,
        rejected_products: rejected,
        agent_steps: jobLogs.length,
        agent_retries: agentRetries,
        agent_escalations: agentEscalations,
        processing_time_sec: job.processing_time_sec,
        sampled_timeline: Array.from(frameMap.values()).sort(
          (a, b) => a.frame_index - b.frame_index
        ),
        tracks,
        duplicate_candidates: jobDups,
      };
    },

    getCatalogModes: async () => ({
      modes: {
        packaged_products: {
          label: 'Packaged Products',
          description: 'Retail consumer goods, bottles, cups, and packaged merchandise.',
        },
        general_objects: {
          label: 'General Objects',
          description: 'Broad object extraction across non-living COCO categories.',
        },
        furniture_and_electronics: {
          label: 'Furniture & Electronics',
          description: 'Workspace electronics, appliances, and home furnishings.',
        },
      },
    }),

    overrideTrackEligibility: async (
      jobId: number,
      trackId: number,
      payload: { is_catalog_candidate: boolean; reviewer: string; reason: string }
    ): Promise<TrackEligibilityOverrideResponse> => {
      const state = loadDemoState();
      const matchingObs = state.observations.filter(
        (o) => o.video_job_id === jobId && o.track_id === trackId
      );
      for (const o of matchingObs) {
        o.is_coco_product_candidate = payload.is_catalog_candidate;
      }
      state.modifiedCount += 1;
      persistDemoState(state);
      return {
        job_id: jobId,
        track_id: trackId,
        is_catalog_candidate: payload.is_catalog_candidate,
        role: payload.is_catalog_candidate ? 'CATALOG_CANDIDATE' : 'CONTEXT_OBJECT',
        product_id: matchingObs[0]?.product_id ?? null,
      };
    },

    retryJob: async (_jobId: number): Promise<VideoJob> => {
      throw createError(
        400,
        'Live GPU job re-queuing is disabled in static Demo Mode. Explore the five recorded evaluation jobs instead.'
      );
    },

    cancelJob: async (_jobId: number): Promise<VideoJob> => {
      throw createError(400, 'Live worker cancellation is disabled in static Demo Mode.');
    },

    getJobObservations: async (
      jobId: number,
      representativeOnly = false,
      limit = 1000
    ): Promise<ProductObservation[]> => {
      const state = loadDemoState();
      let rows = state.observations.filter((o) => o.video_job_id === jobId);
      if (representativeOnly) {
        rows = rows.filter((o) => o.is_representative_frame);
      }
      return rows.slice(0, limit);
    },

    getJobAssets: async (jobId: number, limit = 1000): Promise<ProductAsset[]> => {
      return BASE_DATASET.assets.filter((a) => a.video_job_id === jobId).slice(0, limit);
    },

    listProductsPaged: async (params?: {
      review_status?: ReviewStatus;
      category?: string;
      brand?: string;
      video_job_id?: number;
      search?: string;
      sort_by?: 'created_at' | 'overall_confidence' | 'observation_count' | 'canonical_name';
      sort_dir?: 'asc' | 'desc';
      limit?: number;
      offset?: number;
    }): Promise<PaginatedProductsResponse> => {
      const state = loadDemoState();
      let rows = state.products.filter((p) => !p.is_archived);
      if (params?.review_status) {
        rows = rows.filter((p) => p.review_status === params.review_status);
      }
      if (params?.category) {
        const cat = params.category.trim().toLowerCase();
        rows = rows.filter((p) => p.category.toLowerCase().includes(cat));
      }
      if (params?.brand) {
        const br = params.brand.trim().toLowerCase();
        rows = rows.filter((p) => p.brand.toLowerCase().includes(br));
      }
      if (params?.video_job_id !== undefined) {
        rows = rows.filter((p) => p.primary_video_job_id === params.video_job_id);
      }
      if (params?.search) {
        const q = params.search.trim().toLowerCase();
        rows = rows.filter(
          (p) =>
            p.canonical_name.toLowerCase().includes(q) ||
            p.category.toLowerCase().includes(q) ||
            p.brand.toLowerCase().includes(q) ||
            p.detected_text_summary.toLowerCase().includes(q) ||
            p.primary_color.toLowerCase().includes(q)
        );
      }

      const sortBy = params?.sort_by || 'created_at';
      const dir = params?.sort_dir === 'asc' ? 1 : -1;
      rows.sort((a, b) => {
        if (sortBy === 'overall_confidence') {
          return (a.overall_confidence - b.overall_confidence) * dir;
        }
        if (sortBy === 'observation_count') {
          return (a.observation_count - b.observation_count) * dir;
        }
        if (sortBy === 'canonical_name') {
          return a.canonical_name.localeCompare(b.canonical_name) * dir;
        }
        return (a.id - b.id) * dir;
      });

      const offset = params?.offset ?? 0;
      const limit = params?.limit ?? 12;
      return {
        total: rows.length,
        limit,
        offset,
        items: deepClone(rows.slice(offset, offset + limit)),
      };
    },

    getProduct: async (productId: number): Promise<Product> => {
      const state = loadDemoState();
      const prod = state.products.find((p) => p.id === productId);
      if (!prod) throw createError(404, `Demo Product #${productId} not found`);
      return deepClone(prod);
    },

    getProductObservations: async (productId: number): Promise<ProductObservation[]> => {
      const state = loadDemoState();
      return deepClone(state.observations.filter((o) => o.product_id === productId));
    },

    getProductAssets: async (productId: number): Promise<ProductAsset[]> => {
      return deepClone(BASE_DATASET.assets.filter((a) => a.product_id === productId));
    },

    getProductAttributes: async (productId: number): Promise<ProductAttribute[]> => {
      return deepClone(BASE_DATASET.attributes.filter((a) => a.product_id === productId));
    },

    getProductOcr: async (productId: number): Promise<OCRResult[]> => {
      return deepClone(BASE_DATASET.ocr_results.filter((r) => r.product_id === productId));
    },

    getProductIdentity: async (productId: number): Promise<ProductIdentityEvidence> => {
      const state = loadDemoState();
      const prod = state.products.find((p) => p.id === productId);
      if (!prod) throw createError(404, `Demo Product #${productId} not found`);
      const dims = BASE_DATASET.product_embedding_dims[String(productId)] || {
        visual_embedding_dim: 512,
        color_histogram_dim: 144,
      };
      const linkedDups = state.duplicate_candidates
        .filter((d) => d.product_a_id === productId || d.product_b_id === productId)
        .map((d) => ({
          id: d.id,
          product_a_id: d.product_a_id,
          product_b_id: d.product_b_id,
          composite_similarity: d.composite_similarity,
          decision: d.decision,
          resolution_action: d.resolution_action,
          reason: d.reason,
          evidence: d.evidence_json,
        }));
      return {
        product_id: prod.id,
        canonical_name: prod.canonical_name,
        is_verified_identity: prod.is_verified_identity,
        identity_confidence: prod.identity_confidence,
        source_track_ids: prod.source_track_ids_json,
        representative_observation_id: prod.representative_observation_id,
        visual_embedding_dim: dims.visual_embedding_dim,
        color_histogram_dim: dims.color_histogram_dim,
        identity_evidence: prod.identity_evidence_json,
        quality_summary: prod.quality_summary_json,
        duplicate_candidates: linkedDups,
      };
    },

    getProductHistory: async (productId: number): Promise<CorrectionHistoryEntry[]> => {
      const state = loadDemoState();
      const prod = state.products.find((p) => p.id === productId);
      return deepClone(prod?.correction_history ?? []);
    },

    getPendingReviewQueue: async (limit = 50, offset = 0): Promise<PendingReviewQueueResponse> => {
      const state = loadDemoState();
      const pendingProducts = state.products.filter(
        (p) =>
          !p.is_archived &&
          (p.review_status === 'PENDING_REVIEW' || p.review_status === 'NEEDS_REVIEW')
      );
      const pendingDups = state.duplicate_candidates.filter(
        (d) => !d.resolution_action && d.review_status !== 'APPROVED'
      );
      return {
        pending_products_count: pendingProducts.length,
        pending_duplicates_count: pendingDups.length,
        products: deepClone(pendingProducts.slice(offset, offset + limit)),
        duplicate_candidates: deepClone(pendingDups),
      };
    },

    correctProductAttributes: async (
      productId: number,
      payload: AttributeCorrectionPayload
    ): Promise<Product> => {
      const state = loadDemoState();
      const prod = state.products.find((p) => p.id === productId);
      if (!prod) throw createError(404, `Demo Product #${productId} not found`);
      if (payload.expected_version !== undefined && payload.expected_version !== prod.version) {
        throw createError(
          409,
          `Version conflict: expected ${payload.expected_version}, current is ${prod.version}.`
        );
      }

      const editableFields = [
        'canonical_name',
        'category',
        'subcategory',
        'brand',
        'description',
        'primary_color',
        'secondary_color',
        'size_or_weight',
        'variant',
        'barcode_value',
      ] as const;

      const nowIso = new Date().toISOString();
      for (const field of editableFields) {
        const nextVal = payload[field];
        if (nextVal !== undefined && String(nextVal) !== String(prod[field] ?? '')) {
          const prevVal = prod[field] ?? '';
          prod.correction_history.unshift({
            id: state.nextCorrectionId++,
            product_id: prod.id,
            field_name: field,
            previous_value: String(prevVal),
            new_value: String(nextVal),
            correction_reason: payload.correction_reason || 'Browser-local demo correction',
            corrected_by: payload.corrected_by || 'demo_visitor',
            previous_review_status: prod.review_status,
            new_review_status: prod.review_status,
            created_at: nowIso,
          });
          (prod as unknown as Record<string, unknown>)[field] = nextVal;
        }
      }
      if (payload.brand && payload.brand.toLowerCase() !== 'unknown') {
        prod.is_verified_identity = true;
      }
      prod.version += 1;
      prod.updated_at = nowIso;
      state.modifiedCount += 1;
      persistDemoState(state);
      return deepClone(prod);
    },

    approveProduct: async (
      productId: number,
      payload: HumanReviewDecisionPayload
    ): Promise<Product> => {
      const state = loadDemoState();
      const prod = state.products.find((p) => p.id === productId);
      if (!prod) throw createError(404, `Demo Product #${productId} not found`);
      if (payload.expected_version !== undefined && payload.expected_version !== prod.version) {
        throw createError(
          409,
          `Version conflict: expected ${payload.expected_version}, current is ${prod.version}.`
        );
      }
      const nowIso = new Date().toISOString();
      const prevStatus = prod.review_status;
      prod.review_status = 'APPROVED';
      prod.approval_source = 'HUMAN_REVIEWER';
      prod.approved_by = payload.reviewer || 'demo_visitor';
      prod.approved_at = nowIso;
      prod.review_reason = null;
      prod.version += 1;
      prod.updated_at = nowIso;
      prod.correction_history.unshift({
        id: state.nextCorrectionId++,
        product_id: prod.id,
        field_name: 'review_status',
        previous_value: prevStatus,
        new_value: 'APPROVED',
        correction_reason: payload.reason || 'Approved in Demo Mode',
        corrected_by: payload.reviewer || 'demo_visitor',
        previous_review_status: prevStatus,
        new_review_status: 'APPROVED',
        created_at: nowIso,
      });
      state.modifiedCount += 1;
      persistDemoState(state);
      return deepClone(prod);
    },

    rejectProduct: async (
      productId: number,
      payload: HumanReviewDecisionPayload
    ): Promise<Product> => {
      const state = loadDemoState();
      const prod = state.products.find((p) => p.id === productId);
      if (!prod) throw createError(404, `Demo Product #${productId} not found`);
      if (payload.expected_version !== undefined && payload.expected_version !== prod.version) {
        throw createError(
          409,
          `Version conflict: expected ${payload.expected_version}, current is ${prod.version}.`
        );
      }
      const nowIso = new Date().toISOString();
      const prevStatus = prod.review_status;
      prod.review_status = 'REJECTED';
      prod.approval_source = 'HUMAN_REVIEWER';
      prod.approved_by = payload.reviewer || 'demo_visitor';
      prod.review_reason = payload.reason || 'Rejected in Demo Mode';
      prod.version += 1;
      prod.updated_at = nowIso;
      prod.correction_history.unshift({
        id: state.nextCorrectionId++,
        product_id: prod.id,
        field_name: 'review_status',
        previous_value: prevStatus,
        new_value: 'REJECTED',
        correction_reason: payload.reason || 'Rejected in Demo Mode',
        corrected_by: payload.reviewer || 'demo_visitor',
        previous_review_status: prevStatus,
        new_review_status: 'REJECTED',
        created_at: nowIso,
      });
      state.modifiedCount += 1;
      persistDemoState(state);
      return deepClone(prod);
    },

    bulkApproveProducts: async (payload: {
      items: Array<{ product_id: number; expected_version?: number }>;
      reviewer: string;
      reason: string;
    }): Promise<BulkApproveResponse> => {
      const state = loadDemoState();
      const approvedIds: number[] = [];
      const conflicts: BulkApproveResponse['conflicts'] = [];
      const missingIds: number[] = [];
      const nowIso = new Date().toISOString();

      for (const item of payload.items) {
        const prod = state.products.find((p) => p.id === item.product_id);
        if (!prod) {
          missingIds.push(item.product_id);
          continue;
        }
        if (item.expected_version !== undefined && item.expected_version !== prod.version) {
          conflicts.push({
            product_id: prod.id,
            expected_version: item.expected_version,
            current_version: prod.version,
          });
          continue;
        }
        const prevStatus = prod.review_status;
        prod.review_status = 'APPROVED';
        prod.approval_source = 'HUMAN_REVIEWER';
        prod.approved_by = payload.reviewer || 'demo_visitor';
        prod.approved_at = nowIso;
        prod.review_reason = null;
        prod.version += 1;
        prod.updated_at = nowIso;
        prod.correction_history.unshift({
          id: state.nextCorrectionId++,
          product_id: prod.id,
          field_name: 'review_status',
          previous_value: prevStatus,
          new_value: 'APPROVED',
          correction_reason: payload.reason || 'Bulk approved in Demo Mode',
          corrected_by: payload.reviewer || 'demo_visitor',
          previous_review_status: prevStatus,
          new_review_status: 'APPROVED',
          created_at: nowIso,
        });
        approvedIds.push(prod.id);
      }

      if (approvedIds.length > 0) {
        state.modifiedCount += 1;
        persistDemoState(state);
      }

      return {
        approved_count: approvedIds.length,
        approved_ids: approvedIds,
        conflicts,
        missing_ids: missingIds,
      };
    },

    resolveDuplicate: async (
      candidateId: number,
      payload: DuplicateResolvePayload
    ): Promise<DuplicateCandidate> => {
      const state = loadDemoState();
      const dup = state.duplicate_candidates.find((d) => d.id === candidateId);
      if (!dup) throw createError(404, `Demo DuplicateCandidate #${candidateId} not found`);

      const nowIso = new Date().toISOString();
      dup.resolution_action = payload.action;
      dup.resolved_by = payload.resolved_by || 'demo_visitor';
      dup.resolved_at = nowIso;
      dup.review_status = 'APPROVED';

      if (payload.action === 'MERGE' && dup.product_a_id && dup.product_b_id) {
        const primaryId = payload.primary_product_id || dup.product_a_id;
        const secondaryId = primaryId === dup.product_a_id ? dup.product_b_id : dup.product_a_id;
        dup.merged_into_product_id = primaryId;
        const primary = state.products.find((p) => p.id === primaryId);
        const secondary = state.products.find((p) => p.id === secondaryId);
        if (primary && secondary) {
          secondary.is_archived = true;
          primary.source_track_ids_json = Array.from(
            new Set([...primary.source_track_ids_json, ...secondary.source_track_ids_json])
          );
          primary.observation_count += secondary.observation_count;
          primary.version += 1;
          primary.updated_at = nowIso;
        }
      }

      state.modifiedCount += 1;
      persistDemoState(state);
      return deepClone(dup);
    },

    getAgentStatus: async (): Promise<AgentStatusResponse> => ({
      agent_mode: 'policy',
      provider: 'deterministic_policy (recorded replay)',
      model_name: 'visionextract_policy_fsm_v4',
      fallback_mode: 'policy',
      fallback_enabled: true,
      provider_timeout_sec: 30.0,
      max_steps_per_product: 6,
      max_tool_calls_per_product: 6,
      max_retries_per_tool: 2,
      tools: [
        { name: 'inspect_product_evidence', description: 'Inspect persisted observations, quality, and OCR tokens', parameters: {} },
        { name: 'verify_product_attributes', description: 'Validate brand, quantity, and GS1 barcode against OCR', parameters: {} },
        { name: 'compare_duplicate_candidates', description: 'Compare multi-modal embedding, color, OCR, and co-occurrence', parameters: {} },
        { name: 'request_additional_ocr', description: 'Run EasyOCR on unprocessed sharp alternative frames', parameters: {} },
        { name: 'request_segmentation_refinement', description: 'Refine ROI segmentation or switch to sharper frame', parameters: {} },
        { name: 'classify_merchandise_relevance', description: 'Classify PRODUCT vs UNCERTAIN vs CONTEXT_OBJECT', parameters: {} },
        { name: 'escalate_to_human_review', description: 'Escalate product to human review with grounded reasons', parameters: {} },
        { name: 'propose_catalog_decision', description: 'Propose final APPROVE or ESCALATE subject to safety gate', parameters: {} },
      ],
    }),

    listAgentLogs: async (params?: {
      video_job_id?: number;
      product_id?: number;
      selected_action?: string;
      state_after?: string;
      succeeded?: boolean;
      limit?: number;
      offset?: number;
    }): Promise<AgentExecutionLog[]> => {
      let rows = [...BASE_DATASET.agent_logs];
      if (params?.video_job_id !== undefined) {
        rows = rows.filter((l) => l.video_job_id === params.video_job_id);
      }
      if (params?.product_id !== undefined) {
        rows = rows.filter((l) => l.product_id === params.product_id);
      }
      if (params?.selected_action) {
        rows = rows.filter((l) => l.selected_action === params.selected_action);
      }
      if (params?.state_after) {
        rows = rows.filter((l) => l.state_after === params.state_after);
      }
      if (params?.succeeded !== undefined) {
        rows = rows.filter((l) => l.succeeded === params.succeeded);
      }
      const offset = params?.offset ?? 0;
      const limit = params?.limit ?? 150;
      return deepClone(rows.slice(offset, offset + limit));
    },

    getJobAgentHistory: async (jobId: number): Promise<AgentExecutionLog[]> => {
      return deepClone(BASE_DATASET.agent_logs.filter((l) => l.video_job_id === jobId));
    },

    getProductAgentDecisions: async (productId: number): Promise<AgentExecutionLog[]> => {
      return deepClone(BASE_DATASET.agent_logs.filter((l) => l.product_id === productId));
    },

    getAgentEscalations: async (videoJobId?: number): Promise<AgentEscalationSummary[]> => {
      let rows = BASE_DATASET.agent_logs.filter(
        (l) =>
          l.state_after === 'ESCALATED_TO_HUMAN_REVIEW' || l.state_after === 'FAILED_ESCALATED'
      );
      if (videoJobId !== undefined) {
        rows = rows.filter((l) => l.video_job_id === videoJobId);
      }
      return rows.map((l) => ({
        log_id: l.id,
        video_job_id: l.video_job_id,
        product_id: l.product_id,
        terminal_state: l.state_after,
        selected_action: l.selected_action,
        escalation_reason: l.decision_reason,
        evidence_snapshot: l.evidence_snapshot_json,
        created_at: l.created_at,
      }));
    },
  };
}
