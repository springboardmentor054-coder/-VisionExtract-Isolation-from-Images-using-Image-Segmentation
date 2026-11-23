import {
  buildDemoCatalogExport,
  createDemoApiClient,
  getDemoAssetFileUrl,
  getDemoJobVideoUrl,
  isDemoMode,
} from './demoProvider';
import type {
  AgentEscalationSummary,
  AgentExecutionLog,
  AgentStatusResponse,
  AttributeCorrectionPayload,
  BulkApproveResponse,
  CatalogMode,
  CorrectionHistoryEntry,
  DetectorMode,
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
  VideoUploadResponse,
} from '../types/api';

const DEFAULT_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  detail: string;
  requestId?: string;

  constructor(status: number, detail: string, requestId?: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.requestId = requestId;
  }
}

let _configuredBaseUrl = DEFAULT_BASE_URL;
let _reviewerToken = '';

export function setApiBaseUrl(url: string): void {
  _configuredBaseUrl = url.replace(/\/+$/, '');
}

export function getApiBaseUrl(): string {
  return _configuredBaseUrl;
}

export function setReviewerAuthToken(token: string): void {
  _reviewerToken = token.trim();
}

export function buildApiUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${_configuredBaseUrl}${normalized}`;
}

export function getSafeAssetFileUrl(assetId: number | null | undefined): string | null {
  if (!assetId || !Number.isFinite(assetId) || assetId <= 0) {
    return null;
  }
  if (isDemoMode()) {
    return getDemoAssetFileUrl(assetId);
  }
  return buildApiUrl(`/api/v1/assets/${assetId}/file`);
}

export function getSafeJobVideoUrl(jobId: number | null | undefined): string | null {
  if (!jobId || !Number.isFinite(jobId) || jobId <= 0) {
    return null;
  }
  if (isDemoMode()) {
    return getDemoJobVideoUrl(jobId);
  }
  return buildApiUrl(`/api/v1/jobs/${jobId}/video`);
}

function getCookieValue(name: string): string {
  if (typeof document === 'undefined') return '';
  const pairs = document.cookie ? document.cookie.split('; ') : [];
  for (const pair of pairs) {
    const idx = pair.indexOf('=');
    if (idx > 0 && pair.slice(0, idx) === name) {
      return decodeURIComponent(pair.slice(idx + 1));
    }
  }
  return '';
}

function attachCsrfAndAuthHeaders(headers: Headers, method: string, includeAuthHeader: boolean): void {
  if (includeAuthHeader && _reviewerToken) {
    headers.set('X-Reviewer-Token', _reviewerToken);
  }
  const upperMethod = method.toUpperCase();
  if (!['GET', 'HEAD', 'OPTIONS'].includes(upperMethod)) {
    const csrf = getCookieValue('ve_csrf');
    if (csrf && !headers.has('X-CSRF-Token')) {
      headers.set('X-CSRF-Token', csrf);
    }
  }
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  includeAuthHeader = false
): Promise<T> {
  const headers = new Headers(init.headers);
  const method = (init.method || 'GET').toUpperCase();
  if (!(init.body instanceof FormData) && init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  attachCsrfAndAuthHeaders(headers, method, includeAuthHeader);

  const res = await fetch(buildApiUrl(path), {
    ...init,
    credentials: 'include',
    headers,
  });
  const reqId = res.headers.get('X-Request-ID') || undefined;

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === 'string') {
        detail = data.detail;
      } else if (Array.isArray(data?.detail)) {
        detail = data.detail.map((item: { msg?: string }) => item.msg || JSON.stringify(item)).join('; ');
      }
    } catch {
      const txt = await res.text().catch(() => '');
      if (txt) detail = txt;
    }
    throw new ApiError(res.status, detail, reqId);
  }

  return (await res.json()) as T;
}

export interface VideoUploadOptions {
  target_fps?: number;
  max_sampled_frames?: number;
  conf_threshold?: number;
  only_product_candidates?: boolean;
  catalog_mode?: CatalogMode;
  detector_mode?: DetectorMode;
  allow_duplicate?: boolean;
  onProgress?: (percent: number, loadedBytes: number, totalBytes: number) => void;
}

export interface CancellableUploadHandle {
  promise: Promise<VideoUploadResponse>;
  abort: () => void;
}

export function uploadVideoCancellable(
  file: File,
  options: VideoUploadOptions = {}
): CancellableUploadHandle {
  if (isDemoMode()) {
    return {
      promise: Promise.reject(
        new ApiError(
          403,
          'Live video upload and GPU inference are disabled in static Demo Mode. Explore the five recorded example videos in Processing Jobs or Product Catalog.'
        )
      ),
      abort: () => undefined,
    };
  }

  const form = new FormData();
  form.append('file', file);
  form.append('target_fps', String(options.target_fps ?? 4.0));
  form.append('max_sampled_frames', String(options.max_sampled_frames ?? 24));
  form.append('conf_threshold', String(options.conf_threshold ?? 0.20));
  form.append('only_product_candidates', String(options.only_product_candidates ?? true));
  if (options.catalog_mode) {
    form.append('catalog_mode', options.catalog_mode);
  }
  if (options.detector_mode) {
    form.append('detector_mode', options.detector_mode);
  }
  form.append('allow_duplicate', String(options.allow_duplicate ?? false));

  const xhr = new XMLHttpRequest();

  const promise = new Promise<VideoUploadResponse>((resolve, reject) => {
    xhr.open('POST', buildApiUrl('/api/v1/videos/upload'));
    xhr.withCredentials = true;
    if (_reviewerToken) {
      xhr.setRequestHeader('X-API-Token', _reviewerToken);
    }
    const csrf = getCookieValue('ve_csrf');
    if (csrf) {
      xhr.setRequestHeader('X-CSRF-Token', csrf);
    }

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && options.onProgress) {
        const pct = Math.min(100, Math.round((evt.loaded / evt.total) * 100));
        options.onProgress(pct, evt.loaded, evt.total);
      }
    };

    xhr.onload = () => {
      try {
        const parsed = xhr.responseText ? JSON.parse(xhr.responseText) : {};
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as VideoUploadResponse);
        } else {
          reject(new ApiError(xhr.status, parsed?.detail || `Upload failed (${xhr.status})`));
        }
      } catch {
        reject(new ApiError(xhr.status || 500, xhr.responseText || 'Unexpected upload response'));
      }
    };

    xhr.onabort = () => {
      reject(new ApiError(499, 'Upload cancelled by operator before completion.'));
    };

    xhr.onerror = () => {
      reject(new ApiError(0, 'Network error while uploading video to backend.'));
    };

    xhr.send(form);
  });

  return {
    promise,
    abort: () => xhr.abort(),
  };
}

export function uploadVideo(
  file: File,
  options: VideoUploadOptions = {}
): Promise<VideoUploadResponse> {
  return uploadVideoCancellable(file, options).promise;
}

export async function downloadExportFile(
  endpointPath: string,
  fallbackFilename: string
): Promise<void> {
  if (isDemoMode()) {
    const { blob, filename } = buildDemoCatalogExport(
      endpointPath,
      (status, detail) => new ApiError(status, detail)
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename || fallbackFilename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return;
  }

  const headers = new Headers();
  if (_reviewerToken) {
    headers.set('X-API-Token', _reviewerToken);
  }
  const res = await fetch(buildApiUrl(endpointPath), {
    credentials: 'include',
    headers,
  });
  if (!res.ok) {
    let detail = `Export failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === 'string') detail = data.detail;
    } catch {
      // ignore non-json
    }
    throw new ApiError(res.status, detail);
  }
  const blob = await res.blob();
  const cd = res.headers.get('content-disposition') || '';
  const match = cd.match(/filename="?([^"]+)"?/i);
  const filename = match?.[1] || fallbackFilename;

  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const _demoApiClient = createDemoApiClient((status, detail) => new ApiError(status, detail));

const _liveApiClient = {
  getAuthStatus: () =>
    requestJson<{
      auth_enforced: boolean;
      public_deployment_mode: boolean;
      authenticated: boolean;
      operator_label: string | null;
      csrf_required?: boolean;
    }>('/api/v1/auth/status'),
  loginSession: (token: string, operator_label: string) =>
    requestJson<{ authenticated: boolean; operator_label: string; expires_in_sec: number }>(
      '/api/v1/auth/session',
      {
        method: 'POST',
        body: JSON.stringify({ token, operator_label }),
      }
    ),
  logoutSession: () =>
    requestJson<{ authenticated: boolean }>('/api/v1/auth/logout', { method: 'POST' }),

  getSystemHealth: () => requestJson<SystemHealthResponse>('/api/v1/system/health'),
  getSystemMetrics: () => requestJson<SystemMetricsResponse>('/api/v1/system/metrics'),

  listJobs: (params?: { status?: JobStatus; limit?: number; offset?: number }) => {
    const qs = new URLSearchParams();
    if (params?.status) qs.set('status', params.status);
    if (params?.limit !== undefined) qs.set('limit', String(params.limit));
    if (params?.offset !== undefined) qs.set('offset', String(params.offset));
    const q = qs.toString();
    return requestJson<VideoJob[]>(`/api/v1/jobs${q ? `?${q}` : ''}`);
  },
  getJob: (jobId: number) => requestJson<VideoJob>(`/api/v1/jobs/${jobId}`),
  getJobProgress: (jobId: number) => requestJson<JobProgress>(`/api/v1/jobs/${jobId}/progress`),
  getJobSummary: (jobId: number) => requestJson<JobProcessingSummary>(`/api/v1/jobs/${jobId}/summary`),
  getCatalogModes: () =>
    requestJson<{ modes: Record<string, { label: string; description: string }> }>('/api/v1/catalog-modes'),
  overrideTrackEligibility: (
    jobId: number,
    trackId: number,
    payload: { is_catalog_candidate: boolean; reviewer: string; reason: string }
  ) =>
    requestJson<TrackEligibilityOverrideResponse>(
      `/api/v1/jobs/${jobId}/tracks/${trackId}/eligibility`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      true
    ),
  retryJob: (jobId: number) =>
    requestJson<VideoJob>(`/api/v1/jobs/${jobId}/retry`, { method: 'POST' }, true),
  cancelJob: (jobId: number) =>
    requestJson<VideoJob>(`/api/v1/jobs/${jobId}/cancel`, { method: 'POST' }, true),
  getJobObservations: (jobId: number, representativeOnly = false, limit = 1000) =>
    requestJson<ProductObservation[]>(
      `/api/v1/jobs/${jobId}/observations?representative_only=${representativeOnly}&limit=${limit}`
    ),
  getJobAssets: (jobId: number, limit = 1000) =>
    requestJson<ProductAsset[]>(`/api/v1/jobs/${jobId}/assets?limit=${limit}`),

  listProductsPaged: (params?: {
    review_status?: ReviewStatus;
    category?: string;
    brand?: string;
    video_job_id?: number;
    search?: string;
    sort_by?: 'created_at' | 'overall_confidence' | 'observation_count' | 'canonical_name';
    sort_dir?: 'asc' | 'desc';
    limit?: number;
    offset?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.review_status) qs.set('review_status', params.review_status);
    if (params?.category) qs.set('category', params.category);
    if (params?.brand) qs.set('brand', params.brand);
    if (params?.video_job_id !== undefined) qs.set('video_job_id', String(params.video_job_id));
    if (params?.search) qs.set('search', params.search);
    if (params?.sort_by) qs.set('sort_by', params.sort_by);
    if (params?.sort_dir) qs.set('sort_dir', params.sort_dir);
    if (params?.limit !== undefined) qs.set('limit', String(params.limit));
    if (params?.offset !== undefined) qs.set('offset', String(params.offset));
    const q = qs.toString();
    return requestJson<PaginatedProductsResponse>(`/api/v1/products/paged${q ? `?${q}` : ''}`);
  },
  getProduct: (productId: number) => requestJson<Product>(`/api/v1/products/${productId}`),
  getProductObservations: (productId: number) =>
    requestJson<ProductObservation[]>(`/api/v1/products/${productId}/observations`),
  getProductAssets: (productId: number) =>
    requestJson<ProductAsset[]>(`/api/v1/products/${productId}/assets`),
  getProductAttributes: (productId: number) =>
    requestJson<ProductAttribute[]>(`/api/v1/products/${productId}/attributes`),
  getProductOcr: (productId: number) =>
    requestJson<OCRResult[]>(`/api/v1/products/${productId}/ocr`),
  getProductIdentity: (productId: number) =>
    requestJson<ProductIdentityEvidence>(`/api/v1/products/${productId}/identity`),
  getProductHistory: (productId: number) =>
    requestJson<CorrectionHistoryEntry[]>(`/api/v1/products/${productId}/history`),

  getPendingReviewQueue: (limit = 50, offset = 0) =>
    requestJson<PendingReviewQueueResponse>(
      `/api/v1/review/pending?limit=${limit}&offset=${offset}`
    ),
  correctProductAttributes: (productId: number, payload: AttributeCorrectionPayload) =>
    requestJson<Product>(
      `/api/v1/review/products/${productId}/attributes`,
      {
        method: 'PATCH',
        body: JSON.stringify(payload),
      },
      true
    ),
  approveProduct: (productId: number, payload: HumanReviewDecisionPayload) =>
    requestJson<Product>(
      `/api/v1/review/products/${productId}/approve`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      true
    ),
  rejectProduct: (productId: number, payload: HumanReviewDecisionPayload) =>
    requestJson<Product>(
      `/api/v1/review/products/${productId}/reject`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      true
    ),
  bulkApproveProducts: (payload: {
    items: Array<{ product_id: number; expected_version?: number }>;
    reviewer: string;
    reason: string;
  }) =>
    requestJson<BulkApproveResponse>(
      '/api/v1/review/products/bulk-approve',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      true
    ),
  resolveDuplicate: (candidateId: number, payload: DuplicateResolvePayload) =>
    requestJson<DuplicateCandidate>(
      `/api/v1/review/duplicates/${candidateId}/resolve`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      true
    ),

  getAgentStatus: () => requestJson<AgentStatusResponse>('/api/v1/agent/status'),
  listAgentLogs: (params?: {
    video_job_id?: number;
    product_id?: number;
    selected_action?: string;
    state_after?: string;
    succeeded?: boolean;
    limit?: number;
    offset?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.video_job_id !== undefined) qs.set('video_job_id', String(params.video_job_id));
    if (params?.product_id !== undefined) qs.set('product_id', String(params.product_id));
    if (params?.selected_action) qs.set('selected_action', params.selected_action);
    if (params?.state_after) qs.set('state_after', params.state_after);
    if (params?.succeeded !== undefined) qs.set('succeeded', String(params.succeeded));
    if (params?.limit !== undefined) qs.set('limit', String(params.limit));
    if (params?.offset !== undefined) qs.set('offset', String(params.offset));
    const q = qs.toString();
    return requestJson<AgentExecutionLog[]>(`/api/v1/agent/logs${q ? `?${q}` : ''}`);
  },
  getJobAgentHistory: (jobId: number) =>
    requestJson<AgentExecutionLog[]>(`/api/v1/agent/jobs/${jobId}/history`),
  getProductAgentDecisions: (productId: number) =>
    requestJson<AgentExecutionLog[]>(`/api/v1/agent/products/${productId}/decisions`),
  getAgentEscalations: (videoJobId?: number) => {
    const qs = videoJobId !== undefined ? `?video_job_id=${videoJobId}` : '';
    return requestJson<AgentEscalationSummary[]>(`/api/v1/agent/escalations${qs}`);
  },
};

export const apiClient: typeof _liveApiClient = {
  getAuthStatus: () =>
    isDemoMode() ? _demoApiClient.getAuthStatus() : _liveApiClient.getAuthStatus(),
  loginSession: (token, operator_label) =>
    isDemoMode()
      ? _demoApiClient.loginSession(token, operator_label)
      : _liveApiClient.loginSession(token, operator_label),
  logoutSession: () =>
    isDemoMode() ? _demoApiClient.logoutSession() : _liveApiClient.logoutSession(),
  getSystemHealth: () =>
    isDemoMode() ? _demoApiClient.getSystemHealth() : _liveApiClient.getSystemHealth(),
  getSystemMetrics: () =>
    isDemoMode() ? _demoApiClient.getSystemMetrics() : _liveApiClient.getSystemMetrics(),
  listJobs: (params) =>
    isDemoMode() ? _demoApiClient.listJobs(params) : _liveApiClient.listJobs(params),
  getJob: (jobId) => (isDemoMode() ? _demoApiClient.getJob(jobId) : _liveApiClient.getJob(jobId)),
  getJobProgress: (jobId) =>
    isDemoMode() ? _demoApiClient.getJobProgress(jobId) : _liveApiClient.getJobProgress(jobId),
  getJobSummary: (jobId) =>
    isDemoMode() ? _demoApiClient.getJobSummary(jobId) : _liveApiClient.getJobSummary(jobId),
  getCatalogModes: () =>
    isDemoMode() ? _demoApiClient.getCatalogModes() : _liveApiClient.getCatalogModes(),
  overrideTrackEligibility: (jobId, trackId, payload) =>
    isDemoMode()
      ? _demoApiClient.overrideTrackEligibility(jobId, trackId, payload)
      : _liveApiClient.overrideTrackEligibility(jobId, trackId, payload),
  retryJob: (jobId) =>
    isDemoMode() ? _demoApiClient.retryJob(jobId) : _liveApiClient.retryJob(jobId),
  cancelJob: (jobId) =>
    isDemoMode() ? _demoApiClient.cancelJob(jobId) : _liveApiClient.cancelJob(jobId),
  getJobObservations: (jobId, representativeOnly, limit) =>
    isDemoMode()
      ? _demoApiClient.getJobObservations(jobId, representativeOnly, limit)
      : _liveApiClient.getJobObservations(jobId, representativeOnly, limit),
  getJobAssets: (jobId, limit) =>
    isDemoMode()
      ? _demoApiClient.getJobAssets(jobId, limit)
      : _liveApiClient.getJobAssets(jobId, limit),
  listProductsPaged: (params) =>
    isDemoMode()
      ? _demoApiClient.listProductsPaged(params)
      : _liveApiClient.listProductsPaged(params),
  getProduct: (productId) =>
    isDemoMode() ? _demoApiClient.getProduct(productId) : _liveApiClient.getProduct(productId),
  getProductObservations: (productId) =>
    isDemoMode()
      ? _demoApiClient.getProductObservations(productId)
      : _liveApiClient.getProductObservations(productId),
  getProductAssets: (productId) =>
    isDemoMode()
      ? _demoApiClient.getProductAssets(productId)
      : _liveApiClient.getProductAssets(productId),
  getProductAttributes: (productId) =>
    isDemoMode()
      ? _demoApiClient.getProductAttributes(productId)
      : _liveApiClient.getProductAttributes(productId),
  getProductOcr: (productId) =>
    isDemoMode()
      ? _demoApiClient.getProductOcr(productId)
      : _liveApiClient.getProductOcr(productId),
  getProductIdentity: (productId) =>
    isDemoMode()
      ? _demoApiClient.getProductIdentity(productId)
      : _liveApiClient.getProductIdentity(productId),
  getProductHistory: (productId) =>
    isDemoMode()
      ? _demoApiClient.getProductHistory(productId)
      : _liveApiClient.getProductHistory(productId),
  getPendingReviewQueue: (limit, offset) =>
    isDemoMode()
      ? _demoApiClient.getPendingReviewQueue(limit, offset)
      : _liveApiClient.getPendingReviewQueue(limit, offset),
  correctProductAttributes: (productId, payload) =>
    isDemoMode()
      ? _demoApiClient.correctProductAttributes(productId, payload)
      : _liveApiClient.correctProductAttributes(productId, payload),
  approveProduct: (productId, payload) =>
    isDemoMode()
      ? _demoApiClient.approveProduct(productId, payload)
      : _liveApiClient.approveProduct(productId, payload),
  rejectProduct: (productId, payload) =>
    isDemoMode()
      ? _demoApiClient.rejectProduct(productId, payload)
      : _liveApiClient.rejectProduct(productId, payload),
  bulkApproveProducts: (payload) =>
    isDemoMode()
      ? _demoApiClient.bulkApproveProducts(payload)
      : _liveApiClient.bulkApproveProducts(payload),
  resolveDuplicate: (candidateId, payload) =>
    isDemoMode()
      ? _demoApiClient.resolveDuplicate(candidateId, payload)
      : _liveApiClient.resolveDuplicate(candidateId, payload),
  getAgentStatus: () =>
    isDemoMode() ? _demoApiClient.getAgentStatus() : _liveApiClient.getAgentStatus(),
  listAgentLogs: (params) =>
    isDemoMode() ? _demoApiClient.listAgentLogs(params) : _liveApiClient.listAgentLogs(params),
  getJobAgentHistory: (jobId) =>
    isDemoMode()
      ? _demoApiClient.getJobAgentHistory(jobId)
      : _liveApiClient.getJobAgentHistory(jobId),
  getProductAgentDecisions: (productId) =>
    isDemoMode()
      ? _demoApiClient.getProductAgentDecisions(productId)
      : _liveApiClient.getProductAgentDecisions(productId),
  getAgentEscalations: (videoJobId) =>
    isDemoMode()
      ? _demoApiClient.getAgentEscalations(videoJobId)
      : _liveApiClient.getAgentEscalations(videoJobId),
};
