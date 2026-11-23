export type JobStatus =
  | 'PENDING'
  | 'VALIDATING'
  | 'PROCESSING'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED';

export type CatalogMode =
  | 'packaged_products'
  | 'general_objects'
  | 'furniture_and_electronics';

export type DetectorMode =
  | 'coco_seg'
  | 'hybrid_detector_segmenter'
  | 'retail_seg'
  | 'retail_detector';

export type SegmentationQualityGateStatus =
  | 'CATALOG_READY'
  | 'NEEDS_REVIEW'
  | 'EXTRACTION_FAILED';

export type ReviewStatus =
  | 'PENDING_REVIEW'
  | 'NEEDS_REVIEW'
  | 'APPROVED'
  | 'REJECTED';

export type AssetType =
  | 'SOURCE_FRAME'
  | 'ORIGINAL_CROP'
  | 'SEGMENTATION_MASK'
  | 'RGBA_CUTOUT'
  | 'YOLO_VERIFICATION';

export interface SystemHealthResponse {
  status: string;
  service: string;
  version: string;
  cuda_available: boolean;
  gpu_name: string | null;
  resnet_unet_checkpoint_exists: boolean;
  resnet_unet_recorded_val_iou: number;
  yolo_checkpoint_exists: boolean;
  retail_detector_checkpoint_exists: boolean;
  detector_mode: string;
  worker_id: string;
  worker_running: boolean;
  review_auth_enforced: boolean;
  public_deployment_mode?: boolean;
  pretrained_detector_limitations: string;
}

export interface SystemMetricsResponse {
  total_jobs: number;
  completed_jobs: number;
  failed_jobs: number;
  cancelled_jobs: number;
  active_jobs: number;
  total_products: number;
  pending_review_products: number;
  approved_products: number;
  auto_approved_products: number;
  human_approved_products: number;
  rejected_products: number;
  pending_duplicates: number;
  total_agent_steps: number;
  total_escalations: number;
  review_auth_enforced: boolean;
  job_status_breakdown?: {
    COMPLETED: number;
    FAILED: number;
    CANCELLED: number;
    ACTIVE: number;
  };
  agent_action_distribution?: Array<{ action: string; count: number }>;
  job_completion_trend?: Array<{
    date: string;
    completed: number;
    failed: number;
    cancelled: number;
    active: number;
    total: number;
  }>;
}

export interface BulkApproveResponse {
  approved_count: number;
  approved_ids: number[];
  conflicts: Array<{ product_id: number; expected_version: number; current_version: number }>;
  missing_ids: number[];
}

export interface VideoJob {
  id: number;
  filename: string;
  original_filename: string;
  file_path: string;
  file_size_bytes: number;
  sha256_hash: string | null;
  mime_type: string;
  duration_sec: number | null;
  fps: number | null;
  width: number | null;
  height: number | null;
  total_frames: number | null;
  sampled_frames: number;
  detections_count: number;
  tracks_count: number;
  processing_time_sec: number | null;
  status: JobStatus;
  current_stage: string;
  progress_percent: number;
  error_message: string | null;
  retry_count: number;
  max_retries: number;
  worker_lock_id: string | null;
  processing_params_json?: Record<string, unknown>;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface VideoUploadResponse {
  job: VideoJob;
  is_duplicate: boolean;
  duplicate_of_job_id: number | null;
  message: string;
}

export interface JobProgress {
  job_id: number;
  status: JobStatus;
  current_stage: string;
  progress_percent: number;
  retry_count: number;
  max_retries: number;
  worker_lock_id: string | null;
  sampled_frames: number;
  detections_count: number;
  tracks_count: number;
  processing_time_sec: number | null;
  error_message: string | null;
  updated_at: string;
}

export interface ProductAsset {
  id: number;
  product_id: number | null;
  observation_id: number | null;
  video_job_id: number | null;
  asset_type: AssetType;
  file_path: string;
  width: number;
  height: number;
  channels: number;
  has_alpha_channel: boolean;
  file_size_bytes: number;
  sha256_hash: string | null;
  quality_score: number;
  is_primary: boolean;
  source_timestamp_sec: number | null;
  created_at: string;
}

export interface CorrectionHistoryEntry {
  id: number;
  product_id: number;
  field_name: string;
  previous_value: string | null;
  new_value: string | null;
  correction_reason: string | null;
  corrected_by: string;
  previous_review_status: string | null;
  new_review_status: string | null;
  created_at: string;
}

export interface ProductObservation {
  id: number;
  video_job_id: number;
  product_id: number | null;
  track_id: number | null;
  frame_index: number;
  timestamp_sec: number;
  bbox_x1: number;
  bbox_y1: number;
  bbox_x2: number;
  bbox_y2: number;
  coco_class_id: number | null;
  coco_class_name: string;
  is_coco_product_candidate: boolean;
  detection_confidence: number;
  sharpness_score: number;
  exposure_score: number;
  truncation_score: number;
  visible_area_ratio: number;
  visibility_score: number;
  occlusion_score: number;
  quality_score: number;
  segmentation_iou_agreement: number | null;
  mask_coverage_ratio: number | null;
  mask_is_valid: boolean | null;
  segmentation_model_used: string;
  source_frame_path: string | null;
  original_crop_path: string | null;
  segmentation_mask_path: string | null;
  rgba_asset_path: string | null;
  processing_status: string;
  review_reason: string | null;
  ocr_raw_text: string | null;
  ocr_confidence: number;
  is_representative_frame: boolean;
  needs_review: boolean;
  created_at: string;
}

export interface OCRResult {
  id: number;
  observation_id: number;
  product_id: number | null;
  raw_text: string;
  normalized_text: string;
  confidence: number;
  bbox_polygon_json: number[][];
  is_barcode: boolean;
  source_timestamp_sec: number | null;
  created_at: string;
}

export interface ProductAttribute {
  id: number;
  product_id: number;
  source_observation_id: number | null;
  attribute_name: string;
  attribute_value: string;
  is_known: boolean;
  is_verified_identity: boolean;
  confidence_score: number;
  extraction_method: string;
  evidence_text: string | null;
  source_timestamp_sec: number | null;
  has_conflict: boolean;
  conflict_details_json: Record<string, unknown> | null;
  created_at: string;
}

export interface DuplicateCandidate {
  id: number;
  product_a_id: number | null;
  product_b_id: number | null;
  video_job_id: number | null;
  track_a_id: number | null;
  track_b_id: number | null;
  embedding_similarity: number;
  color_similarity: number;
  ocr_similarity: number;
  spatial_temporal_score: number;
  composite_similarity: number;
  decision: string;
  review_status: ReviewStatus;
  reason: string | null;
  evidence_json: Record<string, unknown>;
  resolution_action: string | null;
  resolved_by: string | null;
  resolved_at: string | null;
  merged_into_product_id: number | null;
  created_at: string;
}

export interface Product {
  id: number;
  sku_code: string | null;
  canonical_name: string;
  category: string;
  subcategory: string;
  brand: string;
  description: string;
  primary_color: string;
  secondary_color: string;
  size_or_weight: string;
  variant: string;
  barcode_value: string;
  is_verified_identity: boolean;
  detected_text_summary: string;
  attributes_json: Record<string, unknown>;
  source_track_ids_json: number[];
  representative_observation_id: number | null;
  representative_image_path: string | null;
  identity_evidence_json: Record<string, unknown>;
  quality_summary_json: Record<string, unknown>;
  review_status: ReviewStatus;
  review_reason: string | null;
  overall_confidence: number;
  identity_confidence: number;
  ocr_confidence: number;
  segmentation_quality_score: number;
  primary_video_job_id: number | null;
  observation_count: number;
  is_archived: boolean;
  approved_by: string | null;
  approved_at: string | null;
  approval_source: string;
  ai_initial_attributes_json: Record<string, unknown>;
  version: number;
  created_at: string;
  updated_at: string;
  assets: ProductAsset[];
  correction_history: CorrectionHistoryEntry[];
}

export interface PaginatedProductsResponse {
  total: number;
  limit: number;
  offset: number;
  items: Product[];
}

export interface PendingReviewQueueResponse {
  pending_products_count: number;
  pending_duplicates_count: number;
  products: Product[];
  duplicate_candidates: DuplicateCandidate[];
}

export interface ProductIdentityEvidence {
  product_id: number;
  canonical_name: string;
  is_verified_identity: boolean;
  identity_confidence: number;
  source_track_ids: number[];
  representative_observation_id: number | null;
  visual_embedding_dim: number;
  color_histogram_dim: number;
  identity_evidence: Record<string, unknown>;
  quality_summary: Record<string, unknown>;
  duplicate_candidates: Array<{
    id: number;
    product_a_id: number | null;
    product_b_id: number | null;
    composite_similarity: number;
    decision: string;
    resolution_action: string | null;
    reason: string | null;
    evidence: Record<string, unknown>;
  }>;
}

export interface AgentExecutionLog {
  id: number;
  video_job_id: number;
  product_id: number | null;
  step_index: number;
  state_before: string;
  state_after: string;
  selected_action: string;
  tool_name: string;
  tool_input_json: Record<string, unknown>;
  tool_output_json: Record<string, unknown>;
  decision_reason: string;
  evidence_snapshot_json: Record<string, unknown>;
  retry_number: number;
  succeeded: boolean;
  error_message: string | null;
  duration_ms: number;
  created_at: string;
}

export interface AgentEscalationSummary {
  log_id: number;
  video_job_id: number;
  product_id: number | null;
  terminal_state: string;
  selected_action: string;
  escalation_reason: string;
  evidence_snapshot: Record<string, unknown>;
  created_at: string;
}

export interface AgentToolSchemaInfo {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface AgentStatusResponse {
  agent_mode: 'policy' | 'ollama' | 'openai_compat' | string;
  provider: string;
  model_name: string;
  fallback_mode: string;
  fallback_enabled: boolean;
  provider_timeout_sec: number;
  max_steps_per_product: number;
  max_tool_calls_per_product: number;
  max_retries_per_tool: number;
  tools: AgentToolSchemaInfo[];
}

export interface AttributeCorrectionPayload {
  canonical_name?: string;
  category?: string;
  subcategory?: string;
  brand?: string;
  description?: string;
  primary_color?: string;
  secondary_color?: string;
  size_or_weight?: string;
  variant?: string;
  barcode_value?: string;
  corrected_by: string;
  correction_reason: string;
  expected_version?: number;
}

export interface HumanReviewDecisionPayload {
  reviewer: string;
  reason: string;
  expected_version?: number;
}

export interface DuplicateResolvePayload {
  action: 'MERGE' | 'KEEP_SEPARATE';
  primary_product_id?: number;
  resolved_by: string;
  reason: string;
}

export interface JobSampledTimelineEntry {
  frame_index: number;
  timestamp_sec: number;
  detections: number;
  catalog_detections: number;
  context_detections: number;
}

export interface JobTrackSummary {
  track_id: number;
  category: string;
  is_catalog_candidate: boolean;
  role: 'CATALOG_CANDIDATE' | 'CONTEXT_OBJECT';
  observation_count: number;
  first_frame_index: number;
  last_frame_index: number;
  first_timestamp_sec: number;
  last_timestamp_sec: number;
  mean_confidence: number;
  representative_observation_id: number;
  product_id: number | null;
  review_status: ReviewStatus | null;
  quality_gate_status: SegmentationQualityGateStatus | null;
}

export interface JobProcessingSummary {
  job: VideoJob;
  catalog_mode: CatalogMode | string;
  total_frames: number;
  sampled_frames: number;
  detection_count: number;
  unique_tracks: number;
  catalog_candidates: number;
  context_objects: number;
  quality_gated_products: number;
  catalog_ready_products: number;
  extraction_failed_products: number;
  review_required_products: number;
  approved_products: number;
  rejected_products: number;
  agent_steps: number;
  agent_retries: number;
  agent_escalations: number;
  processing_time_sec: number | null;
  sampled_timeline: JobSampledTimelineEntry[];
  tracks: JobTrackSummary[];
  duplicate_candidates: DuplicateCandidate[];
}

export interface TrackEligibilityOverrideResponse {
  job_id: number;
  track_id: number;
  is_catalog_candidate: boolean;
  role: 'CATALOG_CANDIDATE' | 'CONTEXT_OBJECT';
  product_id: number | null;
}
