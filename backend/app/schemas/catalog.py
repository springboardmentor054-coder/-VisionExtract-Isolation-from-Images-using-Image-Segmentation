from datetime import datetime
from typing import Any, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from backend.app.models.entities import AssetType, JobStatus, ReviewStatus


class VideoJobCreate(BaseModel):
    filename: str
    original_filename: str
    file_path: str
    file_size_bytes: int = Field(default=0, ge=0)
    sha256_hash: Optional[str] = None
    mime_type: str = "video/mp4"
    duration_sec: Optional[float] = None
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    total_frames: Optional[int] = None


class VideoJobResponse(BaseModel):
    id: int
    filename: str
    original_filename: str
    file_path: str
    file_size_bytes: int
    sha256_hash: Optional[str]
    mime_type: str
    duration_sec: Optional[float]
    fps: Optional[float]
    width: Optional[int]
    height: Optional[int]
    total_frames: Optional[int]
    sampled_frames: int
    detections_count: int = 0
    tracks_count: int = 0
    processing_time_sec: Optional[float] = None
    status: JobStatus
    current_stage: str
    progress_percent: float
    error_message: Optional[str]
    retry_count: int = 0
    max_retries: int = 2
    worker_lock_id: Optional[str] = None
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ProductAssetCreate(BaseModel):
    product_id: Optional[int] = None
    observation_id: Optional[int] = None
    video_job_id: Optional[int] = None
    asset_type: AssetType
    file_path: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    channels: int = Field(default=4)
    has_alpha_channel: bool = True
    file_size_bytes: int = Field(default=0, ge=0)
    sha256_hash: Optional[str] = None
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_primary: bool = False
    source_timestamp_sec: Optional[float] = None


class ProductAssetResponse(BaseModel):
    id: int
    product_id: Optional[int]
    observation_id: Optional[int]
    video_job_id: Optional[int]
    asset_type: AssetType
    file_path: str
    width: int
    height: int
    channels: int
    has_alpha_channel: bool
    file_size_bytes: int
    sha256_hash: Optional[str]
    quality_score: float
    is_primary: bool
    source_timestamp_sec: Optional[float]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ProductObservationCreate(BaseModel):
    video_job_id: int
    product_id: Optional[int] = None
    track_id: Optional[int] = None
    frame_index: int = Field(..., ge=0)
    timestamp_sec: float = Field(default=0.0, ge=0.0)
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    coco_class_id: Optional[int] = None
    coco_class_name: str = "unknown"
    is_coco_product_candidate: bool = True
    detection_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    sharpness_score: float = Field(default=0.0, ge=0.0)
    exposure_score: float = Field(default=0.0, ge=0.0, le=1.0)
    truncation_score: float = Field(default=1.0, ge=0.0, le=1.0)
    visible_area_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    visibility_score: float = Field(default=1.0, ge=0.0, le=1.0)
    occlusion_score: float = Field(default=0.0, ge=0.0, le=1.0)
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    segmentation_iou_agreement: Optional[float] = None
    mask_coverage_ratio: Optional[float] = None
    mask_is_valid: Optional[bool] = None
    segmentation_model_used: str = "resnet34_unet"
    source_frame_path: Optional[str] = None
    original_crop_path: Optional[str] = None
    segmentation_mask_path: Optional[str] = None
    rgba_asset_path: Optional[str] = None
    processing_status: str = "DETECTED"
    review_reason: Optional[str] = None
    ocr_raw_text: Optional[str] = None
    ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    embedding_vector_json: Optional[List[float]] = None
    is_representative_frame: bool = False
    needs_review: bool = False


class ProductObservationResponse(BaseModel):
    id: int
    video_job_id: int
    product_id: Optional[int]
    track_id: Optional[int]
    frame_index: int
    timestamp_sec: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    coco_class_id: Optional[int]
    coco_class_name: str
    is_coco_product_candidate: bool
    detection_confidence: float
    sharpness_score: float
    exposure_score: float
    truncation_score: float
    visible_area_ratio: float
    visibility_score: float
    occlusion_score: float
    quality_score: float
    segmentation_iou_agreement: Optional[float]
    mask_coverage_ratio: Optional[float]
    mask_is_valid: Optional[bool]
    segmentation_model_used: str
    source_frame_path: Optional[str]
    original_crop_path: Optional[str]
    segmentation_mask_path: Optional[str]
    rgba_asset_path: Optional[str]
    processing_status: str
    review_reason: Optional[str]
    ocr_raw_text: Optional[str]
    ocr_confidence: float
    is_representative_frame: bool
    needs_review: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CorrectionHistoryResponse(BaseModel):
    id: int
    product_id: int
    field_name: str
    previous_value: Optional[str]
    new_value: Optional[str]
    correction_reason: Optional[str]
    corrected_by: str
    previous_review_status: Optional[str]
    new_review_status: Optional[str]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class OCRResultResponse(BaseModel):
    id: int
    observation_id: int
    product_id: Optional[int]
    raw_text: str
    normalized_text: str
    confidence: float
    bbox_polygon_json: List[List[float]]
    is_barcode: bool
    source_timestamp_sec: Optional[float]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ProductAttributeResponse(BaseModel):
    id: int
    product_id: int
    source_observation_id: Optional[int]
    attribute_name: str
    attribute_value: str
    is_known: bool
    is_verified_identity: bool
    confidence_score: float
    extraction_method: str
    evidence_text: Optional[str]
    source_timestamp_sec: Optional[float]
    has_conflict: bool
    conflict_details_json: Optional[dict[str, Any]]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DuplicateCandidateResponse(BaseModel):
    id: int
    product_a_id: Optional[int]
    product_b_id: Optional[int]
    video_job_id: Optional[int]
    track_a_id: Optional[int]
    track_b_id: Optional[int]
    embedding_similarity: float
    color_similarity: float
    ocr_similarity: float
    spatial_temporal_score: float
    composite_similarity: float
    decision: str
    review_status: ReviewStatus
    reason: Optional[str]
    evidence_json: dict[str, Any]
    resolution_action: Optional[str] = None
    resolved_by: Optional[str] = None
    resolved_at: Optional[datetime] = None
    merged_into_product_id: Optional[int] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AgentExecutionLogResponse(BaseModel):
    id: int
    video_job_id: int
    product_id: Optional[int]
    step_index: int
    state_before: str
    state_after: str
    selected_action: str
    tool_name: str
    tool_input_json: dict[str, Any]
    tool_output_json: dict[str, Any]
    decision_reason: str
    evidence_snapshot_json: dict[str, Any]
    retry_number: int
    succeeded: bool
    error_message: Optional[str]
    duration_ms: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class JobProgressResponse(BaseModel):
    job_id: int
    status: JobStatus
    current_stage: str
    progress_percent: float
    retry_count: int
    max_retries: int
    worker_lock_id: Optional[str]
    sampled_frames: int
    detections_count: int
    tracks_count: int
    processing_time_sec: Optional[float]
    error_message: Optional[str]
    updated_at: datetime


class VideoUploadResponse(BaseModel):
    job: VideoJobResponse
    is_duplicate: bool = False
    duplicate_of_job_id: Optional[int] = None
    message: str


class HumanReviewDecisionRequest(BaseModel):
    reviewer: str = Field(default="human_reviewer", min_length=1, max_length=128)
    reason: str = Field(default="Human review verification", min_length=1, max_length=1000)
    expected_version: Optional[int] = None


class AttributeCorrectionRequest(BaseModel):
    canonical_name: Optional[str] = None
    category: Optional[str] = None
    subcategory: Optional[str] = None
    brand: Optional[str] = None
    description: Optional[str] = None
    primary_color: Optional[str] = None
    secondary_color: Optional[str] = None
    size_or_weight: Optional[str] = None
    variant: Optional[str] = None
    barcode_value: Optional[str] = None
    corrected_by: str = Field(default="human_reviewer", min_length=1, max_length=128)
    correction_reason: str = Field(default="Manual attribute correction", min_length=1, max_length=1000)
    expected_version: Optional[int] = None


class DuplicateResolveRequest(BaseModel):
    action: str = Field(..., pattern="^(MERGE|KEEP_SEPARATE)$")
    primary_product_id: Optional[int] = None
    resolved_by: str = Field(default="human_reviewer", min_length=1, max_length=128)
    reason: str = Field(default="Human duplicate resolution", min_length=1, max_length=1000)


class ProductCreate(BaseModel):
    sku_code: Optional[str] = None
    canonical_name: str
    category: str = "unknown"
    subcategory: str = "unknown"
    brand: str = "unknown"
    description: str = ""
    primary_color: str = "unknown"
    secondary_color: str = "unknown"
    size_or_weight: str = "unknown"
    barcode_value: str = "unknown"
    detected_text_summary: str = ""
    attributes_json: dict[str, Any] = Field(default_factory=dict)
    review_status: ReviewStatus = ReviewStatus.PENDING_REVIEW
    review_reason: Optional[str] = None
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    identity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    segmentation_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    primary_video_job_id: Optional[int] = None


class ProductUpdate(BaseModel):
    canonical_name: Optional[str] = None
    category: Optional[str] = None
    subcategory: Optional[str] = None
    brand: Optional[str] = None
    description: Optional[str] = None
    primary_color: Optional[str] = None
    secondary_color: Optional[str] = None
    size_or_weight: Optional[str] = None
    barcode_value: Optional[str] = None
    review_status: Optional[ReviewStatus] = None
    review_reason: Optional[str] = None
    corrected_by: str = "human_reviewer"
    correction_reason: str = "Manual catalog review update"


class ProductResponse(BaseModel):
    id: int
    sku_code: Optional[str]
    canonical_name: str
    category: str
    subcategory: str
    brand: str
    description: str
    primary_color: str
    secondary_color: str
    size_or_weight: str
    variant: str = "unknown"
    barcode_value: str
    is_verified_identity: bool = False
    detected_text_summary: str
    attributes_json: dict[str, Any]
    source_track_ids_json: List[int] = Field(default_factory=list)
    representative_observation_id: Optional[int] = None
    representative_image_path: Optional[str] = None
    identity_evidence_json: dict[str, Any] = Field(default_factory=dict)
    quality_summary_json: dict[str, Any] = Field(default_factory=dict)
    review_status: ReviewStatus
    review_reason: Optional[str]
    overall_confidence: float
    identity_confidence: float
    ocr_confidence: float
    segmentation_quality_score: float
    primary_video_job_id: Optional[int]
    observation_count: int
    is_archived: bool
    approved_by: Optional[str]
    approved_at: Optional[datetime]
    approval_source: str = "NONE"
    ai_initial_attributes_json: dict[str, Any] = Field(default_factory=dict)
    version: int = 1
    created_at: datetime
    updated_at: datetime
    assets: List[ProductAssetResponse] = Field(default_factory=list)
    correction_history: List[CorrectionHistoryResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class PaginatedProductsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[ProductResponse]


class PendingReviewQueueResponse(BaseModel):
    pending_products_count: int
    pending_duplicates_count: int
    products: List[ProductResponse]
    duplicate_candidates: List[DuplicateCandidateResponse]
