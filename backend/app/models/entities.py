from datetime import datetime, timezone
import enum
from typing import Any, List, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, enum.Enum):
    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ReviewStatus(str, enum.Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class AssetType(str, enum.Enum):
    SOURCE_FRAME = "SOURCE_FRAME"
    ORIGINAL_CROP = "ORIGINAL_CROP"
    SEGMENTATION_MASK = "SEGMENTATION_MASK"
    RGBA_CUTOUT = "RGBA_CUTOUT"
    YOLO_VERIFICATION = "YOLO_VERIFICATION"


class VideoJob(Base):
    __tablename__ = "video_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sha256_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False, default="video/mp4")

    duration_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_frames: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sampled_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detections_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tracks_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processing_time_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    worker_lock_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    locked_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_retries: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    processing_params_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus), nullable=False, default=JobStatus.PENDING, index=True
    )
    current_stage: Mapped[str] = mapped_column(String(100), nullable=False, default="QUEUED")
    progress_percent: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    # Relationships
    observations: Mapped[List["ProductObservation"]] = relationship(
        "ProductObservation",
        back_populates="video_job",
        cascade="all, delete-orphan",
    )
    assets: Mapped[List["ProductAsset"]] = relationship(
        "ProductAsset",
        back_populates="video_job",
        cascade="all, delete-orphan",
    )
    products: Mapped[List["Product"]] = relationship(
        "Product",
        back_populates="primary_video_job",
    )

    __table_args__ = (
        CheckConstraint(
            "progress_percent >= 0.0 AND progress_percent <= 100.0",
            name="ck_video_jobs_progress_range",
        ),
        CheckConstraint("file_size_bytes >= 0", name="ck_video_jobs_file_size_nonneg"),
    )


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku_code: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, unique=True, index=True)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown", index=True)
    subcategory: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    brand: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown", index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    primary_color: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    secondary_color: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    size_or_weight: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    variant: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    barcode_value: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    is_verified_identity: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    detected_text_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    attributes_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    source_track_ids_json: Mapped[List[int]] = mapped_column(JSON, nullable=False, default=list)
    representative_observation_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    representative_image_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    visual_embedding_json: Mapped[Optional[List[float]]] = mapped_column(JSON, nullable=True)
    color_histogram_json: Mapped[Optional[List[float]]] = mapped_column(JSON, nullable=True)
    identity_evidence_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    quality_summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    review_status: Mapped[ReviewStatus] = mapped_column(
        Enum(ReviewStatus),
        nullable=False,
        default=ReviewStatus.PENDING_REVIEW,
        index=True,
    )
    review_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Stage confidences (explicitly heuristic pipeline confidence, never ground-truth accuracy)
    overall_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    identity_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ocr_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    segmentation_quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    primary_video_job_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("video_jobs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    approved_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    approval_source: Mapped[str] = mapped_column(String(64), nullable=False, default="NONE")
    ai_initial_attributes_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    # Relationships
    primary_video_job: Mapped[Optional["VideoJob"]] = relationship(
        "VideoJob", back_populates="products"
    )
    observations: Mapped[List["ProductObservation"]] = relationship(
        "ProductObservation",
        back_populates="product",
    )
    assets: Mapped[List["ProductAsset"]] = relationship(
        "ProductAsset",
        back_populates="product",
        cascade="all, delete-orphan",
    )
    correction_history: Mapped[List["CorrectionHistory"]] = relationship(
        "CorrectionHistory",
        back_populates="product",
        cascade="all, delete-orphan",
        order_by="CorrectionHistory.created_at.desc()",
    )
    attribute_records: Mapped[List["ProductAttributeRecord"]] = relationship(
        "ProductAttributeRecord",
        back_populates="product",
        cascade="all, delete-orphan",
    )
    ocr_records: Mapped[List["OCRResultRecord"]] = relationship(
        "OCRResultRecord",
        back_populates="product",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        CheckConstraint(
            "overall_confidence >= 0.0 AND overall_confidence <= 1.0",
            name="ck_products_overall_conf_range",
        ),
        CheckConstraint(
            "identity_confidence >= 0.0 AND identity_confidence <= 1.0",
            name="ck_products_identity_conf_range",
        ),
        CheckConstraint(
            "ocr_confidence >= 0.0 AND ocr_confidence <= 1.0",
            name="ck_products_ocr_conf_range",
        ),
        CheckConstraint(
            "segmentation_quality_score >= 0.0 AND segmentation_quality_score <= 1.0",
            name="ck_products_seg_quality_range",
        ),
    )


class ProductObservation(Base):
    __tablename__ = "product_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_job_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("video_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    product_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="SET NULL"), nullable=True, index=True
    )

    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)

    coco_class_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    coco_class_name: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    is_coco_product_candidate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    detection_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    sharpness_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    exposure_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    truncation_score: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    visible_area_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    visibility_score: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    occlusion_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    segmentation_iou_agreement: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mask_coverage_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mask_is_valid: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    segmentation_model_used: Mapped[str] = mapped_column(
        String(64), nullable=False, default="resnet34_unet"
    )

    source_frame_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    original_crop_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    segmentation_mask_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    rgba_asset_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    processing_status: Mapped[str] = mapped_column(
        String(64), nullable=False, default="DETECTED"
    )
    review_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    ocr_raw_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ocr_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    embedding_vector_json: Mapped[Optional[List[float]]] = mapped_column(JSON, nullable=True)
    color_histogram_json: Mapped[Optional[List[float]]] = mapped_column(JSON, nullable=True)

    is_representative_frame: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    needs_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    # Relationships
    video_job: Mapped["VideoJob"] = relationship("VideoJob", back_populates="observations")
    product: Mapped[Optional["Product"]] = relationship("Product", back_populates="observations")
    assets: Mapped[List["ProductAsset"]] = relationship(
        "ProductAsset",
        back_populates="observation",
        cascade="all, delete-orphan",
    )
    ocr_records: Mapped[List["OCRResultRecord"]] = relationship(
        "OCRResultRecord",
        back_populates="observation",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        CheckConstraint("frame_index >= 0", name="ck_observations_frame_index_nonneg"),
        CheckConstraint("timestamp_sec >= 0.0", name="ck_observations_timestamp_nonneg"),
        CheckConstraint(
            "detection_confidence >= 0.0 AND detection_confidence <= 1.0",
            name="ck_observations_det_conf_range",
        ),
        Index("ix_observations_job_track", "video_job_id", "track_id"),
    )


class ProductAsset(Base):
    __tablename__ = "product_assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=True, index=True
    )
    observation_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("product_observations.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    video_job_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("video_jobs.id", ondelete="CASCADE"), nullable=True, index=True
    )

    asset_type: Mapped[AssetType] = mapped_column(Enum(AssetType), nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    channels: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    has_alpha_channel: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sha256_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source_timestamp_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    # Relationships
    product: Mapped[Optional["Product"]] = relationship("Product", back_populates="assets")
    observation: Mapped[Optional["ProductObservation"]] = relationship(
        "ProductObservation", back_populates="assets"
    )
    video_job: Mapped[Optional["VideoJob"]] = relationship("VideoJob", back_populates="assets")

    __table_args__ = (
        CheckConstraint("width > 0 AND height > 0", name="ck_product_assets_positive_dims"),
        CheckConstraint("channels IN (1, 3, 4)", name="ck_product_assets_valid_channels"),
    )


class CorrectionHistory(Base):
    __tablename__ = "correction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True
    )
    field_name: Mapped[str] = mapped_column(String(128), nullable=False)
    previous_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    new_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    correction_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    corrected_by: Mapped[str] = mapped_column(String(128), nullable=False, default="human_reviewer")

    previous_review_status: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    new_review_status: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    # Relationship
    product: Mapped["Product"] = relationship("Product", back_populates="correction_history")


class OCRResultRecord(Base):
    __tablename__ = "ocr_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    observation_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("product_observations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    product_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=True, index=True
    )
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    bbox_polygon_json: Mapped[List[List[float]]] = mapped_column(JSON, nullable=False, default=list)
    is_barcode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source_timestamp_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    observation: Mapped["ProductObservation"] = relationship(
        "ProductObservation", back_populates="ocr_records"
    )
    product: Mapped[Optional["Product"]] = relationship("Product", back_populates="ocr_records")

    __table_args__ = (
        CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0", name="ck_ocr_results_conf_range"
        ),
    )


class ProductAttributeRecord(Base):
    __tablename__ = "product_attributes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_observation_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("product_observations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    attribute_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    attribute_value: Mapped[str] = mapped_column(Text, nullable=False, default="unknown")
    is_known: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_verified_identity: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    extraction_method: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    evidence_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_timestamp_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    has_conflict: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    conflict_details_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    product: Mapped["Product"] = relationship("Product", back_populates="attribute_records")

    __table_args__ = (
        CheckConstraint(
            "confidence_score >= 0.0 AND confidence_score <= 1.0",
            name="ck_product_attributes_conf_range",
        ),
    )


class DuplicateCandidate(Base):
    __tablename__ = "duplicate_candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_a_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=True, index=True
    )
    product_b_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=True, index=True
    )
    video_job_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("video_jobs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    track_a_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    track_b_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    embedding_similarity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    color_similarity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ocr_similarity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    spatial_temporal_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    composite_similarity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    decision: Mapped[str] = mapped_column(
        String(64), nullable=False, default="AMBIGUOUS_NEEDS_REVIEW", index=True
    )
    review_status: Mapped[ReviewStatus] = mapped_column(
        Enum(ReviewStatus),
        nullable=False,
        default=ReviewStatus.NEEDS_REVIEW,
        index=True,
    )
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    resolution_action: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    resolved_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    merged_into_product_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (
        CheckConstraint(
            "composite_similarity >= 0.0 AND composite_similarity <= 1.0",
            name="ck_duplicate_candidates_sim_range",
        ),
    )


class AgentExecutionLog(Base):
    __tablename__ = "agent_execution_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_job_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("video_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    product_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=True, index=True
    )
    step_index: Mapped[int] = mapped_column(Integer, nullable=False)
    state_before: Mapped[str] = mapped_column(String(64), nullable=False)
    state_after: Mapped[str] = mapped_column(String(64), nullable=False)
    selected_action: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    tool_input_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    tool_output_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    retry_number: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    succeeded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
