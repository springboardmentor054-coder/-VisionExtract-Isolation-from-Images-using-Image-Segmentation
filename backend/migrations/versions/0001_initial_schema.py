"""Initial VisionExtract catalog schema

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-16 21:40:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "video_jobs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("file_path", sa.String(length=1024), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256_hash", sa.String(length=64), nullable=True),
        sa.Column("mime_type", sa.String(length=100), nullable=False),
        sa.Column("duration_sec", sa.Float(), nullable=True),
        sa.Column("fps", sa.Float(), nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("total_frames", sa.Integer(), nullable=True),
        sa.Column("sampled_frames", sa.Integer(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "PENDING",
                "VALIDATING",
                "PROCESSING",
                "COMPLETED",
                "FAILED",
                "CANCELLED",
                name="jobstatus",
            ),
            nullable=False,
        ),
        sa.Column("current_stage", sa.String(length=100), nullable=False),
        sa.Column("progress_percent", sa.Float(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("file_size_bytes >= 0", name="ck_video_jobs_file_size_nonneg"),
        sa.CheckConstraint(
            "progress_percent >= 0.0 AND progress_percent <= 100.0",
            name="ck_video_jobs_progress_range",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_video_jobs_sha256_hash", "video_jobs", ["sha256_hash"], unique=False)
    op.create_index("ix_video_jobs_status", "video_jobs", ["status"], unique=False)

    op.create_table(
        "products",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("sku_code", sa.String(length=128), nullable=True),
        sa.Column("canonical_name", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=128), nullable=False),
        sa.Column("subcategory", sa.String(length=128), nullable=False),
        sa.Column("brand", sa.String(length=128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("primary_color", sa.String(length=64), nullable=False),
        sa.Column("secondary_color", sa.String(length=64), nullable=False),
        sa.Column("size_or_weight", sa.String(length=128), nullable=False),
        sa.Column("barcode_value", sa.String(length=128), nullable=False),
        sa.Column("detected_text_summary", sa.Text(), nullable=False),
        sa.Column("attributes_json", sa.JSON(), nullable=False),
        sa.Column(
            "review_status",
            sa.Enum(
                "PENDING_REVIEW",
                "NEEDS_REVIEW",
                "APPROVED",
                "REJECTED",
                name="reviewstatus",
            ),
            nullable=False,
        ),
        sa.Column("review_reason", sa.Text(), nullable=True),
        sa.Column("overall_confidence", sa.Float(), nullable=False),
        sa.Column("identity_confidence", sa.Float(), nullable=False),
        sa.Column("ocr_confidence", sa.Float(), nullable=False),
        sa.Column("segmentation_quality_score", sa.Float(), nullable=False),
        sa.Column("primary_video_job_id", sa.Integer(), nullable=True),
        sa.Column("observation_count", sa.Integer(), nullable=False),
        sa.Column("is_archived", sa.Boolean(), nullable=False),
        sa.Column("approved_by", sa.String(length=128), nullable=True),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "identity_confidence >= 0.0 AND identity_confidence <= 1.0",
            name="ck_products_identity_conf_range",
        ),
        sa.CheckConstraint(
            "ocr_confidence >= 0.0 AND ocr_confidence <= 1.0",
            name="ck_products_ocr_conf_range",
        ),
        sa.CheckConstraint(
            "overall_confidence >= 0.0 AND overall_confidence <= 1.0",
            name="ck_products_overall_conf_range",
        ),
        sa.CheckConstraint(
            "segmentation_quality_score >= 0.0 AND segmentation_quality_score <= 1.0",
            name="ck_products_seg_quality_range",
        ),
        sa.ForeignKeyConstraint(
            ["primary_video_job_id"], ["video_jobs.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_products_brand", "products", ["brand"], unique=False)
    op.create_index("ix_products_canonical_name", "products", ["canonical_name"], unique=False)
    op.create_index("ix_products_category", "products", ["category"], unique=False)
    op.create_index(
        "ix_products_primary_video_job_id", "products", ["primary_video_job_id"], unique=False
    )
    op.create_index("ix_products_review_status", "products", ["review_status"], unique=False)
    op.create_index("ix_products_sku_code", "products", ["sku_code"], unique=True)

    op.create_table(
        "product_observations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("video_job_id", sa.Integer(), nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=True),
        sa.Column("track_id", sa.Integer(), nullable=True),
        sa.Column("frame_index", sa.Integer(), nullable=False),
        sa.Column("timestamp_sec", sa.Float(), nullable=False),
        sa.Column("bbox_x1", sa.Float(), nullable=False),
        sa.Column("bbox_y1", sa.Float(), nullable=False),
        sa.Column("bbox_x2", sa.Float(), nullable=False),
        sa.Column("bbox_y2", sa.Float(), nullable=False),
        sa.Column("coco_class_id", sa.Integer(), nullable=True),
        sa.Column("coco_class_name", sa.String(length=128), nullable=False),
        sa.Column("is_coco_product_candidate", sa.Boolean(), nullable=False),
        sa.Column("detection_confidence", sa.Float(), nullable=False),
        sa.Column("sharpness_score", sa.Float(), nullable=False),
        sa.Column("visibility_score", sa.Float(), nullable=False),
        sa.Column("occlusion_score", sa.Float(), nullable=False),
        sa.Column("segmentation_iou_agreement", sa.Float(), nullable=True),
        sa.Column("segmentation_model_used", sa.String(length=64), nullable=False),
        sa.Column("ocr_raw_text", sa.Text(), nullable=True),
        sa.Column("ocr_confidence", sa.Float(), nullable=False),
        sa.Column("embedding_vector_json", sa.JSON(), nullable=True),
        sa.Column("is_representative_frame", sa.Boolean(), nullable=False),
        sa.Column("needs_review", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "detection_confidence >= 0.0 AND detection_confidence <= 1.0",
            name="ck_observations_det_conf_range",
        ),
        sa.CheckConstraint("frame_index >= 0", name="ck_observations_frame_index_nonneg"),
        sa.CheckConstraint("timestamp_sec >= 0.0", name="ck_observations_timestamp_nonneg"),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["video_job_id"], ["video_jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_observations_job_track",
        "product_observations",
        ["video_job_id", "track_id"],
        unique=False,
    )
    op.create_index(
        "ix_product_observations_product_id",
        "product_observations",
        ["product_id"],
        unique=False,
    )
    op.create_index(
        "ix_product_observations_track_id",
        "product_observations",
        ["track_id"],
        unique=False,
    )
    op.create_index(
        "ix_product_observations_video_job_id",
        "product_observations",
        ["video_job_id"],
        unique=False,
    )

    op.create_table(
        "product_assets",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=True),
        sa.Column("observation_id", sa.Integer(), nullable=True),
        sa.Column("video_job_id", sa.Integer(), nullable=True),
        sa.Column(
            "asset_type",
            sa.Enum(
                "SOURCE_FRAME",
                "ORIGINAL_CROP",
                "SEGMENTATION_MASK",
                "RGBA_CUTOUT",
                "YOLO_VERIFICATION",
                name="assettype",
            ),
            nullable=False,
        ),
        sa.Column("file_path", sa.String(length=1024), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("channels", sa.Integer(), nullable=False),
        sa.Column("has_alpha_channel", sa.Boolean(), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256_hash", sa.String(length=64), nullable=True),
        sa.Column("quality_score", sa.Float(), nullable=False),
        sa.Column("is_primary", sa.Boolean(), nullable=False),
        sa.Column("source_timestamp_sec", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("channels IN (1, 3, 4)", name="ck_product_assets_valid_channels"),
        sa.CheckConstraint(
            "width > 0 AND height > 0", name="ck_product_assets_positive_dims"
        ),
        sa.ForeignKeyConstraint(
            ["observation_id"], ["product_observations.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["video_job_id"], ["video_jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_product_assets_asset_type", "product_assets", ["asset_type"], unique=False
    )
    op.create_index(
        "ix_product_assets_observation_id",
        "product_assets",
        ["observation_id"],
        unique=False,
    )
    op.create_index(
        "ix_product_assets_product_id", "product_assets", ["product_id"], unique=False
    )
    op.create_index(
        "ix_product_assets_video_job_id", "product_assets", ["video_job_id"], unique=False
    )

    op.create_table(
        "correction_history",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=False),
        sa.Column("field_name", sa.String(length=128), nullable=False),
        sa.Column("previous_value", sa.Text(), nullable=True),
        sa.Column("new_value", sa.Text(), nullable=True),
        sa.Column("correction_reason", sa.Text(), nullable=True),
        sa.Column("corrected_by", sa.String(length=128), nullable=False),
        sa.Column("previous_review_status", sa.String(length=64), nullable=True),
        sa.Column("new_review_status", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_correction_history_product_id",
        "correction_history",
        ["product_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_correction_history_product_id", table_name="correction_history")
    op.drop_table("correction_history")
    op.drop_index("ix_product_assets_video_job_id", table_name="product_assets")
    op.drop_index("ix_product_assets_product_id", table_name="product_assets")
    op.drop_index("ix_product_assets_observation_id", table_name="product_assets")
    op.drop_index("ix_product_assets_asset_type", table_name="product_assets")
    op.drop_table("product_assets")
    op.drop_index(
        "ix_product_observations_video_job_id", table_name="product_observations"
    )
    op.drop_index("ix_product_observations_track_id", table_name="product_observations")
    op.drop_index(
        "ix_product_observations_product_id", table_name="product_observations"
    )
    op.drop_index("ix_observations_job_track", table_name="product_observations")
    op.drop_table("product_observations")
    op.drop_index("ix_products_sku_code", table_name="products")
    op.drop_index("ix_products_review_status", table_name="products")
    op.drop_index("ix_products_primary_video_job_id", table_name="products")
    op.drop_index("ix_products_category", table_name="products")
    op.drop_index("ix_products_canonical_name", table_name="products")
    op.drop_index("ix_products_brand", table_name="products")
    op.drop_table("products")
    op.drop_index("ix_video_jobs_status", table_name="video_jobs")
    op.drop_index("ix_video_jobs_sha256_hash", table_name="video_jobs")
    op.drop_table("video_jobs")
