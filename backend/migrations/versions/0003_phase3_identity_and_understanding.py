"""Add Phase 3 product identity, OCR, grounded attributes, and duplicate candidate schema

Revision ID: 0003_phase3_identity_and_understanding
Revises: 0002_phase2_observation_fields
Create Date: 2026-11-16 22:40:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0003_phase3_identity_and_understanding"
down_revision: Union[str, None] = "0002_phase2_observation_fields"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("products") as batch_op:
        batch_op.add_column(
            sa.Column("variant", sa.String(length=128), nullable=False, server_default="unknown")
        )
        batch_op.add_column(
            sa.Column("is_verified_identity", sa.Boolean(), nullable=False, server_default="0")
        )
        batch_op.add_column(
            sa.Column("source_track_ids_json", sa.JSON(), nullable=False, server_default="[]")
        )
        batch_op.add_column(
            sa.Column("representative_observation_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("representative_image_path", sa.String(length=1024), nullable=True)
        )
        batch_op.add_column(
            sa.Column("visual_embedding_json", sa.JSON(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("color_histogram_json", sa.JSON(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("identity_evidence_json", sa.JSON(), nullable=False, server_default="{}")
        )
        batch_op.add_column(
            sa.Column("quality_summary_json", sa.JSON(), nullable=False, server_default="{}")
        )

    with op.batch_alter_table("product_observations") as batch_op:
        batch_op.add_column(
            sa.Column("color_histogram_json", sa.JSON(), nullable=True)
        )

    op.create_table(
        "ocr_results",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("observation_id", sa.Integer(), nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("normalized_text", sa.String(length=512), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("bbox_polygon_json", sa.JSON(), nullable=False),
        sa.Column("is_barcode", sa.Boolean(), nullable=False),
        sa.Column("source_timestamp_sec", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0", name="ck_ocr_results_conf_range"
        ),
        sa.ForeignKeyConstraint(
            ["observation_id"], ["product_observations.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_ocr_results_normalized_text", "ocr_results", ["normalized_text"], unique=False
    )
    op.create_index(
        "ix_ocr_results_observation_id", "ocr_results", ["observation_id"], unique=False
    )
    op.create_index("ix_ocr_results_product_id", "ocr_results", ["product_id"], unique=False)

    op.create_table(
        "product_attributes",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=False),
        sa.Column("source_observation_id", sa.Integer(), nullable=True),
        sa.Column("attribute_name", sa.String(length=128), nullable=False),
        sa.Column("attribute_value", sa.Text(), nullable=False),
        sa.Column("is_known", sa.Boolean(), nullable=False),
        sa.Column("is_verified_identity", sa.Boolean(), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=False),
        sa.Column("extraction_method", sa.String(length=64), nullable=False),
        sa.Column("evidence_text", sa.Text(), nullable=True),
        sa.Column("source_timestamp_sec", sa.Float(), nullable=True),
        sa.Column("has_conflict", sa.Boolean(), nullable=False),
        sa.Column("conflict_details_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "confidence_score >= 0.0 AND confidence_score <= 1.0",
            name="ck_product_attributes_conf_range",
        ),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["source_observation_id"], ["product_observations.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_product_attributes_attribute_name",
        "product_attributes",
        ["attribute_name"],
        unique=False,
    )
    op.create_index(
        "ix_product_attributes_product_id", "product_attributes", ["product_id"], unique=False
    )
    op.create_index(
        "ix_product_attributes_source_observation_id",
        "product_attributes",
        ["source_observation_id"],
        unique=False,
    )

    op.create_table(
        "duplicate_candidates",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("product_a_id", sa.Integer(), nullable=True),
        sa.Column("product_b_id", sa.Integer(), nullable=True),
        sa.Column("video_job_id", sa.Integer(), nullable=True),
        sa.Column("track_a_id", sa.Integer(), nullable=True),
        sa.Column("track_b_id", sa.Integer(), nullable=True),
        sa.Column("embedding_similarity", sa.Float(), nullable=False),
        sa.Column("color_similarity", sa.Float(), nullable=False),
        sa.Column("ocr_similarity", sa.Float(), nullable=False),
        sa.Column("spatial_temporal_score", sa.Float(), nullable=False),
        sa.Column("composite_similarity", sa.Float(), nullable=False),
        sa.Column("decision", sa.String(length=64), nullable=False),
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
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("evidence_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "composite_similarity >= 0.0 AND composite_similarity <= 1.0",
            name="ck_duplicate_candidates_sim_range",
        ),
        sa.ForeignKeyConstraint(["product_a_id"], ["products.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["product_b_id"], ["products.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["video_job_id"], ["video_jobs.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_duplicate_candidates_decision", "duplicate_candidates", ["decision"], unique=False
    )
    op.create_index(
        "ix_duplicate_candidates_product_a_id",
        "duplicate_candidates",
        ["product_a_id"],
        unique=False,
    )
    op.create_index(
        "ix_duplicate_candidates_product_b_id",
        "duplicate_candidates",
        ["product_b_id"],
        unique=False,
    )
    op.create_index(
        "ix_duplicate_candidates_review_status",
        "duplicate_candidates",
        ["review_status"],
        unique=False,
    )
    op.create_index(
        "ix_duplicate_candidates_video_job_id",
        "duplicate_candidates",
        ["video_job_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_duplicate_candidates_video_job_id", table_name="duplicate_candidates")
    op.drop_index("ix_duplicate_candidates_review_status", table_name="duplicate_candidates")
    op.drop_index("ix_duplicate_candidates_product_b_id", table_name="duplicate_candidates")
    op.drop_index("ix_duplicate_candidates_product_a_id", table_name="duplicate_candidates")
    op.drop_index("ix_duplicate_candidates_decision", table_name="duplicate_candidates")
    op.drop_table("duplicate_candidates")

    op.drop_index(
        "ix_product_attributes_source_observation_id", table_name="product_attributes"
    )
    op.drop_index("ix_product_attributes_product_id", table_name="product_attributes")
    op.drop_index("ix_product_attributes_attribute_name", table_name="product_attributes")
    op.drop_table("product_attributes")

    op.drop_index("ix_ocr_results_product_id", table_name="ocr_results")
    op.drop_index("ix_ocr_results_observation_id", table_name="ocr_results")
    op.drop_index("ix_ocr_results_normalized_text", table_name="ocr_results")
    op.drop_table("ocr_results")

    with op.batch_alter_table("product_observations") as batch_op:
        batch_op.drop_column("color_histogram_json")

    with op.batch_alter_table("products") as batch_op:
        batch_op.drop_column("quality_summary_json")
        batch_op.drop_column("identity_evidence_json")
        batch_op.drop_column("color_histogram_json")
        batch_op.drop_column("visual_embedding_json")
        batch_op.drop_column("representative_image_path")
        batch_op.drop_column("representative_observation_id")
        batch_op.drop_column("source_track_ids_json")
        batch_op.drop_column("is_verified_identity")
        batch_op.drop_column("variant")
