"""Add Phase 2 video tracking, frame quality, and hybrid segmentation observation fields

Revision ID: 0002_phase2_observation_fields
Revises: 0001_initial_schema
Create Date: 2026-11-16 22:28:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0002_phase2_observation_fields"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("video_jobs") as batch_op:
        batch_op.add_column(
            sa.Column("detections_count", sa.Integer(), nullable=False, server_default="0")
        )
        batch_op.add_column(
            sa.Column("tracks_count", sa.Integer(), nullable=False, server_default="0")
        )
        batch_op.add_column(
            sa.Column("processing_time_sec", sa.Float(), nullable=True)
        )

    with op.batch_alter_table("product_observations") as batch_op:
        batch_op.add_column(
            sa.Column("exposure_score", sa.Float(), nullable=False, server_default="0.0")
        )
        batch_op.add_column(
            sa.Column("truncation_score", sa.Float(), nullable=False, server_default="1.0")
        )
        batch_op.add_column(
            sa.Column("visible_area_ratio", sa.Float(), nullable=False, server_default="0.0")
        )
        batch_op.add_column(
            sa.Column("quality_score", sa.Float(), nullable=False, server_default="0.0")
        )
        batch_op.add_column(
            sa.Column("mask_coverage_ratio", sa.Float(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("mask_is_valid", sa.Boolean(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("source_frame_path", sa.String(length=1024), nullable=True)
        )
        batch_op.add_column(
            sa.Column("original_crop_path", sa.String(length=1024), nullable=True)
        )
        batch_op.add_column(
            sa.Column("segmentation_mask_path", sa.String(length=1024), nullable=True)
        )
        batch_op.add_column(
            sa.Column("rgba_asset_path", sa.String(length=1024), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                "processing_status",
                sa.String(length=64),
                nullable=False,
                server_default="DETECTED",
            )
        )
        batch_op.add_column(
            sa.Column("review_reason", sa.Text(), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("product_observations") as batch_op:
        batch_op.drop_column("review_reason")
        batch_op.drop_column("processing_status")
        batch_op.drop_column("rgba_asset_path")
        batch_op.drop_column("segmentation_mask_path")
        batch_op.drop_column("original_crop_path")
        batch_op.drop_column("source_frame_path")
        batch_op.drop_column("mask_is_valid")
        batch_op.drop_column("mask_coverage_ratio")
        batch_op.drop_column("quality_score")
        batch_op.drop_column("visible_area_ratio")
        batch_op.drop_column("truncation_score")
        batch_op.drop_column("exposure_score")

    with op.batch_alter_table("video_jobs") as batch_op:
        batch_op.drop_column("processing_time_sec")
        batch_op.drop_column("tracks_count")
        batch_op.drop_column("detections_count")
