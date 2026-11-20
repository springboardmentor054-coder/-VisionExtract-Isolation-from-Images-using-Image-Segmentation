"""Add Phase 4 agent execution logs, worker locks, and review provenance columns

Revision ID: 0004_phase4_agent_and_jobs
Revises: 0003_phase3_identity_and_understanding
Create Date: 2026-11-17 17:46:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0004_phase4_agent_and_jobs"
down_revision: Union[str, None] = "0003_phase3_identity_and_understanding"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("video_jobs") as batch_op:
        batch_op.add_column(sa.Column("worker_lock_id", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(
            sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0")
        )
        batch_op.add_column(
            sa.Column("max_retries", sa.Integer(), nullable=False, server_default="2")
        )
        batch_op.add_column(
            sa.Column("processing_params_json", sa.JSON(), nullable=False, server_default="{}")
        )
    op.create_index("ix_video_jobs_worker_lock_id", "video_jobs", ["worker_lock_id"], unique=False)

    with op.batch_alter_table("products") as batch_op:
        batch_op.add_column(
            sa.Column("approval_source", sa.String(length=64), nullable=False, server_default="NONE")
        )
        batch_op.add_column(
            sa.Column(
                "ai_initial_attributes_json", sa.JSON(), nullable=False, server_default="{}"
            )
        )
        batch_op.add_column(
            sa.Column("version", sa.Integer(), nullable=False, server_default="1")
        )

    with op.batch_alter_table("duplicate_candidates") as batch_op:
        batch_op.add_column(sa.Column("resolution_action", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("resolved_by", sa.String(length=128), nullable=True))
        batch_op.add_column(
            sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(sa.Column("merged_into_product_id", sa.Integer(), nullable=True))

    op.create_table(
        "agent_execution_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("video_job_id", sa.Integer(), nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=True),
        sa.Column("step_index", sa.Integer(), nullable=False),
        sa.Column("state_before", sa.String(length=64), nullable=False),
        sa.Column("state_after", sa.String(length=64), nullable=False),
        sa.Column("selected_action", sa.String(length=128), nullable=False),
        sa.Column("tool_name", sa.String(length=128), nullable=False),
        sa.Column("tool_input_json", sa.JSON(), nullable=False),
        sa.Column("tool_output_json", sa.JSON(), nullable=False),
        sa.Column("decision_reason", sa.Text(), nullable=False),
        sa.Column("evidence_snapshot_json", sa.JSON(), nullable=False),
        sa.Column("retry_number", sa.Integer(), nullable=False),
        sa.Column("succeeded", sa.Boolean(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["video_job_id"], ["video_jobs.id",], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_agent_execution_logs_product_id", "agent_execution_logs", ["product_id"], unique=False
    )
    op.create_index(
        "ix_agent_execution_logs_selected_action",
        "agent_execution_logs",
        ["selected_action"],
        unique=False,
    )
    op.create_index(
        "ix_agent_execution_logs_video_job_id",
        "agent_execution_logs",
        ["video_job_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_agent_execution_logs_video_job_id", table_name="agent_execution_logs")
    op.drop_index("ix_agent_execution_logs_selected_action", table_name="agent_execution_logs")
    op.drop_index("ix_agent_execution_logs_product_id", table_name="agent_execution_logs")
    op.drop_table("agent_execution_logs")

    with op.batch_alter_table("duplicate_candidates") as batch_op:
        batch_op.drop_column("merged_into_product_id")
        batch_op.drop_column("resolved_at")
        batch_op.drop_column("resolved_by")
        batch_op.drop_column("resolution_action")

    with op.batch_alter_table("products") as batch_op:
        batch_op.drop_column("version")
        batch_op.drop_column("ai_initial_attributes_json")
        batch_op.drop_column("approval_source")

    op.drop_index("ix_video_jobs_worker_lock_id", table_name="video_jobs")
    with op.batch_alter_table("video_jobs") as batch_op:
        batch_op.drop_column("processing_params_json")
        batch_op.drop_column("max_retries")
        batch_op.drop_column("retry_count")
        batch_op.drop_column("locked_at")
        batch_op.drop_column("worker_lock_id")
