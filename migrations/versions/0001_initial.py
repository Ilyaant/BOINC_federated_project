"""Create the federated training control plane."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    sqlite = op.get_context().dialect.name == "sqlite"
    op.create_table(
        "datasets",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("classes", sa.JSON(), nullable=False),
        sa.Column("source_object", sa.String(), nullable=False),
        sa.Column("manifest_object", sa.String(), nullable=False),
        sa.Column("checksum", sa.String(), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
    )
    # SQLite allows a forward reference, but cannot add a constraint via ALTER.
    current_checkpoint = []
    if sqlite:
        current_checkpoint.append(
            sa.ForeignKey("model_checkpoints.id", name="fk_experiment_current_checkpoint")
        )
    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("config_json", sa.JSON(), nullable=False),
        sa.Column("dataset_id", sa.Integer(), sa.ForeignKey("datasets.id"), nullable=False),
        sa.Column("current_round", sa.Integer(), nullable=False),
        sa.Column("current_model_checkpoint_id", sa.Integer(), *current_checkpoint),
        sa.Column("best_score", sa.Float()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "client_partitions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("dataset_id", sa.Integer(), sa.ForeignKey("datasets.id"), nullable=False),
        sa.Column("logical_client_id", sa.Integer(), nullable=False),
        sa.Column("manifest_object", sa.String(), nullable=False),
        sa.Column("archive_object", sa.String(), nullable=False),
        sa.Column("archive_sha256", sa.String(), nullable=False),
        sa.Column("num_images", sa.Integer(), nullable=False),
        sa.Column("class_distribution", sa.JSON(), nullable=False),
        sa.UniqueConstraint("dataset_id", "logical_client_id", name="uq_partition_client"),
    )
    op.create_table(
        "model_checkpoints",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.Integer(),
            sa.ForeignKey("experiments.id"),
            nullable=False,
        ),
        sa.Column("round_number", sa.Integer(), nullable=False),
        sa.Column("checkpoint_type", sa.String(), nullable=False),
        sa.Column("object_key", sa.String(), nullable=False),
        sa.Column("sha256", sa.String(), nullable=False),
        sa.Column("architecture", sa.String(), nullable=False),
        sa.Column("config_hash", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "experiment_id",
            "round_number",
            "checkpoint_type",
            name="uq_checkpoint_version",
        ),
    )
    if not sqlite:
        op.create_foreign_key(
            "fk_experiment_current_checkpoint",
            "experiments",
            "model_checkpoints",
            ["current_model_checkpoint_id"],
            ["id"],
        )
    op.create_table(
        "fl_rounds",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.Integer(),
            sa.ForeignKey("experiments.id"),
            nullable=False,
        ),
        sa.Column("round_number", sa.Integer(), nullable=False),
        sa.Column(
            "base_checkpoint_id",
            sa.Integer(),
            sa.ForeignKey("model_checkpoints.id"),
            nullable=False,
        ),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("expected_clients", sa.Integer(), nullable=False),
        sa.Column("min_success_clients", sa.Integer(), nullable=False),
        sa.Column("config_json", sa.JSON(), nullable=False),
        sa.Column("config_hash", sa.String(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("experiment_id", "round_number", name="uq_experiment_round"),
    )
    op.create_table(
        "boinc_jobs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("fl_round_id", sa.Integer(), sa.ForeignKey("fl_rounds.id"), nullable=False),
        sa.Column("logical_client_id", sa.Integer(), nullable=False),
        sa.Column("attempt_id", sa.Integer(), nullable=False),
        sa.Column("boinc_workunit_name", sa.String(), nullable=False, unique=True),
        sa.Column("boinc_result_name", sa.String()),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("submitted_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("error_message", sa.String()),
        sa.UniqueConstraint(
            "fl_round_id", "logical_client_id", "attempt_id", name="uq_job_attempt"
        ),
        sa.UniqueConstraint("id", "fl_round_id", "logical_client_id", name="uq_job_client"),
    )
    op.create_table(
        "client_updates",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("fl_round_id", sa.Integer(), sa.ForeignKey("fl_rounds.id"), nullable=False),
        sa.Column("logical_client_id", sa.Integer(), nullable=False),
        sa.Column("job_id", sa.Integer(), nullable=False),
        sa.Column("result_name", sa.String(), nullable=False, unique=True),
        sa.Column("result_object_key", sa.String(), nullable=False),
        sa.Column("checkpoint_sha256", sa.String(), nullable=False),
        sa.Column("update_object_key", sa.String()),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("num_images", sa.Integer(), nullable=False),
        sa.Column("num_patches", sa.Integer(), nullable=False),
        sa.Column("accepted", sa.Boolean(), nullable=False),
        sa.Column("reason", sa.String()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["job_id", "fl_round_id", "logical_client_id"],
            ["boinc_jobs.id", "boinc_jobs.fl_round_id", "boinc_jobs.logical_client_id"],
            name="fk_update_job_client",
        ),
    )
    op.create_index(
        "uq_accepted_client_update",
        "client_updates",
        ["fl_round_id", "logical_client_id"],
        unique=True,
        postgresql_where=sa.text("accepted"),
        sqlite_where=sa.text("accepted"),
    )
    op.create_table(
        "metric_history",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.Integer(),
            sa.ForeignKey("experiments.id"),
            nullable=False,
        ),
        sa.Column("round_number", sa.Integer(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("object_key", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("experiment_id", "round_number", name="uq_metric_history_round"),
    )


def downgrade() -> None:
    op.drop_table("metric_history")
    op.drop_table("client_updates")
    op.drop_table("boinc_jobs")
    op.drop_table("fl_rounds")
    if op.get_context().dialect.name == "sqlite":
        op.execute("UPDATE experiments SET current_model_checkpoint_id = NULL")
    else:
        op.drop_constraint("fk_experiment_current_checkpoint", "experiments", type_="foreignkey")
    op.drop_table("model_checkpoints")
    op.drop_table("client_partitions")
    op.drop_table("experiments")
    op.drop_table("datasets")
