"""Control-plane records. Large artifacts are stored by object key only."""

from datetime import UTC, datetime
from typing import Any, ClassVar

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    UniqueConstraint,
    text,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator


def utcnow() -> datetime:
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Use aware UTC values even on SQLite, which drops the UTC offset."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.utcoffset() is None:
            raise ValueError("Expected a timezone-aware datetime")
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class Base(DeclarativeBase):
    type_annotation_map: ClassVar = {datetime: UTCDateTime()}


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    classes: Mapped[list[str]] = mapped_column(JSON)
    source_object: Mapped[str]
    manifest_object: Mapped[str]
    checksum: Mapped[str]
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    status: Mapped[str]
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    current_round: Mapped[int] = mapped_column(default=0)
    current_model_checkpoint_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "model_checkpoints.id",
            name="fk_experiment_current_checkpoint",
            use_alter=True,
        )
    )
    best_score: Mapped[float | None]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class ClientPartition(Base):
    __tablename__ = "client_partitions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "logical_client_id", name="uq_partition_client"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    logical_client_id: Mapped[int]
    manifest_object: Mapped[str]
    archive_object: Mapped[str]
    archive_sha256: Mapped[str]
    num_images: Mapped[int]
    class_distribution: Mapped[dict[str, Any]] = mapped_column(JSON)


class ModelCheckpoint(Base):
    __tablename__ = "model_checkpoints"
    __table_args__ = (
        UniqueConstraint(
            "experiment_id",
            "round_number",
            "checkpoint_type",
            name="uq_checkpoint_version",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"))
    round_number: Mapped[int]
    checkpoint_type: Mapped[str]
    object_key: Mapped[str]
    sha256: Mapped[str]
    architecture: Mapped[str]
    config_hash: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class FLRound(Base):
    __tablename__ = "fl_rounds"
    __table_args__ = (
        UniqueConstraint("experiment_id", "round_number", name="uq_experiment_round"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"))
    round_number: Mapped[int]
    base_checkpoint_id: Mapped[int] = mapped_column(ForeignKey("model_checkpoints.id"))
    status: Mapped[str]
    expected_clients: Mapped[int]
    min_success_clients: Mapped[int]
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    config_hash: Mapped[str]
    started_at: Mapped[datetime | None]
    completed_at: Mapped[datetime | None]


class BOINCJob(Base):
    __tablename__ = "boinc_jobs"
    __table_args__ = (
        UniqueConstraint("fl_round_id", "logical_client_id", "attempt_id", name="uq_job_attempt"),
        UniqueConstraint("id", "fl_round_id", "logical_client_id", name="uq_job_client"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    fl_round_id: Mapped[int] = mapped_column(ForeignKey("fl_rounds.id"))
    logical_client_id: Mapped[int]
    attempt_id: Mapped[int]
    boinc_workunit_name: Mapped[str] = mapped_column(unique=True)
    boinc_result_name: Mapped[str | None]
    status: Mapped[str]
    submitted_at: Mapped[datetime | None]
    completed_at: Mapped[datetime | None]
    error_message: Mapped[str | None]


class ClientUpdate(Base):
    __tablename__ = "client_updates"
    __table_args__ = (
        # An update must count towards the same round and client as the job.
        ForeignKeyConstraint(
            ["job_id", "fl_round_id", "logical_client_id"],
            ["boinc_jobs.id", "boinc_jobs.fl_round_id", "boinc_jobs.logical_client_id"],
            name="fk_update_job_client",
        ),
        Index(
            "uq_accepted_client_update",
            "fl_round_id",
            "logical_client_id",
            unique=True,
            postgresql_where=text("accepted"),
            sqlite_where=text("accepted"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    fl_round_id: Mapped[int] = mapped_column(ForeignKey("fl_rounds.id"))
    logical_client_id: Mapped[int]
    job_id: Mapped[int]
    result_name: Mapped[str] = mapped_column(unique=True)
    result_object_key: Mapped[str]
    checkpoint_sha256: Mapped[str]
    update_object_key: Mapped[str | None]
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    num_images: Mapped[int] = mapped_column(default=0)
    num_patches: Mapped[int] = mapped_column(default=0)
    accepted: Mapped[bool] = mapped_column(default=False)
    reason: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class MetricHistory(Base):
    __tablename__ = "metric_history"
    __table_args__ = (
        UniqueConstraint("experiment_id", "round_number", name="uq_metric_history_round"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"))
    round_number: Mapped[int]
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    object_key: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
