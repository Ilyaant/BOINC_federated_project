from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import SafetensorError
from safetensors.torch import load_file
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Recipe
from app.db.models import (
    BOINCJob,
    ClientPartition,
    ClientUpdate,
    Dataset,
    Experiment,
    FLRound,
    ModelCheckpoint,
)
from app.experiments import get
from app.protocol import ARCH, INPUTS, OUTPUTS, VERSION, Identity, Result, Task, digest, verify
from app.storage import Artifacts
from src.trainer.aggregation import deserialize_confusion_matrix
from src.trainer.fedavg import validate_state


def inputs(
    s: Session, exp: Experiment, rnd: FLRound, job: BOINCJob
) -> tuple[Task, ModelCheckpoint, ClientPartition]:
    cp = get(s, ModelCheckpoint, rnd.base_checkpoint_id)
    dataset = get(s, Dataset, exp.dataset_id)
    part = s.scalars(
        select(ClientPartition).filter_by(
            dataset_id=dataset.id, logical_client_id=job.logical_client_id
        )
    ).one()
    if (
        digest(rnd.config_json) != rnd.config_hash
        or cp.experiment_id != exp.id
        or cp.architecture != ARCH
        or cp.round_number != rnd.round_number - 1
    ):
        raise ValueError("Inconsistent round snapshot")
    task = Task(
        experiment_id=exp.id,
        round_id=rnd.id,
        round_number=rnd.round_number,
        logical_client_id=job.logical_client_id,
        attempt_id=job.attempt_id,
        base_model_sha256=cp.sha256,
        config_sha256=rnd.config_hash,
        partition_sha256=part.archive_sha256,
        config=Recipe.model_validate(rnd.config_json),
        classes=dataset.classes,
        class_counts=dataset.metadata_json["class_counts"],
    )
    return task, cp, part


def validate_report(report: Result, task: Task, part: ClientPartition) -> None:
    if report.worker_version != VERSION:
        raise ValueError("Unsupported worker version")
    for key in Identity.model_fields:
        if getattr(report, key) != getattr(task, key):
            raise ValueError(f"Mismatched {key}")
    if report.num_images != part.num_images or report.num_patches < report.num_images:
        raise ValueError("Wrong training counts")
    if (
        report.metrics.get("train_loss") != report.train_loss
        or report.metrics.get("lr") != report.lr
    ):
        raise ValueError("Inconsistent training metrics")
    prefixes = ("train_", "train_image_", "val_", "val_image_")
    allowed = {
        prefix + key
        for prefix in prefixes
        for key in ("accuracy", "f1", "precision", "recall", "confusion_matrix")
    }
    if report.metrics.keys() - allowed - {"train_loss", "val_loss", "lr"}:
        raise ValueError("Unexpected metric")
    for prefix in prefixes:
        value = report.metrics.get(prefix + "confusion_matrix")
        if not value or not isinstance(value, str):
            raise ValueError("Missing confusion matrix")
        matrix = deserialize_confusion_matrix(value)
        if matrix.shape != (len(task.classes), len(task.classes)) or matrix.max() > 2**31 - 1:
            raise ValueError("Invalid class count")
        if prefix == "train_image_" and int(matrix.sum()) != part.num_images:
            raise ValueError("Inconsistent train image matrix")
        if prefix == "train_" and int(matrix.sum()) != report.num_patches:
            raise ValueError("Inconsistent train patch matrix")
    for key, value in report.metrics.items():
        if not key.endswith("confusion_matrix") and (
            not isinstance(value, float) or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid metric {key}")


def expired(started_at: datetime, timeout: int, now: datetime) -> bool:
    return (now - started_at).total_seconds() >= timeout


def assimilate(
    s: Session, store: Artifacts, workunit: str, result_name: str, slot: Path
) -> ClientUpdate:
    """Called with trusted BOINC workunit/result names, never with IDs from the host."""
    job = s.scalars(select(BOINCJob).filter_by(boinc_workunit_name=workunit)).one_or_none()
    if job is None:
        raise ValueError("Unknown workunit")
    eid = get(s, FLRound, job.fl_round_id).experiment_id
    exp = get(s, Experiment, eid, lock=True)
    s.refresh(job)
    existing = s.scalars(select(ClientUpdate).filter_by(result_name=result_name)).one_or_none()
    if existing is not None:
        if existing.job_id != job.id:
            raise ValueError("Result name reused across workunits")
        return existing
    rnd = get(s, FLRound, job.fl_round_id, lock=True)
    task, cp, part = inputs(s, exp, rnd, job)
    report_path, update_path = (slot / filename for filename in OUTPUTS)
    if report_path.stat().st_size > 2**20 or update_path.stat().st_size > 128 * 2**20:
        raise ValueError("Result too large")
    report = Result.model_validate_json(report_path.read_bytes())
    verify(update_path, report.update_sha256)
    now = datetime.now(UTC)
    f = task.config.federated
    reason = None
    try:
        validate_report(report, task, part)
        if (
            rnd.status != "running"
            or exp.current_model_checkpoint_id != cp.id
            or expired(rnd.started_at, f.timeout, now)
        ):
            reason = "closed or expired round"
        elif s.scalar(
            select(ClientUpdate.id).filter_by(
                fl_round_id=rnd.id, logical_client_id=job.logical_client_id, accepted=True
            )
        ):
            reason = "duplicate logical client"
        elif (
            job.submitted_at is None
            or job.status not in {"submitted", "timeout", "failed"}
            or (
                (job.status != "submitted" or expired(job.submitted_at, f.attempt_timeout, now))
                and not f.accept_late_results
            )
        ):
            reason = "expired attempt"
        else:
            with TemporaryDirectory() as tmp:
                base = store.fetch(cp.object_key, Path(tmp) / INPUTS[1], cp.sha256)
                validate_state(load_file(base), load_file(update_path))
    except (ValueError, SafetensorError, OverflowError) as exc:
        reason = str(exc)[:500] or "invalid result"
    prefix = f"rounds/{rnd.id}/jobs/{job.id}"
    record = ClientUpdate(
        fl_round_id=rnd.id,
        logical_client_id=job.logical_client_id,
        job_id=job.id,
        result_name=result_name,
        checkpoint_sha256=report.base_model_sha256,
        update_object_key=store.put(f"{prefix}/updates", update_path),
        result_object_key=store.put(f"{prefix}/reports", report_path),
        metrics_json=report.metrics,
        num_images=report.num_images,
        num_patches=report.num_patches,
        accepted=reason is None,
        reason=reason,
    )
    store.json(f"{prefix}/logs", report.log)
    s.add(record)
    if job.status == "submitted" or reason is None:
        job.status = "success" if reason is None else "failed"
        job.boinc_result_name = result_name
        job.completed_at = now
        job.error_message = reason
    s.flush()
    return record
