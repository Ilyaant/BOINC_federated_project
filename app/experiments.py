from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Recipe, Settings
from app.db.models import (
    BOINCJob,
    ClientPartition,
    Dataset,
    Experiment,
    FLRound,
    ModelCheckpoint,
)
from app.protocol import ARCH, digest, sha
from app.storage import Artifacts
from src.datasets.pipeline import partition
from src.models import build_model as build_fastvit
from src.trainer.fedavg import validate_state
from src.trainer.utils import seed_everything


def sessions(settings: Settings, *, offline: bool = False) -> sessionmaker[Session]:
    url = None if offline else os.getenv("DATABASE_URL")
    if not url:
        settings.database.local_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{settings.database.local_path}"
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    connect_args = {"connect_timeout": 10} if url.startswith("postgresql") else {}
    engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    return sessionmaker(engine, expire_on_commit=False)


def get[T](s: Session, cls: type[T], pk: int, lock: bool = False) -> T:
    obj = s.get(cls, pk, with_for_update=lock, populate_existing=lock)
    if obj is None:
        raise LookupError(f"{cls.__name__} {pk} not found")
    return obj


def upload_dataset(s: Session, store: Artifacts, source: Path, name: str, cfg: Recipe) -> Dataset:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = partition(source, root, cfg.model_dump(mode="json"))
        if len(manifest["classes"]) != cfg.model.num_classes:
            raise ValueError("Number of classes differs from model.num_classes")
        if len(manifest["class_counts"]) != cfg.model.num_classes:
            raise ValueError("Each class needs at least one training image")
        dataset = Dataset(
            name=name,
            classes=manifest["classes"],
            checksum=sha(source),
            source_object=store.put("datasets/raw", source),
            manifest_object=store.json("datasets/manifests", manifest),
            metadata_json={
                "class_counts": manifest["class_counts"],
                "recipe": cfg.model_dump(mode="json"),
            },
        )
        s.add(dataset)
        s.flush()
        for cid, item in enumerate(manifest["clients"]):
            if item["num_images"] < 1:
                raise ValueError(f"Empty training partition {cid}")
            archive = root / f"{cid}.zip"
            s.add(
                ClientPartition(
                    dataset_id=dataset.id,
                    logical_client_id=cid,
                    num_images=item["num_images"],
                    class_distribution=item["class_distribution"],
                    archive_object=store.put("partitions/images", archive),
                    archive_sha256=sha(archive),
                    manifest_object=store.json("partitions/manifests", item),
                )
            )
        return dataset


def configure(
    s: Session, dataset_id: int, name: str, changes: dict, experiment_id: int | None = None
) -> Experiment:
    original = Recipe.model_validate(get(s, Dataset, dataset_id).metadata_json["recipe"])
    if experiment_id is None:
        exp = Experiment(name=name, dataset_id=dataset_id, current_round=0, status="draft")
        current = original
    else:
        exp = get(s, Experiment, experiment_id, lock=True)
        current = Recipe.model_validate(exp.config_json)
        if exp.dataset_id != dataset_id or exp.status in {"completed", "failed", "stopped"}:
            raise ValueError("Dataset or experiment is locked")
    recipe = current.override(changes)
    if original.partition_spec() != recipe.partition_spec():
        raise ValueError("Changing partition parameters requires a new dataset")
    if exp.current_model_checkpoint_id and recipe.dataset.grayscale != current.dataset.grayscale:
        raise ValueError("Cannot change input channels after initialization")
    if recipe.federated.rounds < exp.current_round:
        raise ValueError("Cannot remove started rounds")
    exp.config_json = recipe.model_dump(mode="json")
    exp.name = name
    s.add(exp)
    s.flush()
    return exp


def build_model(cfg: Recipe, initialize: bool = False):
    return build_fastvit(
        cfg.model_dump(mode="json"), pretrained=initialize and cfg.model.pretrained
    )


def save_checkpoint(
    s: Session,
    store: Artifacts,
    exp: Experiment,
    number: int,
    kind: str,
    source: Path,
    config_hash: str,
) -> ModelCheckpoint:
    checkpoint = ModelCheckpoint(
        experiment_id=exp.id,
        round_number=number,
        checkpoint_type=kind,
        object_key=store.put(f"models/{exp.id}/{number}/{kind}", source),
        sha256=sha(source),
        architecture=ARCH,
        config_hash=config_hash,
    )
    s.add(checkpoint)
    s.flush()
    return checkpoint


def initialize(
    s: Session, store: Artifacts, eid: int, source: Path | None = None
) -> ModelCheckpoint:
    exp = get(s, Experiment, eid, lock=True)
    if exp.status != "draft":
        if exp.status == "ready":
            existing = get(s, ModelCheckpoint, exp.current_model_checkpoint_id)
            if source is None or sha(source) == existing.sha256:
                return existing
        raise ValueError("Experiment already initialized")
    cfg = Recipe.model_validate(exp.config_json)
    with TemporaryDirectory() as tmp:
        seed_everything(cfg.seed)
        base = build_model(cfg, initialize=source is None).state_dict()
        if source is None:
            source = Path(tmp) / "initial.safetensors"
            save_file(base, source)
        else:
            try:
                validate_state(base, load_file(source))
            except SafetensorError as e:
                raise ValueError("Invalid safetensors") from e
        checkpoint = save_checkpoint(s, store, exp, 0, "initial", source, digest(exp.config_json))
        exp.current_model_checkpoint_id = checkpoint.id
        exp.status = "ready"
        return checkpoint


def new_job(rnd: FLRound, cid: int, attempt: int) -> BOINCJob:
    return BOINCJob(
        fl_round_id=rnd.id,
        logical_client_id=cid,
        attempt_id=attempt,
        status="pending",
        boinc_workunit_name=f"fl_{rnd.experiment_id}_{rnd.id}_{cid}_{attempt}",
    )


def start(s: Session, eid: int, expected_round: int = 1) -> FLRound:
    exp = get(s, Experiment, eid, lock=True)
    if expected_round <= exp.current_round:
        return s.scalars(
            select(FLRound).filter_by(experiment_id=eid, round_number=expected_round)
        ).one()
    f = Recipe.model_validate(exp.config_json).federated
    if (
        exp.status not in {"ready", "paused"}
        or expected_round != exp.current_round + 1
        or expected_round > f.rounds
    ):
        raise ValueError("Experiment not ready for requested round")
    rnd = FLRound(
        experiment_id=eid,
        round_number=expected_round,
        status="running",
        base_checkpoint_id=exp.current_model_checkpoint_id,
        expected_clients=f.num_clients,
        min_success_clients=f.min_success_clients or f.num_clients,
        started_at=datetime.now(UTC),
        config_json=exp.config_json,
        config_hash=digest(exp.config_json),
    )
    exp.status = "running"
    exp.current_round = expected_round
    s.add(rnd)
    s.flush()
    s.add_all(new_job(rnd, cid, 1) for cid in range(f.num_clients))
    return rnd


def close_round(s: Session, exp: Experiment, rnd: FLRound, status: str) -> None:
    rnd.status = status
    rnd.completed_at = datetime.now(UTC)
    exp.status = status
    for job in s.scalars(select(BOINCJob).filter_by(fl_round_id=rnd.id)):
        if job.status in {"pending", "submitted"}:
            job.status = "cancelled"
            job.completed_at = rnd.completed_at


def stop(s: Session, eid: int) -> Experiment:
    exp = get(s, Experiment, eid, lock=True)
    if exp.status == "running":
        rnd = s.scalars(select(FLRound).filter_by(experiment_id=eid, status="running")).one()
        close_round(s, exp, rnd, "stopped")
    elif exp.status in {"ready", "paused"}:
        exp.status = "stopped"
    return exp
