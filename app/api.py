"""HTTP control plane. Only the separate orchestrator dispatches work."""

import os
import shutil
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from secrets import compare_digest
from tempfile import TemporaryDirectory
from typing import Annotated, Any

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from app import experiments
from app.config import Recipe, Schema, load
from app.db.models import (
    BOINCJob,
    ClientUpdate,
    Dataset,
    Experiment,
    FLRound,
    MetricHistory,
    ModelCheckpoint,
)
from app.storage import Artifacts

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


class NewExperiment(Schema):
    name: Name
    dataset_id: PositiveInt
    config: dict[str, Any] = Field(default_factory=dict)


class Record(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int


class DatasetView(Record):
    name: str
    classes: list[str]
    checksum: str
    metadata_json: dict[str, Any]


class ExperimentView(Record):
    name: str
    dataset_id: int
    status: str
    current_round: int
    current_model_checkpoint_id: int | None
    best_score: float | None
    created_at: datetime
    updated_at: datetime
    config_json: Recipe


class RoundView(Record):
    experiment_id: int
    round_number: int
    base_checkpoint_id: int
    status: str
    expected_clients: int
    min_success_clients: int
    started_at: datetime | None
    completed_at: datetime | None
    config_hash: str
    config_json: Recipe


class JobView(Record):
    fl_round_id: int
    logical_client_id: int
    attempt_id: int
    boinc_workunit_name: str
    boinc_result_name: str | None
    status: str
    submitted_at: datetime | None
    completed_at: datetime | None
    error_message: str | None


class ResultView(Record):
    fl_round_id: int
    logical_client_id: int
    job_id: int
    result_name: str
    accepted: bool
    reason: str | None
    checkpoint_sha256: str
    num_images: int
    num_patches: int
    metrics_json: dict[str, Any]
    created_at: datetime


class HistoryView(Record):
    experiment_id: int
    round_number: int
    metrics_json: dict[str, Any]
    created_at: datetime


class CheckpointView(Record):
    experiment_id: int
    round_number: int
    checkpoint_type: str
    architecture: str
    config_hash: str
    sha256: str
    created_at: datetime


@contextmanager
def staged(upload: UploadFile, suffix: str) -> Iterator[Path]:
    # Ignore client paths; the artifact store uses the suffix of this local file.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        with path.open("wb") as dest:
            shutil.copyfileobj(upload.file, dest)
        yield path


def create_app() -> FastAPI:
    settings = load()
    db = experiments.sessions(settings)
    store = Artifacts(settings.storage)
    token = os.getenv("API_TOKEN", "").encode()
    app = FastAPI(title="Federated learning control plane", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def authenticate(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Reject unauthenticated uploads before parsing multipart bodies.
        if token:
            scheme, _, value = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not compare_digest(token, value.encode()):
                return JSONResponse(
                    {"detail": "Invalid bearer token"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
        elif not request.client or request.client.host not in {"127.0.0.1", "::1"}:
            return JSONResponse({"detail": "API_TOKEN required outside localhost"}, status_code=403)
        return await call_next(request)

    @contextmanager
    def transaction(*, conflict: bool = False) -> Iterator[Session]:
        try:
            with db.begin() as session:
                yield session
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValidationError as exc:
            raise HTTPException(
                422, exc.errors(include_context=False, include_input=False)
            ) from exc
        except ValueError as exc:
            raise HTTPException(409 if conflict else 422, str(exc)[:1000]) from exc

    @app.post("/datasets", status_code=201, response_model=DatasetView)
    def upload_dataset(
        file: UploadFile, name: Annotated[Name, Form()], config: Annotated[str, Form()] = "{}"
    ) -> Dataset:
        with staged(file, ".zip") as source, transaction() as s:
            changes = TypeAdapter(dict[str, Any]).validate_json(config)
            recipe = settings.recipe.override(changes)
            return experiments.upload_dataset(s, store, source, name, recipe)

    @app.get("/datasets/{dataset_id}", response_model=DatasetView)
    def dataset(dataset_id: PositiveInt) -> Dataset:
        with transaction() as s:
            return experiments.get(s, Dataset, dataset_id)

    @app.post("/experiments", status_code=201, response_model=ExperimentView)
    def create_experiment(body: NewExperiment) -> Experiment:
        with transaction() as s:
            return experiments.configure(s, body.dataset_id, body.name, body.config)

    @app.get("/experiments", response_model=list[ExperimentView])
    def experiments_list() -> list[Experiment]:
        with transaction() as s:
            return list(s.scalars(select(Experiment).order_by(Experiment.id)))

    @app.get("/experiments/{eid}", response_model=ExperimentView)
    def experiment(eid: PositiveInt) -> Experiment:
        with transaction() as s:
            return experiments.get(s, Experiment, eid)

    @app.patch("/experiments/{eid}/config", response_model=ExperimentView)
    def patch_config(eid: PositiveInt, changes: dict[str, Any]) -> Experiment:
        with transaction(conflict=True) as s:
            exp = experiments.get(s, Experiment, eid, lock=True)
            updated = experiments.configure(s, exp.dataset_id, exp.name, changes, eid)
            s.refresh(updated)  # Include the updated timestamp before detaching the row.
            return updated

    @app.put("/experiments/{eid}/initial-checkpoint", response_model=CheckpointView)
    def upload_checkpoint(eid: PositiveInt, file: UploadFile) -> ModelCheckpoint:
        with staged(file, ".safetensors") as source, transaction() as s:
            return experiments.initialize(s, store, eid, source)

    @app.post("/experiments/{eid}/initialize", response_model=CheckpointView)
    def initialize(eid: PositiveInt) -> ModelCheckpoint:
        with transaction(conflict=True) as s:
            return experiments.initialize(s, store, eid)

    @app.put("/experiments/{eid}/rounds/{number}", response_model=RoundView)
    def start_round(eid: PositiveInt, number: PositiveInt) -> FLRound:
        with transaction(conflict=True) as s:
            return experiments.start(s, eid, number)

    @app.post("/experiments/{eid}/stop", response_model=ExperimentView)
    def stop(eid: PositiveInt) -> Experiment:
        with transaction() as s:
            exp = experiments.stop(s, eid)
            s.flush()
            s.refresh(exp)
            return exp

    @app.get("/experiments/{eid}/rounds", response_model=list[RoundView])
    def rounds(eid: PositiveInt) -> list[FLRound]:
        with transaction() as s:
            experiments.get(s, Experiment, eid)
            return list(
                s.scalars(
                    select(FLRound).filter_by(experiment_id=eid).order_by(FLRound.round_number)
                )
            )

    @app.get("/experiments/{eid}/rounds/{number}", response_model=RoundView)
    def round_status(eid: PositiveInt, number: PositiveInt) -> FLRound:
        with transaction() as s:
            rnd = s.scalar(select(FLRound).filter_by(experiment_id=eid, round_number=number))
            if rnd is None:
                raise HTTPException(404, "Round not found")
            return rnd

    @app.get("/experiments/{eid}/jobs", response_model=list[JobView])
    def jobs(eid: PositiveInt, round_number: PositiveInt | None = None) -> list[BOINCJob]:
        with transaction() as s:
            experiments.get(s, Experiment, eid)
            query = select(BOINCJob).join(FLRound).where(FLRound.experiment_id == eid)
            if round_number is not None:
                query = query.where(FLRound.round_number == round_number)
            return list(s.scalars(query.order_by(FLRound.round_number, BOINCJob.id)))

    @app.get("/experiments/{eid}/results", response_model=list[ResultView])
    def results(eid: PositiveInt, round_number: PositiveInt | None = None) -> list[ClientUpdate]:
        with transaction() as s:
            experiments.get(s, Experiment, eid)
            query = select(ClientUpdate).join(FLRound).where(FLRound.experiment_id == eid)
            if round_number is not None:
                query = query.where(FLRound.round_number == round_number)
            return list(s.scalars(query.order_by(FLRound.round_number, ClientUpdate.id)))

    @app.get("/experiments/{eid}/history", response_model=list[HistoryView])
    def history(eid: PositiveInt) -> list[MetricHistory]:
        with transaction() as s:
            experiments.get(s, Experiment, eid)
            return list(
                s.scalars(
                    select(MetricHistory)
                    .filter_by(experiment_id=eid)
                    .order_by(MetricHistory.round_number)
                )
            )

    @app.get("/experiments/{eid}/checkpoints", response_model=list[CheckpointView])
    def checkpoints(eid: PositiveInt) -> list[ModelCheckpoint]:
        with transaction() as s:
            experiments.get(s, Experiment, eid)
            return list(
                s.scalars(
                    select(ModelCheckpoint)
                    .filter_by(experiment_id=eid)
                    .order_by(ModelCheckpoint.round_number, ModelCheckpoint.id)
                )
            )

    @app.get("/checkpoints/{checkpoint_id}/download", response_class=FileResponse)
    def download(checkpoint_id: PositiveInt) -> FileResponse:
        with transaction() as s:
            cp = experiments.get(s, ModelCheckpoint, checkpoint_id)
        tmp = TemporaryDirectory()
        try:
            path = store.fetch(cp.object_key, Path(tmp.name) / "model.safetensors", cp.sha256)
        except (OSError, ValueError, BotoCoreError, ClientError) as exc:
            tmp.cleanup()
            raise HTTPException(502, "Checkpoint unavailable or invalid SHA256") from exc
        return FileResponse(
            path,
            filename=f"checkpoint-{cp.id}.safetensors",
            media_type="application/octet-stream",
            headers={"ETag": f'"{cp.sha256}"'},
            background=BackgroundTask(tmp.cleanup),
        )

    return app
