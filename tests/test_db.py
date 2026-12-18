"""Exercise the actual revisions, not just metadata.create_all()."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    Base,
    BOINCJob,
    ClientPartition,
    ClientUpdate,
    Dataset,
    Experiment,
    FLRound,
    MetricHistory,
    ModelCheckpoint,
)

INI = Path(__file__).resolve().parents[1] / "alembic.ini"


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[sa.Engine]:
    url = f"sqlite:///{tmp_path / 'test.sqlite'}"
    monkeypatch.setenv("DATABASE_URL", url)
    command.upgrade(Config(INI), "head")
    engine = sa.create_engine(url)
    with engine.connect() as conn:
        conn.exec_driver_sql("PRAGMA foreign_keys = ON")
    yield engine
    engine.dispose()


def test_sqlite_migration_matches_models_and_downgrades(database: sa.Engine) -> None:
    config = Config(INI)
    command.check(config)
    assert set(sa.inspect(database).get_table_names()) == set(Base.metadata.tables) | {
        "alembic_version"
    }
    command.downgrade(config, "base")
    assert sa.inspect(database).get_table_names() == ["alembic_version"]


def test_postgres_offline_sql(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://localhost/test")
    output = StringIO()
    config = Config(INI, output_buffer=output)
    command.upgrade(config, "head", sql=True)
    up = output.getvalue()
    assert up.count("CREATE TABLE ") == len(Base.metadata.tables) + 1
    assert "id SERIAL NOT NULL" in up
    assert "created_at TIMESTAMP WITH TIME ZONE" in up
    assert "ALTER TABLE experiments ADD CONSTRAINT fk_experiment_current_checkpoint" in up
    assert (
        "CREATE UNIQUE INDEX uq_accepted_client_update ON client_updates "
        "(fl_round_id, logical_client_id) WHERE accepted" in up
    )
    command.downgrade(config, "head:base", sql=True)
    down = output.getvalue()[len(up) :]
    assert down.index("DROP CONSTRAINT fk_experiment_current_checkpoint") < down.index(
        "DROP TABLE model_checkpoints"
    )


@pytest.fixture
def session(database: sa.Engine) -> Iterator[Session]:
    with Session(database) as db:
        dataset = Dataset(
            name="sample",
            classes=["a", "b"],
            source_object="source.zip",
            manifest_object="manifest.json",
            checksum="a" * 64,
            metadata_json={"train": {"count": 3}},
        )
        db.add(dataset)
        db.flush()
        experiment = Experiment(
            name="trial",
            dataset_id=dataset.id,
            status="running",
            config_json={"seed": 42},
        )
        db.add(experiment)
        db.flush()
        checkpoint = ModelCheckpoint(
            experiment_id=experiment.id,
            round_number=0,
            checkpoint_type="global",
            object_key="base.safetensors",
            sha256="b" * 64,
            architecture="fastvit_t8",
            config_hash="c" * 64,
        )
        db.add(checkpoint)
        db.flush()
        experiment.current_model_checkpoint_id = checkpoint.id
        fl_round = FLRound(
            experiment_id=experiment.id,
            round_number=1,
            base_checkpoint_id=checkpoint.id,
            status="running",
            expected_clients=2,
            min_success_clients=1,
            config_json=experiment.config_json,
            config_hash=checkpoint.config_hash,
            started_at=datetime(2026, 5, 1, 12, tzinfo=timezone(timedelta(hours=3))),
        )
        db.add(fl_round)
        db.flush()
        db.add_all(
            [
                ClientPartition(
                    dataset_id=dataset.id,
                    logical_client_id=0,
                    manifest_object="client.json",
                    archive_object="client.zip",
                    archive_sha256="d" * 64,
                    num_images=3,
                    class_distribution={"a": 2, "b": 1},
                ),
                MetricHistory(
                    experiment_id=experiment.id,
                    round_number=1,
                    metrics_json={"loss": 0.1},
                    object_key="metrics.json",
                ),
                BOINCJob(
                    fl_round_id=fl_round.id,
                    logical_client_id=0,
                    attempt_id=1,
                    status="pending",
                    boinc_workunit_name="wu-1",
                ),
            ]
        )
        db.commit()
        yield db


def test_round_trip(session: Session) -> None:
    dataset = session.scalars(sa.select(Dataset)).one()
    experiment = session.scalars(sa.select(Experiment)).one()
    fl_round = session.scalars(sa.select(FLRound)).one()
    assert dataset.metadata_json == {"train": {"count": 3}}
    assert dataset.classes == ["a", "b"]
    assert "metadata" in Dataset.__table__.columns
    assert experiment.created_at.tzinfo is UTC
    assert experiment.updated_at.tzinfo is UTC
    assert experiment.current_model_checkpoint_id == fl_round.base_checkpoint_id
    assert fl_round.started_at == datetime(2026, 5, 1, 9, tzinfo=UTC)
    assert fl_round.started_at.tzinfo is UTC
    assert fl_round.completed_at is None
    assert fl_round.config_json == {"seed": 42}


@pytest.mark.parametrize(
    ("model", "changes"),
    [
        (ClientPartition, {}),
        (ModelCheckpoint, {}),
        (MetricHistory, {}),
        (FLRound, {}),
        (BOINCJob, {"boinc_workunit_name": "other"}),
        (BOINCJob, {"attempt_id": 2}),
    ],
)
def test_unique_versions(session: Session, model: type[Base], changes: dict) -> None:
    table = model.__table__
    values = dict(session.execute(sa.select(table)).mappings().one())
    del values["id"]
    with pytest.raises(IntegrityError, match="UNIQUE constraint failed"):
        session.execute(table.insert().values(values | changes))


def result(job: BOINCJob, name: str, *, accepted: bool = False) -> ClientUpdate:
    return ClientUpdate(
        job_id=job.id,
        fl_round_id=job.fl_round_id,
        logical_client_id=job.logical_client_id,
        result_name=name,
        result_object_key=f"{name}.json",
        checkpoint_sha256="b" * 64,
        accepted=accepted,
        update_object_key=f"{name}.safetensors" if accepted else None,
        reason=None if accepted else "late",
    )


def test_one_vote_across_attempts_and_multiple_diagnostics(session: Session) -> None:
    first = session.scalars(sa.select(BOINCJob)).one()
    retry = BOINCJob(
        fl_round_id=first.fl_round_id,
        logical_client_id=first.logical_client_id,
        attempt_id=2,
        boinc_workunit_name="wu-2",
        status="submitted",
    )
    session.add(retry)
    session.flush()
    session.add_all(
        [
            result(first, "accepted", accepted=True),
            result(first, "late-1"),
            result(retry, "late-2"),
        ]
    )
    session.commit()
    with pytest.raises(IntegrityError, match="UNIQUE constraint failed"):
        session.add(result(retry, "second-vote", accepted=True))
        session.flush()
    session.rollback()
    with pytest.raises(IntegrityError, match="UNIQUE constraint failed"):
        session.add(result(retry, "late-1"))
        session.flush()


def test_update_cannot_vote_for_another_client(session: Session) -> None:
    job = session.scalars(sa.select(BOINCJob)).one()
    update = result(job, "mismatch", accepted=True)
    update.logical_client_id += 1
    session.add(update)
    with pytest.raises(IntegrityError, match="FOREIGN KEY constraint failed"):
        session.flush()
