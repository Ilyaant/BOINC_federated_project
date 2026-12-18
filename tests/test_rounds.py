import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import pytest
import torch
from moto import mock_aws
from safetensors.torch import save_file
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.boinc.assimilator import ResultAssimilator
from app.boinc.backend import CreateWork
from app.boinc.callback import publish
from app.config import load
from app.db.models import (
    Base,
    BOINCJob,
    ClientUpdate,
    Experiment,
    FLRound,
    MetricHistory,
    ModelCheckpoint,
)
from app.demo import SMALL, run, synthetic
from app.experiments import configure, initialize, start, stop, upload_dataset
from app.orchestrator import Orchestrator
from app.protocol import ARCH, INPUTS, OUTPUTS, VERSION, Identity, Result, sha
from app.results import assimilate
from app.storage import Artifacts


class Queue:
    def __init__(self, root):
        self.root = root
        self.jobs = []

    def submit(self, name, task, slot):
        task.validate_inputs(slot)
        self.jobs.append((name, task))

    def deliver(self, s, store, index=0, suffix="_0", **changes):
        name, task = self.jobs[index]
        weights = self.root / "update.safetensors"
        save_file({"x": torch.tensor([1.0])}, weights)
        metrics = {"train_loss": 0.5, "lr": 0.0001}
        for prefix in ("train_", "train_image_", "val_", "val_image_"):
            metrics[prefix + "confusion_matrix"] = "2|2,0,0,2"
        result = Result(
            **task.model_dump(include=set(Identity.model_fields)),
            architecture=ARCH,
            worker_version=VERSION,
            update_sha256=sha(weights),
            num_images=4,
            num_patches=4,
            train_loss=0.5,
            lr=0.0001,
            duration_seconds=1,
            metrics=metrics,
            log=[],
        ).model_copy(update=changes)
        (self.root / "result.json").write_text(result.model_dump_json())
        return assimilate(s, store, name, name + suffix, self.root)


@pytest.fixture
def setup(tmp_path, monkeypatch, request):
    cfg = load()
    recipe = cfg.recipe.override(SMALL).override(
        {
            "federated": {
                "min_success_clients": 1,
                "max_attempts": 2,
                "attempt_timeout": 60,
                "timeout": 600,
                "auto_advance": False,
                "accept_late_results": getattr(request, "param", False),
            }
        }
    )
    db = sessionmaker(create_engine("sqlite://"), expire_on_commit=False)
    Base.metadata.create_all(db.kw["bind"])
    store = Artifacts(cfg.storage.model_copy(update={"driver": "local", "root": tmp_path / "s3"}))
    monkeypatch.setattr("app.experiments.build_model", lambda *a, **kw: FakeModel())
    monkeypatch.setattr("app.coordinator.evaluate_global", lambda *a: {"test_loss": 0.5})
    source = tmp_path / "dataset.zip"
    synthetic(source)
    with db.begin() as s:
        data = upload_dataset(s, store, source, "stripes", recipe)
        eid = configure(s, data.id, "test", {}).id
        initialize(s, store, eid)
        assert start(s, eid).id == start(s, eid).id
    queue = Queue(tmp_path)
    runner = Orchestrator(db, store, queue)
    runner.tick(eid)
    runner.tick(eid)
    return db, store, queue, runner, eid


class FakeModel:
    def state_dict(self):
        return {"x": torch.tensor([0.0])}


def test_quorum_duplicates_late_snapshot(setup):
    db, store, queue, runner, eid = setup
    with db.begin() as s:
        first = queue.deliver(s, store)
        assert first.accepted and first.id == queue.deliver(s, store).id
        assert not queue.deliver(s, store, suffix="_1").accepted
        configure(s, 1, "new", {"train": {"local_epochs": 3}}, eid)
    assert runner.tick(eid)
    assert not runner.tick(eid)
    with db.begin() as s:
        assert s.get(Experiment, eid).status == "paused"
        assert not queue.deliver(s, store, 1).accepted
        assert s.query(ClientUpdate).filter_by(accepted=True).count() == 1
        assert s.query(MetricHistory).one().metrics_json["val_f1"] == 1
        assert start(s, eid, 1).config_json["train"]["local_epochs"] == 1
        assert start(s, eid, 2).config_json["train"]["local_epochs"] == 3
        assert stop(s, eid).status == "stopped"


@pytest.mark.parametrize("key", ["config_sha256", "base_model_sha256", "partition_sha256"])
def test_reject_stale(setup, key):
    db, store, queue, runner, eid = setup
    with db.begin() as s:
        result = queue.deliver(s, store, **{key: "0" * 64})
        assert not result.accepted and key in result.reason
    assert runner.tick(eid)
    assert queue.jobs[-1][1].attempt_id == 2


def test_timeout_retry(setup):
    db, store, queue, runner, eid = setup
    with db.begin() as s:
        s.get(BOINCJob, 1).submitted_at = datetime.now(UTC) - timedelta(seconds=61)
    assert runner.tick(eid)
    with db.begin() as s:
        assert s.get(BOINCJob, 1).status == "timeout"
        assert not queue.deliver(s, store).accepted
        s.get(FLRound, 1).started_at = datetime.now(UTC) - timedelta(seconds=601)
    assert runner.tick(eid)
    with db() as s:
        assert s.get(Experiment, eid).status == "failed"
        assert s.query(MetricHistory).count() == 0


@pytest.mark.parametrize("setup", [True], indirect=True)
def test_late_attempt_only_while_open(setup):
    db, store, queue, runner, eid = setup
    with db.begin() as s:
        s.get(BOINCJob, 1).submitted_at = datetime.now(UTC) - timedelta(seconds=61)
    assert runner.tick(eid)
    with db.begin() as s:
        assert queue.deliver(s, store).accepted
        assert not queue.deliver(s, store, 2).accepted
    assert runner.tick(eid)
    with db.begin() as s:
        assert not queue.deliver(s, store, 1).accepted
        assert s.query(ClientUpdate).filter_by(accepted=True).count() == 1


def test_corrupted_delivery_is_quarantined(setup, tmp_path):
    db, store, queue, runner, eid = setup
    root = tmp_path / "incoming"
    with db() as s:
        queue.deliver(s, store)
    name, _ = queue.jobs[0]
    publish(
        root,
        [
            name,
            "32",
            str(tmp_path / OUTPUTS[0]),
            OUTPUTS[0],
            str(tmp_path / OUTPUTS[1]),
            OUTPUTS[1],
        ],
    )
    delivery = next(root.glob("*.ready"))
    (delivery / OUTPUTS[1]).write_bytes(b"partial")
    ResultAssimilator(db, store, root).drain()
    assert len(list(root.glob("*.rejected"))) == 1
    with db() as s:
        assert s.query(ClientUpdate).count() == 0
        assert s.get(BOINCJob, 1).status == "failed"
    assert runner.tick(eid)
    assert queue.jobs[-1][1].attempt_id == 2


def test_boinc_dry_run_and_cli(setup, tmp_path, monkeypatch):
    db, _store, queue, runner, eid = setup
    cfg = load().boinc.model_copy(update={"results_dir": tmp_path, "project_dir": tmp_path})
    name, task = queue.jobs[0]
    with db.begin() as s:
        s.get(BOINCJob, 1).status = "pending"
    runner.executor = CreateWork(cfg, dry_run=True)
    assert runner.tick(eid)
    slot = tmp_path / "dry-run" / name
    task.validate_inputs(slot)
    commands = json.loads((slot / "argv.json").read_text())
    assert len(commands) == 4 and commands[-1][-3:] == [f"{name}_{f}" for f in INPUTS]
    assert commands[-1][0] == "bin/create_work"
    assert commands[-1][commands[-1].index("--app_version_num") + 1] == "100"
    assert commands[-1][commands[-1].index("--command_line") + 1] == "--config job.toml"
    for template, names in [(cfg.input_template, INPUTS), (cfg.output_template, OUTPUTS)]:
        xml = ElementTree.parse(Path("app/boinc") / template)
        assert tuple(node.text for node in xml.findall(".//open_name")) == names
        assert xml.find(".//command_line") is None
        assert all(ref.find("copy_file") is not None for ref in xml.findall(".//file_ref"))
    version = ElementTree.parse("docker/worker/version.xml")
    assert version.find("./file[logical_name='job.toml']/copy_file") is not None
    calls = []

    def invoke(args, **kwargs):
        assert not kwargs.get("shell") and kwargs["timeout"] == cfg.command_timeout
        calls.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", invoke)
    for filename in INPUTS:
        (slot / f"{name}_{filename}").unlink()
    CreateWork(cfg).submit(name, task, slot)
    assert calls == commands


@pytest.mark.parametrize("timed_out", ["bin/stage_file", "bin/create_work"])
def test_boinc_submission_timeout(setup, tmp_path, monkeypatch, timed_out):
    db, store, queue, runner, eid = setup
    with db.begin() as s:
        s.get(BOINCJob, 1).status = "pending"

    def invoke(args, **kwargs):
        if args[0] == timed_out:
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", invoke)
    runner.executor = CreateWork(load().boinc.model_copy(update={"project_dir": tmp_path}))
    assert runner.tick(eid)
    with db.begin() as s:
        if timed_out == "bin/stage_file":
            assert s.get(BOINCJob, 1).status == "failed"
        else:
            assert s.get(BOINCJob, 1).status == "submitted"
            assert queue.deliver(s, store).accepted


def test_boinc_assimilator_and_replay(setup, tmp_path):
    db, store, queue, runner, eid = setup
    root = tmp_path / "incoming"
    with db() as s:
        queue.deliver(s, store)  # generate files, roll back insert
    name, _ = queue.jobs[0]
    args = [
        name,
        "123",
        str(tmp_path / OUTPUTS[1]),
        OUTPUTS[1],
        str(tmp_path / OUTPUTS[0]),
        OUTPUTS[0],
    ]
    assimilator = ResultAssimilator(db, store, root)
    for _ in range(2):
        publish(root, args)
        assimilator.drain()
    publish(root, ["--error", "8", queue.jobs[1][0], "42", "0"])
    assimilator.drain()
    with db() as s:
        assert s.query(ClientUpdate).one().accepted
        assert s.get(BOINCJob, 2).status == "failed"
    assert runner.tick(eid)


@mock_aws
def test_minio_roundtrip_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIO_ACCESS_KEY", "mock")
    monkeypatch.setenv("MINIO_SECRET_KEY", "mock")
    store = Artifacts(
        load().storage.model_copy(
            update={
                "driver": "minio",
                "endpoint": "https://s3.amazonaws.com",
            }
        )
    )
    store.initialize()
    source = tmp_path / "model.safetensors"
    save_file(FakeModel().state_dict(), source)
    key = store.put("models/1", source)
    dest = tmp_path / "copy"
    assert sha(store.fetch(key, dest)) == sha(source)
    store.s3.put_object(Bucket=store.config.bucket, Key=key, Body=b"broken")
    with pytest.raises(ValueError, match="SHA256"):
        store.fetch(key, dest)
    assert sha(dest) == sha(source)


def test_two_rounds_real_fastvit(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    eid = run(tmp_path)
    with sessionmaker(create_engine(f"sqlite:///{tmp_path}/demo.db"))() as s:
        rounds = list(s.scalars(select(FLRound).order_by(FLRound.round_number)))
        assert len(rounds) == 2 and all(r.status == "completed" for r in rounds)
        assert s.query(ClientUpdate).filter_by(accepted=True).count() == 4
        assert s.query(ModelCheckpoint).filter_by(checkpoint_type="swa").count() == 2
        second = s.get(ModelCheckpoint, rounds[1].base_checkpoint_id)
        assert second.round_number == 1 and second.checkpoint_type == "global"
        assert second.sha256 != s.get(ModelCheckpoint, rounds[0].base_checkpoint_id).sha256
        history = s.query(MetricHistory).filter_by(experiment_id=eid).all()
        assert len(history) == 2 and all("swa_test_f1" in row.metrics_json for row in history)
