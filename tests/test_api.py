import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api import create_app
from app.config import load
from app.db.models import Base, ClientUpdate, MetricHistory, ModelCheckpoint
from app.demo import SMALL, synthetic
from app.experiments import sessions


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[sessionmaker[Session]]:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("CONFIG", "configs/default.yaml")
    monkeypatch.setenv("DATABASE_LOCAL_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("STORAGE_DRIVER", "local")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "objects"))
    monkeypatch.setenv("API_TOKEN", "test-only")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    factory = sessions(load())
    Base.metadata.create_all(factory.kw["bind"])
    yield factory
    factory.kw["bind"].dispose()


@pytest.fixture
def client(db: sessionmaker[Session]) -> Iterator[TestClient]:
    with TestClient(create_app(), headers={"Authorization": "Bearer test-only"}) as http:
        yield http


def test_auth(db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app(), client=("127.0.0.1", 9000)) as local:
        response = local.post("/datasets")
        assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
        assert (
            local.get("/experiments", headers={"Authorization": "Bearer wrong"}).status_code == 401
        )
    monkeypatch.delenv("API_TOKEN")
    app = create_app()
    with TestClient(app, client=("127.0.0.1", 9000)) as local:
        assert local.get("/experiments").json() == []
    with TestClient(app, client=("192.0.2.1", 9000)) as remote:
        assert remote.get("/experiments", headers={"Host": "localhost"}).status_code == 403


def test_validation(client: TestClient) -> None:
    for config in ("{", "[]", '{"model":{"num_classes":1}}', "{}"):
        response = client.post(
            "/datasets", data={"name": "bad", "config": config}, files={"file": ("x.zip", b"bad")}
        )
        assert response.status_code == 422
    assert client.get("/datasets/1").status_code == 404
    assert client.post("/experiments", json={"name": "missing", "dataset_id": 1}).status_code == 404
    assert client.get("/experiments/1/jobs").status_code == 404
    assert client.get("/checkpoints/1/download").status_code == 404


def test_control_plane(client: TestClient, db: sessionmaker[Session], tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    synthetic(archive)
    with archive.open("rb") as source:
        response = client.post(
            "/datasets", files={"file": source}, data={"name": "demo", "config": json.dumps(SMALL)}
        )
    assert response.status_code == 201
    did = response.json()["id"]
    assert client.get(f"/datasets/{did}").json()["classes"] == ["class0", "class1"]

    body = {"dataset_id": did, "name": "model"}
    draft = client.post("/experiments", json=body)
    assert draft.status_code == 201 and draft.json()["status"] == "draft"
    source_url = f"/experiments/{draft.json()['id']}"
    # Real FastViT initialization with SMALL (pretrained=False), then re-use its weights.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        initial = client.post(f"{source_url}/initialize").json()
        download = client.get(f"/checkpoints/{initial['id']}/download")
        assert download.status_code == 200
        assert hashlib.sha256(download.content).hexdigest() == initial["sha256"]
        eid = client.post("/experiments", json={**body, "name": "run"}).json()["id"]
        url = f"/experiments/{eid}"
        assert client.put(f"{url}/rounds/1").status_code == 409
        upload = f"{url}/initial-checkpoint"
        assert client.put(upload, files={"file": ("bad.safetensors", b"bad")}).status_code == 422
        assert client.get(url).json()["status"] == "draft"
        files = {"file": ("weights.safetensors", download.content)}
        cp = client.put(upload, files=files).json()
        assert cp["sha256"] == initial["sha256"]
        assert client.put(upload, files=files).json() == cp
    finally:
        torch.set_num_threads(previous_threads)
    assert client.get(f"{url}/checkpoints").json() == [cp]
    assert client.get(url).json()["status"] == "ready"
    assert client.put(f"{url}/rounds/0").status_code == 422
    assert client.put(f"{url}/rounds/2").status_code == 409
    rnd = client.put(f"{url}/rounds/1").json()
    assert rnd["base_checkpoint_id"] == cp["id"]
    assert client.put(f"{url}/rounds/1").json() == rnd
    assert client.get(f"{url}/rounds").json() == [rnd]
    assert client.get(f"{url}/rounds/2").status_code == 404
    jobs = client.get(f"{url}/jobs?round_number=1").json()
    assert len(jobs) == 2 and {job["status"] for job in jobs} == {"pending"}
    assert client.get(f"{source_url}/jobs").json() == []

    config = f"{url}/config"
    assert client.patch(config, json={"federated": {"num_clients": 3}}).status_code == 409
    assert client.patch(config, json={"train": {"local_epochs": -1}}).status_code == 422
    patch = client.patch(config, json={"train": {"local_epochs": 3}})
    assert patch.json()["config_json"]["train"]["local_epochs"] == 3
    assert client.get(f"{url}/rounds/1").json() == rnd
    assert rnd["config_json"]["train"]["local_epochs"] == 1

    # The API reads records written by the daemon; no executor runs in the HTTP process.
    with db.begin() as s:
        s.add(
            ClientUpdate(
                fl_round_id=rnd["id"],
                logical_client_id=jobs[0]["logical_client_id"],
                job_id=jobs[0]["id"],
                result_name="report",
                result_object_key="report.json",
                checkpoint_sha256=cp["sha256"],
                accepted=False,
                reason="late",
            )
        )
        s.add(
            MetricHistory(
                experiment_id=eid,
                round_number=1,
                metrics_json={"val_f1": 0.8},
                object_key="val.json",
            )
        )
    assert client.get(f"{url}/results?round_number=1").json()[0]["reason"] == "late"
    assert client.get(f"{url}/results?round_number=2").json() == []
    assert client.get(f"{url}/history").json()[0]["metrics_json"]["val_f1"] == 0.8
    assert client.get(f"{source_url}/history").json() == []
    assert client.get(f"{source_url}/results").json() == []
    assert client.post(f"{url}/stop").json()["status"] == "stopped"
    assert client.post(f"{url}/stop").json()["status"] == "stopped"
    assert {j["status"] for j in client.get(f"{url}/jobs").json()} == {"cancelled"}
    assert client.put(f"{url}/rounds/1").json()["status"] == "stopped"
    assert client.put(f"{url}/rounds/2").status_code == 409
    with db() as s:
        key = s.get(ModelCheckpoint, cp["id"]).object_key
    (tmp_path / "objects" / key).write_bytes(b"corrupt")
    assert client.get(f"/checkpoints/{cp['id']}/download").status_code == 502
