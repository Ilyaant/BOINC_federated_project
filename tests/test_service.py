"""API -> persisted job -> worker subprocess -> S3 -> coordinator -> API."""

import hashlib
import json
import os

import torch
from fastapi.testclient import TestClient
from moto import mock_aws

from app.api import create_app
from app.config import load
from app.db.models import Base
from app.demo import SMALL, synthetic
from app.executors import LocalExecutor
from app.experiments import sessions
from app.orchestrator import Orchestrator
from app.storage import Artifacts


@mock_aws
def test_service(tmp_path, monkeypatch):
    # A pre-migrated disposable PostgreSQL database can replace SQLite.
    postgres = os.getenv("TEST_POSTGRES_URL")
    monkeypatch.setenv("DATABASE_URL", postgres or f"sqlite:///{tmp_path}/db")
    monkeypatch.setenv("MINIO_ACCESS_KEY", "mock")
    monkeypatch.setenv("MINIO_SECRET_KEY", "mock")
    monkeypatch.setenv("STORAGE_DRIVER", "minio")
    monkeypatch.setenv("STORAGE_ENDPOINT", "https://s3.amazonaws.com")
    monkeypatch.setenv("API_TOKEN", "testclient")
    torch.set_num_threads(2)
    cfg = load()
    store = Artifacts(cfg.storage)
    store.initialize()
    db = sessions(cfg)
    if not postgres:
        Base.metadata.create_all(db.kw["bind"])
    archive = tmp_path / "classes.zip"
    synthetic(archive)
    with TestClient(create_app(), headers={"Authorization": "Bearer testclient"}) as api:
        uploaded = api.post(
            "/datasets",
            data={"config": json.dumps(SMALL), "name": "stripes"},
            files={"file": ("source.zip", archive.read_bytes())},
        )
        assert uploaded.status_code == 201, uploaded.text
        response = api.post(
            "/experiments",
            json={
                "dataset_id": uploaded.json()["id"],
                "name": "Service",
                "config": {"federated": {"rounds": 1, "min_success_clients": 1}},
            },
        )
        assert response.status_code == 201, response.text
        eid = response.json()["id"]
        url = f"/experiments/{eid}"
        assert api.post(url + "/initialize").is_success
        assert api.put(url + "/rounds/1").is_success
        runner = Orchestrator(db, store, LocalExecutor())
        assert runner.tick(eid)
        assert runner.tick(eid)
        assert api.get(url).json()["status"] == "completed", api.get(url + "/jobs").text
        assert api.get(url + "/history").json()[0]["metrics_json"]["clients"] == 1
        checkpoints = api.get(url + "/checkpoints").json()
        model = next(item for item in checkpoints if item["checkpoint_type"] == "global")
        downloaded = api.get(f"/checkpoints/{model['id']}/download")
        assert hashlib.sha256(downloaded.content).hexdigest() == model["sha256"]
