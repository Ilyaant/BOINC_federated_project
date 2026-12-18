"""Reproducible, offline, two-round FastViT experiment."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from sqlalchemy import select

from app.config import load
from app.db.models import Base, Experiment, MetricHistory
from app.executors import LocalExecutor
from app.experiments import configure, initialize, sessions, start, upload_dataset
from app.orchestrator import Orchestrator
from app.protocol import configure_logging, encode
from app.storage import Artifacts

SMALL = {
    "model": {"num_classes": 2, "pretrained": False},
    "train": {"num_workers": 0, "batch_size": 4, "local_epochs": 1},
    "federated": {"num_clients": 2, "rounds": 2},
    "evaluation": {"tta": False, "swa_window": 2},
}


def synthetic(path: Path) -> None:
    rng = np.random.default_rng(42)
    y, x = np.indices((224, 224))
    with ZipFile(path, "w") as z:
        for label, axis in enumerate((x, y)):
            for i in range(7):
                pixels = 128 + 12 * np.sin((axis + i) / 3) + rng.normal(0, 2, axis.shape)
                buf = BytesIO()
                Image.fromarray(pixels.astype("uint8")).save(buf, "PNG")
                z.writestr(f"class{label}/capture{i}.png", buf.getvalue())


def run(root: Path) -> int:
    root.mkdir(parents=True, exist_ok=True)
    cfg = load()
    cfg = cfg.model_copy(
        update={
            "storage": cfg.storage.model_copy(update={"driver": "local", "root": root / "objects"}),
            "database": cfg.database.model_copy(update={"local_path": root / "demo.db"}),
        }
    )
    torch.set_num_threads(cfg.recipe.worker.threads)
    store = Artifacts(cfg.storage)
    store.initialize()
    db = sessions(cfg, offline=True)
    Base.metadata.create_all(db.kw["bind"])
    source = root / "images.zip"
    synthetic(source)
    with db.begin() as s:
        data = upload_dataset(s, store, source, "stripes", cfg.recipe.override(SMALL))
        eid = configure(s, data.id, "CPU smoke", {}).id
        initialize(s, store, eid)
        start(s, eid)
    runner = Orchestrator(db, store, LocalExecutor())
    while runner.tick(eid):
        pass
    with db() as s:
        exp = s.get(Experiment, eid)
        if exp.status != "completed":
            raise RuntimeError(f"Experiment {eid}: {exp.status}")
        history = s.scalars(
            select(MetricHistory).filter_by(experiment_id=eid).order_by(MetricHistory.round_number)
        )
        for row in history:
            print(
                encode({"experiment": eid, "round": row.round_number, **row.metrics_json}).decode()
            )
    return eid


if __name__ == "__main__":
    configure_logging("INFO")
    run(Path(".runtime/demo"))
