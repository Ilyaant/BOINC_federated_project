from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from sqlalchemy import select
from sqlalchemy.orm import Session
from torch.utils.data import DataLoader

from app.config import Recipe
from app.db.models import (
    BOINCJob,
    ClientPartition,
    ClientUpdate,
    Dataset,
    Experiment,
    FLRound,
    MetricHistory,
    ModelCheckpoint,
)
from app.experiments import build_model, get, save_checkpoint
from app.protocol import Result
from app.results import inputs, validate_report
from app.storage import Artifacts
from src.datasets.pipeline import prepare
from src.datasets.texture_patch_dataset import TexturePatchDataset
from src.trainer.fedavg import aggregate_metrics, fedavg
from src.trainer.metrics import evaluate
from src.transforms import patch_kwargs_from_config


def evaluate_global(
    s: Session,
    store: Artifacts,
    exp: Experiment,
    cfg: Recipe,
    root: Path,
    weights: dict,
    swa: dict | None,
) -> dict:
    """Replay Flower evaluate on each test partition; SWA uses full splits."""
    model = build_model(cfg)
    model.load_state_dict(weights, strict=True)
    config = cfg.model_dump(mode="json")
    classes = get(s, Dataset, exp.dataset_id).classes

    def score(samples: list) -> dict:
        data = TexturePatchDataset(samples, **patch_kwargs_from_config(config))
        loader = DataLoader(data, batch_size=cfg.train.batch_size)
        return evaluate(
            model,
            loader,
            torch.nn.CrossEntropyLoss(),
            "cpu",
            cfg.model.num_classes,
            cfg.train.aggregation,
            cfg.evaluation.tta,
        )

    combined = {"val": [], "test": []}
    test = []
    parts = (
        select(ClientPartition)
        .filter_by(dataset_id=exp.dataset_id)
        .order_by(ClientPartition.logical_client_id)
    )
    for part in s.scalars(parts):
        archive = store.fetch(part.archive_object, root / "eval.zip", part.archive_sha256)
        samples = prepare(
            archive,
            root,
            config,
            part.logical_client_id,
            classes,
            splits=("val", "test") if swa is not None else ("test",),
        )
        if samples["test"]:
            test.append((len(samples["test"]), score(samples["test"])))
        for split, items in samples.items():
            combined[split].extend(items)
    metrics = {f"test_{key}": val for key, val in aggregate_metrics(test).items()}
    if swa is not None:
        model.load_state_dict(swa, strict=True)
        for split, items in combined.items():
            if items:
                metrics.update(
                    {
                        f"swa_{split}_{k}": v
                        for k, v in score(items).items()
                        if not k.endswith("confusion_matrix")
                    }
                )
    return metrics


def aggregate(
    s: Session, store: Artifacts, exp: Experiment, rnd: FLRound, updates: list[ClientUpdate]
) -> None:
    cfg = Recipe.model_validate(rnd.config_json)
    cp = get(s, ModelCheckpoint, rnd.base_checkpoint_id)
    if (
        cp.id != exp.current_model_checkpoint_id
        or len(updates) < rnd.min_success_clients
        or len({u.logical_client_id for u in updates}) != len(updates)
    ):
        raise ValueError("Stale round, duplicate, or insufficient updates")
    number = rnd.round_number
    fit = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = load_file(store.fetch(cp.object_key, root / "base.safetensors", cp.sha256))

        def validated() -> Iterator[tuple[int, dict]]:
            for u in updates:
                job = get(s, BOINCJob, u.job_id)
                task, _, part = inputs(s, exp, rnd, job)
                report_path = store.fetch(u.result_object_key, root / "result.json")
                report = Result.model_validate_json(report_path.read_bytes())
                validate_report(report, task, part)
                if (
                    not u.accepted
                    or u.fl_round_id != rnd.id
                    or u.checkpoint_sha256 != cp.sha256
                    or u.num_images != report.num_images
                    or u.num_patches != report.num_patches
                ):
                    raise ValueError("Inconsistent client update")
                path = store.fetch(
                    u.update_object_key, root / "update.safetensors", report.update_sha256
                )
                fit.append((u.num_images, report.metrics))
                weight = {"num_images": u.num_images, "num_patches": u.num_patches, "uniform": 1}[
                    cfg.federated.aggregation_weight
                ]
                yield weight, load_file(path)

        weights = fedavg(base, validated())
        metrics = aggregate_metrics(fit)
        path = root / "global.safetensors"
        save_file(weights, path)
        latest = save_checkpoint(s, store, exp, number, "global", path, rnd.config_hash)
        if exp.best_score is None or metrics["val_f1"] > exp.best_score:
            save_checkpoint(s, store, exp, number, "best", path, rnd.config_hash)
            exp.best_score = metrics["val_f1"]
        swa = None
        if cfg.evaluation.swa_window:
            history = (
                select(ModelCheckpoint)
                .filter_by(experiment_id=exp.id, checkpoint_type="global")
                .order_by(ModelCheckpoint.round_number.desc())
                .limit(cfg.evaluation.swa_window)
            )
            swa = fedavg(
                base,
                (
                    (1, load_file(store.fetch(item.object_key, path, item.sha256)))
                    for item in s.scalars(history)
                ),
            )
            save_file(swa, path)
            save_checkpoint(s, store, exp, number, "swa", path, rnd.config_hash)
            if number % cfg.evaluation.swa_eval_every and number < cfg.federated.rounds:
                swa = None
        metrics.update(evaluate_global(s, store, exp, cfg, root, weights, swa))
        metrics["clients"] = len(updates)
        key = store.json(f"metrics/{exp.id}/{number}", metrics)
        s.add(
            MetricHistory(
                experiment_id=exp.id, round_number=number, metrics_json=metrics, object_key=key
            )
        )
        exp.current_model_checkpoint_id = latest.id
