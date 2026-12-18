from __future__ import annotations

import logging
import math
from collections.abc import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets.texture_patch_dataset import TexturePatchDataset
from src.models import build_model

from .fedavg import validate_state
from .losses import compute_class_weights
from .metrics import AverageMeter, evaluate

logger = logging.getLogger(__name__)
Datasets = tuple[TexturePatchDataset, TexturePatchDataset, TexturePatchDataset]

_REPORTED_METRICS = {
    "loss",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "image_accuracy",
    "image_precision",
    "image_recall",
    "image_f1",
    "confusion_matrix",
    "image_confusion_matrix",
    "lr",
}


def _prefixed_metrics(
    metrics: dict[str, float | str],
    prefix: str,
) -> dict[str, float | str]:
    prefixed: dict[str, float | str] = {}
    for key, value in metrics.items():
        if key not in _REPORTED_METRICS:
            continue
        prefixed[f"{prefix}{key}"] = (
            str(value) if key.endswith("confusion_matrix") else float(value)
        )
    return prefixed


def make_loader(dataset: TexturePatchDataset, cfg: dict, *, shuffle: bool = False) -> DataLoader:
    # Re-fork each epoch so workers pick up set_epoch() resampling.
    return DataLoader(
        dataset,
        shuffle=shuffle,
        drop_last=False,
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


class Trainer:
    """Single-round training and evaluation, independent of the transport."""

    def __init__(
        self,
        model: nn.Module,
        cfg: dict,
        datasets: Datasets,
        class_counts: dict[int, int],
        device: str,
        progress: Callable[[float], None] | None = None,
    ) -> None:
        train = cfg["train"]
        self.progress = progress
        self.tta = cfg.get("evaluation", {}).get("tta", False)
        self.initial_lr = train["lr"]
        self.min_lr = train.get("min_lr", 1e-6)
        self.total_rounds = cfg["federated"]["rounds"]
        self.max_grad_norm = train.get("max_grad_norm", 1.0)
        self.current_lr = self.initial_lr
        self.device = device
        self.model = model.to(device)
        self.local_epochs = train["local_epochs"]
        self.num_classes = cfg["model"]["num_classes"]
        self.aggregation = train.get("aggregation", "average_probability")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.initial_lr,
            weight_decay=train["weight_decay"],
        )
        weights = None
        if train.get("weighted_loss", True):
            weights = compute_class_weights(
                class_counts,
                self.num_classes,
                power=train.get("class_weight_power", 0.5),
                device=device,
            )
        self.criterion = nn.CrossEntropyLoss(
            weight=weights, label_smoothing=train.get("label_smoothing", 0.0)
        )
        self.eval_criterion = nn.CrossEntropyLoss()
        self.train_dataset, val_dataset, _ = datasets
        self.train_loader = make_loader(self.train_dataset, cfg, shuffle=True)
        # Sequential pass over the same dataset for train-split evaluation:
        # patches of one image are visited together, so the per-image LRU
        # cache is hit instead of re-decoding the JPEG for every patch.
        self.train_eval_loader = make_loader(self.train_dataset, cfg)
        self.val_loader = make_loader(val_dataset, cfg)

    def train_one_epoch(self, epoch: int) -> float:
        if hasattr(self.train_dataset, "set_epoch"):
            self.train_dataset.set_epoch(epoch)

        self.model.train()
        loss_meter = AverageMeter()

        for step, batch in enumerate(self.train_loader, 1):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            if self.max_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()

            loss_meter.update(loss.item(), images.size(0))
            if self.progress is not None:
                fraction = step / len(self.train_loader)
                self.progress((epoch % self.local_epochs + fraction) / (self.local_epochs + 2))

        return loss_meter.avg

    def _run_evaluation(self, dataloader, tta: bool | None = None):
        return evaluate(
            self.model,
            dataloader,
            self.eval_criterion,
            self.device,
            num_classes=self.num_classes,
            aggregation=self.aggregation,
            tta=self.tta if tta is None else tta,
        )

    def _evaluate_train(self):
        dataset = self.train_dataset
        restored_fraction = None
        restored_transform = getattr(dataset, "transform", None)
        restored_jitter = getattr(dataset, "grid_jitter", False)

        if hasattr(dataset, "epoch_fraction") and dataset.epoch_fraction < 1.0:
            restored_fraction = dataset.epoch_fraction
            dataset.epoch_fraction = 1.0
            dataset.set_epoch(0)

        if hasattr(dataset, "transform"):
            dataset.transform = None
        if hasattr(dataset, "grid_jitter"):
            dataset.grid_jitter = False

        try:
            metrics = self._run_evaluation(self.train_eval_loader, tta=False)
        finally:
            if hasattr(dataset, "transform"):
                dataset.transform = restored_transform
            if hasattr(dataset, "grid_jitter"):
                dataset.grid_jitter = restored_jitter
            if restored_fraction is not None:
                dataset.epoch_fraction = restored_fraction
                dataset.set_epoch(0)

        return metrics

    def fit(self, server_round: int) -> dict[str, float | str]:
        self.optimizer.state.clear()
        if self.total_rounds > 1:
            progress = (server_round - 1) / (self.total_rounds - 1)
            progress = min(1.0, max(0.0, progress))
            self.current_lr = self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * (
                1 + math.cos(math.pi * progress)
            )
            for g in self.optimizer.param_groups:
                g["lr"] = self.current_lr
            logger.info("Round %s learning rate set to %.6g", server_round, self.current_lr)

        logger.info("Starting local training for round %s", server_round)

        train_loss = 0.0
        for epoch in range(self.local_epochs):
            global_epoch = (server_round - 1) * self.local_epochs + epoch
            train_loss = self.train_one_epoch(global_epoch)
            logger.info(
                "Round %s local epoch %s/%s (global_epoch %s): train_loss=%.6f",
                server_round,
                epoch + 1,
                self.local_epochs,
                global_epoch,
                train_loss,
            )

        # Test metrics are reported from evaluate(), which Flower
        # calls every round anyway; no need to compute them twice.
        train_metrics = self._evaluate_train()
        if self.progress is not None:
            self.progress((self.local_epochs + 1) / (self.local_epochs + 2))
        val_metrics = self._run_evaluation(self.val_loader)

        train_prefixed = _prefixed_metrics(train_metrics, "train_")
        train_prefixed.pop("train_loss", None)

        fit_metrics = {
            "train_loss": float(train_loss),
            "lr": float(self.current_lr),
            **train_prefixed,
            **_prefixed_metrics(val_metrics, "val_"),
        }
        logger.info(
            "Round %s local fit metrics: %s",
            server_round,
            fit_metrics,
        )

        if self.progress is not None:
            self.progress(1.0)
        return fit_metrics


def train_local_round(
    state: dict[str, torch.Tensor],
    cfg: dict,
    datasets: Datasets,
    class_counts: dict[int, int],
    round_number: int,
    device: str,
    progress: Callable[[float], None] | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Fit from a global checkpoint; class_counts covers the full training split."""
    # Reconstructing a model should not shift the sampler or augmentation RNG.
    with torch.random.fork_rng(devices=[]):
        model = build_model(cfg)
    validate_state(model.state_dict(), state)
    model.load_state_dict(state, strict=True)
    trainer = Trainer(model, cfg, datasets, class_counts, device, progress)
    metrics = trainer.fit(round_number)
    return {key: value.cpu() for key, value in model.state_dict().items()}, metrics
