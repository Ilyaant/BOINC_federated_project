from __future__ import annotations

import logging
from pathlib import Path

import flwr as fl
import numpy as np
import torch

from src.models import build_model

from .fedavg import validate_state
from .local import Datasets, _prefixed_metrics, make_loader, train_local_round
from .metrics import evaluate

logger = logging.getLogger(__name__)


def _create_client_logger(
    client_id: int | None,
    log_dir: str | Path | None,
) -> logging.Logger:
    if client_id is None or log_dir is None:
        return logger

    client_logger = logging.getLogger(f"{__name__}.client_{client_id}")
    client_logger.setLevel(logging.INFO)
    client_logger.propagate = False

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = (log_dir / f"client_{client_id}.log").resolve()

    if not any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename).resolve() == log_path
        for handler in client_logger.handlers
    ):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        client_logger.addHandler(handler)

    return client_logger


class FlowerClient(fl.client.NumPyClient):
    """Adapter between Flower's ordered arrays and the shared local round."""

    def __init__(
        self,
        cfg: dict,
        datasets: Datasets,
        class_counts: dict[int, int],
        device: str,
        client_id: int | None = None,
        log_dir: str | Path | None = None,
    ) -> None:
        self.logger = _create_client_logger(client_id, log_dir)
        self.cfg = cfg
        self.datasets = datasets
        self.train_dataset, self.val_dataset, self.test_dataset = datasets
        self.class_counts = class_counts
        self.device = device
        self.model: torch.nn.Module | None = None

    def get_parameters(self, config=None):
        if self.model is None:
            # Only the initial client needs the configured pretrained weights.
            self.model = build_model(self.cfg, pretrained=self.cfg["model"]["pretrained"])
        return [value.cpu().numpy() for value in self.model.state_dict().values()]

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        if self.model is None:
            with torch.random.fork_rng(devices=[]):
                self.model = build_model(self.cfg)
        state = {
            key: torch.from_numpy(value)
            for key, value in zip(self.model.state_dict(), parameters, strict=True)
        }
        validate_state(self.model.state_dict(), state)
        self.model.load_state_dict(state, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        try:
            server_round = int(config.get("server_round", 1))
        except (ValueError, TypeError):
            server_round = 1
        state, metrics = train_local_round(
            self.model.state_dict(),
            self.cfg,
            self.datasets,
            self.class_counts,
            server_round,
            self.device,
        )
        self.model.load_state_dict(state, strict=True)
        self.logger.info("Round %s local fit metrics: %s", server_round, metrics)
        return self.get_parameters(), self.train_dataset.num_images, metrics

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        server_round = config.get("server_round", "unknown")
        train = self.cfg["train"]
        test_metrics = evaluate(
            self.model.to(self.device),
            make_loader(self.test_dataset, self.cfg),
            torch.nn.CrossEntropyLoss(),
            self.device,
            num_classes=self.cfg["model"]["num_classes"],
            aggregation=train.get("aggregation", "average_probability"),
            tta=self.cfg.get("evaluation", {}).get("tta", False),
        )
        self.model.cpu()

        test_prefixed = _prefixed_metrics(test_metrics, "test_")
        test_prefixed.pop("test_loss", None)
        self.logger.info(
            "Round %s local test metrics: loss=%.6f metrics=%s",
            server_round,
            test_metrics["loss"],
            test_prefixed,
        )

        return (
            float(test_metrics["loss"]),
            self.test_dataset.num_images,
            test_prefixed,
        )
