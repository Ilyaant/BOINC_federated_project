from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from pathlib import Path

import flwr as fl
import numpy as np
from flwr.common import (
    Metrics,
    NDArrays,
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

from .fedavg import aggregate_metrics
from .history import LiveHistoryWriter, save_global_model

logger = logging.getLogger(__name__)


def weighted_average(metrics: list[tuple[int, Metrics]]) -> Metrics:
    """Backward-compatible alias for the project metric aggregator."""
    return aggregate_metrics(metrics)


def average_ndarrays(snapshots: list[NDArrays]) -> NDArrays:
    """Element-wise mean of several parameter lists, keeping each
    layer's dtype (integer buffers such as num_batches_tracked included)."""
    if not snapshots:
        raise ValueError("Nothing to average")
    averaged: NDArrays = []
    for layers in zip(*snapshots, strict=True):
        stacked = np.stack([np.asarray(layer, dtype=np.float64) for layer in layers])
        averaged.append(stacked.mean(axis=0).astype(layers[0].dtype))
    return averaged


CentralEvalFn = Callable[[int, NDArrays], tuple[float, dict[str, float]]]


class TrackingFedAvg(fl.server.strategy.FedAvg):
    """FedAvg that keeps the latest aggregated parameters (so the final
    global model can be saved), tracks the best round by validation score
    and optionally maintains a running average of the last ``swa_window``
    global models (SWA over rounds).

    Training always continues from the plain FedAvg parameters; the SWA
    model is a side product that is evaluated centrally through
    ``central_eval_fn`` and saved separately.
    """

    def __init__(
        self,
        save_dir=None,
        model_fn: Callable | None = None,
        swa_window: int = 0,
        central_eval_fn: CentralEvalFn | None = None,
        swa_eval_every: int = 1,
        num_rounds: int | None = None,
        **kwargs,
    ):
        # Flower 1.26's inplace path casts fractional client weights to
        # int64 for num_batches_tracked, zeroing every counter with >1 client.
        kwargs.setdefault("inplace", False)
        super().__init__(**kwargs)
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.model_fn = model_fn
        self.latest_parameters = None
        self.best_parameters = None
        self.best_score = -float("inf")
        self.best_round = 0
        self.swa_window = int(swa_window)
        self.central_eval_fn = central_eval_fn
        self.swa_eval_every = max(1, int(swa_eval_every))
        self.num_rounds = num_rounds
        self._swa_snapshots: deque[NDArrays] = deque(maxlen=max(1, self.swa_window))
        self.swa_parameters: Parameters | None = None
        self.history_writer = LiveHistoryWriter(save_dir) if save_dir is not None else None

    def _update_swa(self, parameters: Parameters) -> None:
        if self.swa_window <= 0:
            return
        self._swa_snapshots.append(parameters_to_ndarrays(parameters))
        self.swa_parameters = ndarrays_to_parameters(average_ndarrays(list(self._swa_snapshots)))

    def aggregate_fit(self, server_round, results, failures):
        parameters, metrics = super().aggregate_fit(
            server_round,
            results,
            failures,
        )

        if parameters is not None:
            # Non-inplace Flower division promotes integer buffers to float64.
            # Restore their dtype before both the next round and the SWA snapshot.
            if not self.inplace:
                templates = parameters_to_ndarrays(results[0][1].parameters)
                averages = parameters_to_ndarrays(parameters)
                parameters = ndarrays_to_parameters(
                    [
                        value.astype(template.dtype, copy=False)
                        for value, template in zip(averages, templates, strict=True)
                    ]
                )
            self.latest_parameters = parameters
            self._update_swa(parameters)

            val_score = None
            if metrics:
                for metric_key in (
                    "val_f1",
                    "val_image_f1",
                    "val_image_accuracy",
                    "val_accuracy",
                ):
                    if metric_key in metrics:
                        val_score = float(metrics[metric_key])
                        break

            if val_score is not None and val_score > self.best_score:
                self.best_score = val_score
                self.best_round = server_round
                self.best_parameters = parameters
                if self.save_dir is not None and self.model_fn is not None:
                    save_global_model(
                        parameters,
                        self.model_fn(),
                        self.save_dir / "model_best.pt",
                    )
                    logger.info(
                        "Round %s: new best val score %.4f, saved %s",
                        server_round,
                        val_score,
                        self.save_dir / "model_best.pt",
                    )

        if self.history_writer is not None:
            self.history_writer.update_fit(server_round, metrics)

        return parameters, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(
            server_round,
            results,
            failures,
        )

        if self.history_writer is not None:
            self.history_writer.update_evaluate(server_round, loss, metrics)

        return loss, metrics

    def evaluate(self, server_round, parameters):
        """Centralized evaluation hook: Flower calls it after every
        aggregate_fit (and once at round 0). We use it to score the SWA
        model on the full validation/test splits."""
        if self.central_eval_fn is None or self.swa_parameters is None or server_round == 0:
            return None

        is_last = self.num_rounds is not None and server_round >= self.num_rounds
        if server_round % self.swa_eval_every != 0 and not is_last:
            return None

        loss, metrics = self.central_eval_fn(
            server_round,
            parameters_to_ndarrays(self.swa_parameters),
        )
        logger.info(
            "Round %s SWA(last %s rounds) centralized metrics: %s",
            server_round,
            len(self._swa_snapshots),
            metrics,
        )
        if self.history_writer is not None:
            self.history_writer.update_centralized(server_round, loss, metrics)

        return float(loss), metrics


def create_strategy(
    num_clients: int,
    initial_parameters: NDArrays | None = None,
    save_dir=None,
    model_fn: Callable | None = None,
    swa_window: int = 0,
    central_eval_fn: CentralEvalFn | None = None,
    swa_eval_every: int = 1,
    num_rounds: int | None = None,
) -> TrackingFedAvg:
    return TrackingFedAvg(
        save_dir=save_dir,
        model_fn=model_fn,
        swa_window=swa_window,
        central_eval_fn=central_eval_fn,
        swa_eval_every=swa_eval_every,
        num_rounds=num_rounds,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        initial_parameters=(
            ndarrays_to_parameters(initial_parameters) if initial_parameters is not None else None
        ),
        fit_metrics_aggregation_fn=aggregate_metrics,
        evaluate_metrics_aggregation_fn=aggregate_metrics,
        on_fit_config_fn=lambda server_round: {
            "server_round": server_round,
        },
        on_evaluate_config_fn=lambda server_round: {
            "server_round": server_round,
        },
        accept_failures=False,
    )
