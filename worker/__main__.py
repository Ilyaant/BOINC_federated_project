"""One finite BOINC slot. No imports from the control plane or Flower."""

from __future__ import annotations

import argparse
import logging
import signal
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from app.protocol import (
    ARCH,
    INPUTS,
    OUTPUTS,
    VERSION,
    Identity,
    Result,
    Task,
    atomic_write,
    configure_logging,
    sha,
)
from src.datasets.pipeline import prepare
from src.datasets.texture_patch_dataset import TexturePatchDataset
from src.trainer.local import train_local_round
from src.trainer.utils import seed_everything
from src.transforms import build_train_transform, patch_kwargs_from_config

logger = logging.getLogger("worker")


class TrainingLog(logging.Handler):
    """Bound log payloads to leave room for metrics in the BOINC JSON output."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.entries) < 1000:
            self.entries.append(record.getMessage()[:512])


def run(task_file: Path) -> Result:
    started = time.monotonic()
    slot = task_file.parent
    task = Task.model_validate_json(task_file.read_bytes())
    task.validate_inputs(slot)
    recipe = task.config
    cfg = recipe.model_dump(mode="json")
    torch.set_num_threads(recipe.worker.threads)
    seed_everything(
        (recipe.seed + task.round_number * recipe.federated.num_clients + task.logical_client_id)
        % 2**32
    )
    log = TrainingLog()

    def progress(value: float) -> None:
        atomic_write(slot / "fraction_done", f"{value:.6f}\n".encode())
        entry = f"round={task.round_number} client={task.logical_client_id} fraction={value:.4f}"
        logger.info(entry)

    progress(0)
    with TemporaryDirectory(dir=slot) as tmp:
        samples = prepare(slot / INPUTS[2], Path(tmp), cfg, task.logical_client_id, task.classes)
        kwargs = patch_kwargs_from_config(cfg)
        train = TexturePatchDataset(
            samples["train"],
            **kwargs,
            epoch_fraction=recipe.train.epoch_fraction,
            balanced_per_image=recipe.train.balanced_per_image,
            with_replacement=recipe.train.with_replacement,
            transform=build_train_transform(cfg),
            grid_jitter=recipe.dataset.train_grid_jitter,
        )
        val = TexturePatchDataset(samples["val"], **kwargs)
        test = TexturePatchDataset(samples["test"], **kwargs)
        progress(0.1)
        training = logging.getLogger(train_local_round.__module__)
        training.addHandler(log)
        try:
            weights, metrics = train_local_round(
                load_file(slot / INPUTS[1]),
                cfg,
                (train, val, test),
                task.class_counts,
                task.round_number,
                recipe.worker.device,
                lambda x: progress(0.1 + 0.85 * x),
            )
        finally:
            training.removeHandler(log)
            log.close()
        tmp_weights = Path(tmp) / OUTPUTS[1]
        save_file(weights, tmp_weights)
        result = Result(
            **task.model_dump(include=set(Identity.model_fields)),
            worker_version=VERSION,
            architecture=ARCH,
            update_sha256=sha(tmp_weights),
            num_images=train.num_images,
            num_patches=train.num_patches,
            metrics=metrics,
            train_loss=metrics["train_loss"],
            lr=metrics["lr"],
            duration_seconds=time.monotonic() - started,
            log=log.entries,
        )
        tmp_weights.replace(slot / OUTPUTS[1])
        atomic_write(slot / OUTPUTS[0], result.model_dump_json().encode())
    progress(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    configure_logging("INFO")

    def terminate(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, terminate)
    try:
        run(args.task)
    except BaseException:
        for name in OUTPUTS:
            (args.task.parent / name).unlink(missing_ok=True)
        logger.exception("Worker failed")
        raise


if __name__ == "__main__":
    main()
