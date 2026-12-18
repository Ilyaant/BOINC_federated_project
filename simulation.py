from __future__ import annotations

import argparse
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path

import flwr as fl
import torch
import yaml
from flwr.common import Context
from flwr.common.constant import PARTITION_ID_KEY

from src.datasets.partition import FederatedPartitioner
from src.datasets.preprocessing import load_split
from src.datasets.texture_patch_dataset import TexturePatchDataset
from src.models import build_model
from src.trainer.client import FlowerClient
from src.trainer.history import (
    configure_file_logging,
    save_global_model,
    save_history,
)
from src.trainer.metrics import evaluate
from src.trainer.strategy import create_strategy
from src.trainer.utils import get_device, seed_everything
from src.transforms import build_train_transform, patch_kwargs_from_config

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Federated texture classification with Flower",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/texture.yaml",
    )
    parser.add_argument(
        "--mode",
        choices=["server", "client", "simulation"],
        default="simulation",
    )
    parser.add_argument("--client-id", type=int, default=0)
    return parser.parse_args()


def partition_split(
    samples,
    num_clients: int,
    seed: int,
    strategy: str = "stratified",
):
    partitioner = FederatedPartitioner(samples, num_clients, seed=seed)

    if strategy == "iid":
        return partitioner.iid()
    if strategy == "dirichlet":
        return partitioner.dirichlet()
    return partitioner.stratified()


def build_datasets(cfg: dict, client_id: int):
    root = cfg["dataset"]["root"]
    num_clients = cfg["federated"]["num_clients"]
    seed = cfg["seed"]
    strategy = cfg["federated"].get("partition", "stratified")
    patch_kwargs = patch_kwargs_from_config(cfg)
    train_transform = build_train_transform(cfg)

    train_partitions = partition_split(
        load_split(root, "train"),
        num_clients,
        seed,
        strategy,
    )
    val_partitions = partition_split(
        load_split(root, "val"),
        num_clients,
        seed,
        strategy,
    )
    test_partitions = partition_split(
        load_split(root, "test"),
        num_clients,
        seed,
        strategy,
    )

    train_dataset = TexturePatchDataset(
        train_partitions[client_id],
        epoch_fraction=cfg["train"].get("epoch_fraction", 1.0),
        balanced_per_image=cfg["train"].get("balanced_per_image", True),
        with_replacement=cfg["train"].get("with_replacement", False),
        transform=train_transform,
        grid_jitter=bool(cfg["dataset"].get("train_grid_jitter", False)),
        **patch_kwargs,
    )
    val_dataset = TexturePatchDataset(
        val_partitions[client_id],
        transform=None,
        **patch_kwargs,
    )
    test_dataset = TexturePatchDataset(
        test_partitions[client_id],
        transform=None,
        **patch_kwargs,
    )

    return train_dataset, val_dataset, test_dataset


def build_flower_client(
    cfg: dict,
    client_id: int,
    num_workers: int | None = None,
) -> FlowerClient:
    if num_workers is not None:
        cfg = {**cfg, "train": {**cfg["train"], "num_workers": num_workers}}
    class_counts = Counter(label for _, label in load_split(cfg["dataset"]["root"], "train"))
    return FlowerClient(
        cfg=cfg,
        datasets=build_datasets(cfg, client_id),
        class_counts=dict(class_counts),
        device=str(get_device()),
        client_id=client_id,
        log_dir=cfg["logging"]["save_dir"],
    )


def build_central_eval_fn(cfg: dict):
    """Server-side evaluation of a parameter vector on the *full*
    validation and test splits (all images, no client partitioning).

    Used to score the SWA model; metrics are prefixed ``swa_val_`` /
    ``swa_test_``. Datasets and the model are built lazily on first call so
    that server-only modes do not pay for them unless needed.
    """
    state: dict = {}

    def _setup():
        device = get_device()
        patch_kwargs = patch_kwargs_from_config(cfg)
        root = cfg["dataset"]["root"]
        loader_kwargs = {
            "batch_size": cfg["train"]["batch_size"],
            "shuffle": False,
            "num_workers": cfg.get("simulation", {}).get("num_workers", 0),
            "pin_memory": torch.cuda.is_available(),
        }
        state["device"] = device
        state["model"] = build_model(cfg).to(device)
        state["loaders"] = {
            split: torch.utils.data.DataLoader(
                TexturePatchDataset(load_split(root, split), **patch_kwargs),
                **loader_kwargs,
            )
            for split in ("val", "test")
        }
        state["criterion"] = torch.nn.CrossEntropyLoss()

    def central_evaluate(server_round: int, parameters):
        if not state:
            _setup()
        model = state["model"]
        state_dict = {
            key: torch.from_numpy(value)
            for key, value in zip(model.state_dict(), parameters, strict=True)
        }
        model.load_state_dict(state_dict, strict=True)

        metrics: dict[str, float] = {}
        test_loss = 0.0
        for split, loader in state["loaders"].items():
            result = evaluate(
                model,
                loader,
                state["criterion"],
                state["device"],
                num_classes=cfg["model"]["num_classes"],
                aggregation=cfg["train"].get("aggregation", "average_probability"),
                tta=cfg.get("evaluation", {}).get("tta", False),
            )
            for key, value in result.items():
                if key.endswith("confusion_matrix"):
                    continue  # strings are not Flower/CSV scalars
                metrics[f"swa_{split}_{key}"] = float(value)
            if split == "test":
                test_loss = float(result["loss"])

        return test_loss, metrics

    return central_evaluate


def strategy_kwargs_from_config(cfg: dict) -> dict:
    eval_cfg = cfg.get("evaluation", {})
    swa_window = int(eval_cfg.get("swa_window", 0))
    return {
        "num_clients": cfg["federated"]["num_clients"],
        "save_dir": cfg["logging"]["save_dir"],
        "model_fn": lambda: build_model(cfg),
        "swa_window": swa_window,
        "central_eval_fn": build_central_eval_fn(cfg) if swa_window > 0 else None,
        "swa_eval_every": int(eval_cfg.get("swa_eval_every", 1)),
        "num_rounds": cfg["federated"]["rounds"],
    }


def save_results(cfg: dict, history, strategy) -> None:
    save_dir = Path(cfg["logging"]["save_dir"])

    save_history(history, save_dir)
    logger.info("Saved final history.json and metrics.csv to %s", save_dir)

    if strategy.latest_parameters is not None:
        save_global_model(
            strategy.latest_parameters,
            build_model(cfg),
            save_dir / "model_final.pt",
        )
        logger.info(
            "Saved final global model to %s",
            save_dir / "model_final.pt",
        )
    else:
        logger.warning("No aggregated parameters available; model not saved")

    if getattr(strategy, "best_parameters", None) is not None:
        save_global_model(
            strategy.best_parameters,
            build_model(cfg),
            save_dir / "model_best.pt",
        )
        logger.info(
            "Saved best global model (round %s, val_score=%.4f) to %s",
            strategy.best_round,
            strategy.best_score,
            save_dir / "model_best.pt",
        )

    if getattr(strategy, "swa_parameters", None) is not None:
        save_global_model(
            strategy.swa_parameters,
            build_model(cfg),
            save_dir / "model_swa.pt",
        )
        logger.info(
            "Saved SWA global model (mean of last %s rounds) to %s",
            strategy.swa_window,
            save_dir / "model_swa.pt",
        )


def run_server(cfg: dict):
    strategy = create_strategy(**strategy_kwargs_from_config(cfg))

    history = fl.server.start_server(
        server_address=cfg["server"]["address"],
        config=fl.server.ServerConfig(
            num_rounds=cfg["federated"]["rounds"],
        ),
        strategy=strategy,
    )

    save_results(cfg, history, strategy)


def run_client(cfg: dict, client_id: int):
    client = build_flower_client(cfg, client_id)

    fl.client.start_numpy_client(
        server_address=cfg["server"]["address"],
        client=client,
    )


def run_simulation(cfg: dict):
    num_clients = cfg["federated"]["num_clients"]
    sim_cfg = cfg.get("simulation", {})
    client_cache: dict[int, FlowerClient] = {}

    def client_fn(context: Context):
        client_id = int(context.node_config[PARTITION_ID_KEY])
        if client_id not in client_cache:
            client_cache[client_id] = build_flower_client(
                cfg,
                client_id,
                num_workers=sim_cfg.get("num_workers", 0),
            )
        return client_cache[client_id].to_client()

    strategy = create_strategy(**strategy_kwargs_from_config(cfg))

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(
            num_rounds=cfg["federated"]["rounds"],
        ),
        strategy=strategy,
        client_resources=sim_cfg.get(
            "client_resources",
            {"num_cpus": 2, "num_gpus": 0.5},
        ),
        ray_init_args=sim_cfg.get(
            "ray_init_args",
            {"ignore_reinit_error": True, "include_dashboard": False},
        ),
    )

    save_results(cfg, history, strategy)
    return history


def main():
    args = parse_args()
    cfg = load_config(args.config)

    seed_everything(cfg["seed"])
    save_dir = Path(cfg["logging"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    log_filename = cfg["logging"].get("log_file", "experiment.log")
    if args.mode == "client":
        log_filename = f"client_{args.client_id}.log"
    configure_file_logging(
        save_dir,
        filename=log_filename,
        identifier=f"{args.mode}-{args.client_id}",
    )
    logger.info(
        "Experiment started at %s",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    device = get_device()
    logger.info(
        "Starting mode=%s client_id=%s with config=%s device=%s",
        args.mode,
        args.client_id,
        args.config,
        device,
    )

    if args.mode == "server":
        run_server(cfg)
    elif args.mode == "simulation":
        run_simulation(cfg)
    else:
        run_client(cfg, args.client_id)


if __name__ == "__main__":
    main()
