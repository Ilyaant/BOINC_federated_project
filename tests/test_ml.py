from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from src.datasets.texture_patch_dataset import TexturePatchDataset
from src.models import create_model
from src.trainer.aggregation import deserialize_confusion_matrix
from src.trainer.fedavg import aggregate_metrics, fedavg, validate_state
from src.trainer.local import train_local_round
from src.transforms import build_train_transform, patch_kwargs_from_config


@pytest.fixture(scope="module")
def local_round(tmp_path_factory):
    """Run real FastViT on small grayscale patches without network or accelerators."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            root = tmp_path_factory.mktemp("texture")
            cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/texture.yaml").read_text())
            cfg["dataset"].update(patch_size=64)
            cfg["model"].update(num_classes=2, pretrained=True, extra_metadata="ignored")
            cfg["train"].update(num_workers=0, batch_size=2, local_epochs=2)
            cfg["federated"].update(rounds=3)
            cfg["evaluation"].update(tta=False)
            kwargs = patch_kwargs_from_config(cfg)
            transform = build_train_transform(cfg)
            rng = np.random.default_rng(42)
            splits = []
            for split in ("train", "val", "test"):
                samples = []
                for label in range(2):
                    path = root / f"{split}-{label}.png"
                    Image.fromarray(rng.integers(0, 256, (64, 96), dtype=np.uint8)).save(path)
                    samples.append((path, label))
                options = {}
                if split == "train":
                    options = {
                        "transform": transform,
                        "grid_jitter": True,
                        "epoch_fraction": 0.4,
                        "balanced_per_image": True,
                    }
                splits.append(TexturePatchDataset(samples, **kwargs, **options))
            datasets = tuple(splits)
            model = create_model(num_classes=2, pretrained=False)
            base = model.state_dict()
            counts = {0: 5, 1: 3}
            progress = []
            torch.manual_seed(123)
            updated, metrics = train_local_round(
                base, cfg, datasets, counts, 2, "cpu", progress.append
            )
            yield base, cfg, datasets, counts, updated, metrics, progress, transform
    finally:
        torch.set_num_threads(previous_threads)


def test_train_local_round(local_round):
    base, cfg, datasets, _, updated, metrics, progress, transform = local_round
    validate_state(base, updated)
    assert all(t.device.type == "cpu" for t in updated.values())
    assert any(not torch.equal(base[k], updated[k]) for k in base if k.endswith("weight"))
    counter = next(k for k in base if k.endswith("num_batches_tracked"))
    assert base[counter].item() == 0 and updated[counter].item() == 2
    assert metrics["lr"] == pytest.approx((cfg["train"]["lr"] + cfg["train"]["min_lr"]) / 2)
    assert np.isfinite(metrics["train_loss"]) and np.isfinite(metrics["val_loss"])
    assert not any(k.startswith("test_") for k in metrics)
    train, val, _ = datasets
    assert train.grid_jitter and train.transform is transform and train.epoch_fraction == 0.4
    assert len(train) == 2 < train.num_patches
    for prefix, dataset in (("train", train), ("val", val)):
        assert (
            deserialize_confusion_matrix(metrics[f"{prefix}_confusion_matrix"]).sum()
            == dataset.num_patches
        )
        assert (
            deserialize_confusion_matrix(metrics[f"{prefix}_image_confusion_matrix"]).sum()
            == dataset.num_images
        )
    assert progress == sorted(progress) and 0 <= progress[0] < progress[-1] == 1


def test_flower_client_matches_local_round(local_round):
    from src.trainer.client import FlowerClient

    base, cfg, datasets, counts, updated, metrics, *_ = local_round
    client = FlowerClient(cfg, datasets, counts, "cpu")
    torch.manual_seed(123)
    params, weight, fit_metrics = client.fit(
        [t.numpy() for t in base.values()], {"server_round": 2}
    )
    assert weight == datasets[0].num_images != datasets[0].num_patches
    assert fit_metrics == metrics
    for tensor, array in zip(updated.values(), params, strict=True):
        np.testing.assert_array_equal(tensor.numpy(), array)
    loss, weight, test = client.evaluate(params, {"server_round": 2})
    assert np.isfinite(loss) and weight == datasets[2].num_images
    assert "test_confusion_matrix" in test and "test_loss" not in test


def _state(x: float, batches: int) -> dict:
    return {
        "weight": torch.tensor([x, 1.0 - x], dtype=torch.float32),
        "bn.running_mean": torch.tensor([x], dtype=torch.float64),
        "bn.num_batches_tracked": torch.tensor(batches, dtype=torch.int64),
    }


def test_fedavg_matches_flower():
    from flwr.server.strategy.aggregate import aggregate

    base = _state(0, 0)
    updates = [(2, _state(1.25, 10)), (7, _state(-0.6, 13)), (3, _state(2.7, 15))]
    reference = aggregate([([v.numpy() for v in state.values()], n) for n, state in updates])
    result = fedavg(base, iter(updates))
    validate_state(base, result)
    for name, expected in zip(base, reference, strict=True):
        # Flower's non-inplace division promotes integer buffers to float;
        # model.load_state_dict casts these back to the model's dtype.
        torch.testing.assert_close(result[name], torch.as_tensor(expected, dtype=base[name].dtype))


def test_streaming_fedavg_preserves_counters_and_key_order():
    base = _state(0, 0)

    def updates():
        state = _state(2, 2**60)
        yield 1, state
        state["weight"].fill_(6)
        state["bn.num_batches_tracked"] += 5
        yield 3, dict(reversed(state.items()))

    result = fedavg(base, updates())
    assert list(result) == list(base)
    torch.testing.assert_close(result["weight"], torch.tensor([5.0, 4.25]))
    assert result["bn.num_batches_tracked"].item() == 2**60 + 3
    assert base["weight"].tolist() == [0.0, 1.0]


def test_tracking_fedavg_keeps_best_and_sliding_swa():
    from flwr.common import (
        Code,
        FitRes,
        Status,
        ndarrays_to_parameters,
        parameters_to_ndarrays,
    )

    from src.trainer.strategy import create_strategy

    strategy = create_strategy(num_clients=2, swa_window=2)
    for rnd, matrix in enumerate(("2|2,0,0,2", "2|1,1,1,1", "2|0,2,2,0"), 1):
        results = [
            (
                None,
                FitRes(
                    status=Status(code=Code.OK, message=""),
                    parameters=ndarrays_to_parameters(
                        [
                            np.array([rnd + i], dtype=np.float32),
                            np.array(rnd + 2 * i, dtype=np.int64),
                        ]
                    ),
                    num_examples=n,
                    metrics={"val_f1": 0.0, "val_confusion_matrix": matrix},
                ),
            )
            for i, n in enumerate((1, 3))
        ]
        strategy.aggregate_fit(rnd, results, [])
    assert strategy.best_round == 1 and strategy.best_score == 1.0
    assert parameters_to_ndarrays(strategy.best_parameters)[0].item() == 1.75
    latest, counter = parameters_to_ndarrays(strategy.latest_parameters)
    assert latest.item() == 3.75 and counter.dtype == np.int64 and counter.item() == 4
    swa, counter = parameters_to_ndarrays(strategy.swa_parameters)
    assert swa.item() == 3.25 and counter.dtype == np.int64 and counter.item() == 3


@pytest.mark.parametrize("weight", [0, -1, 1.5, True])
def test_fedavg_requires_positive_weights(weight):
    base = _state(0, 0)
    with pytest.raises(ValueError):
        fedavg(base, [(weight, base)])


def test_fedavg_rejects_empty_or_conflicting_discrete_updates():
    base = {"mask": torch.tensor([True, False])}
    with pytest.raises(ValueError):
        fedavg(base, [])
    with pytest.raises(ValueError):
        fedavg(base, [(1, base), (2, {"mask": ~base["mask"]})])


@pytest.mark.parametrize(
    "change",
    [
        {"extra": torch.tensor(0)},
        {"weight": None},
        {"weight": torch.zeros(1, 2)},
        {"weight": torch.zeros(2, dtype=torch.float64)},
        {"weight": torch.tensor([float("nan"), 1.0])},
        {"weight": torch.tensor([1.0, float("inf")])},
        {"bn.num_batches_tracked": torch.tensor(1.0)},
        {"bn.num_batches_tracked": torch.tensor([1])},
        {"bn.num_batches_tracked": torch.tensor(-1)},
        {},
    ],
)
def test_reject_incompatible_state(change):
    base = _state(0, 0)
    state = {**base, **change}
    if not change:
        del state["bn.num_batches_tracked"]
    with pytest.raises(ValueError):
        validate_state(base, state)
    with pytest.raises(ValueError):
        fedavg(base, [(1, base), (1, state)])


def test_aggregate_metrics_recomputes_global_macro_from_counts():
    result = aggregate_metrics(
        [
            (
                1,
                {"train_loss": 2.0, "val_f1": 1.0, "val_confusion_matrix": "2|2,0,0,0"},
            ),
            (
                3,
                {
                    "train_loss": 4.0,
                    "val_f1": 0.0,
                    "val_confusion_matrix": b"2|0,0,2,0",
                },
            ),
        ]
    )
    assert result["train_loss"] == 3.5
    assert result["val_accuracy"] == 0.5
    assert result["val_precision"] == 0.25
    assert result["val_recall"] == 0.5
    assert result["val_f1"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        aggregate_metrics(
            [(1, {"confusion_matrix": "2|0,1,1,0"}), (2, {"confusion_matrix": "1|2"})]
        )
