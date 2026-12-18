from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

Probability = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Augmentation(Schema):
    enabled: bool
    hflip_prob: Probability
    vflip_prob: Probability
    rot90_prob: Probability
    rotation_degrees: NonNegative
    blur_prob: Probability
    blur_kernel_size: PositiveInt
    contrast_prob: Probability
    contrast_scale: tuple[Positive, Positive]
    illumination_prob: Probability
    illumination_max_strength: NonNegative
    noise_prob: Probability
    noise_std: NonNegative

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.blur_kernel_size % 2 == 0 or self.contrast_scale[0] > self.contrast_scale[1]:
            raise ValueError("Expected odd blur kernel and ordered contrast range")
        return self


class Images(Schema):
    patch_size: PositiveInt
    overlap: float = Field(ge=0, lt=1)
    train_grid_jitter: bool
    downscale: float = Field(ge=1)
    grayscale: bool
    normalize: bool
    cache_size: int = Field(ge=0)
    augmentation: Augmentation


class Preprocessing(Schema):
    prepared: bool
    preserve_splits: bool
    group_by: Literal["none", "sample"]
    train_ratio: Positive
    val_ratio: Positive
    sigma: NonNegative
    contrast_gain: Positive
    preserve_mean: bool
    cutoff_percent: float = Field(ge=0, lt=50)
    downscale: PositiveInt

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.train_ratio + self.val_ratio >= 1:
            raise ValueError("No test fraction")
        return self


class Model(Schema):
    num_classes: int = Field(ge=2)
    pretrained: bool
    freeze_backbone: bool
    dropout: Probability
    drop_path_rate: float = Field(ge=0, lt=1)


class Train(Schema):
    lr: Positive
    min_lr: NonNegative
    weight_decay: NonNegative
    max_grad_norm: Positive | None
    batch_size: PositiveInt
    local_epochs: PositiveInt
    num_workers: int = Field(ge=0)
    epoch_fraction: float = Field(gt=0, le=1)
    balanced_per_image: bool
    with_replacement: bool
    aggregation: Literal["average_probability", "majority_vote", "max_probability"]
    label_smoothing: Probability
    weighted_loss: bool
    class_weight_power: Probability


class Federated(Schema):
    num_clients: PositiveInt
    rounds: PositiveInt
    partition: Literal["iid", "stratified", "dirichlet"]
    dirichlet_alpha: Positive
    dirichlet_min_size: PositiveInt
    min_success_clients: PositiveInt | None
    timeout: PositiveInt
    attempt_timeout: PositiveInt
    max_attempts: PositiveInt
    aggregation_weight: Literal["num_images", "num_patches", "uniform"]
    accept_late_results: bool
    auto_advance: bool


class Evaluation(Schema):
    tta: bool
    swa_window: int = Field(ge=0)
    swa_eval_every: PositiveInt


class Worker(Schema):
    device: Literal["cpu", "cuda"]
    threads: PositiveInt


class Recipe(Schema):
    seed: int = Field(ge=0, lt=2**32)
    dataset: Images
    preprocessing: Preprocessing
    model: Model
    train: Train
    evaluation: Evaluation
    federated: Federated
    worker: Worker

    @model_validator(mode="after")
    def check(self) -> Self:
        f = self.federated
        if (f.min_success_clients or f.num_clients) > f.num_clients:
            raise ValueError("Quorum cannot exceed num_clients")
        if self.train.min_lr > self.train.lr:
            raise ValueError("min_lr > lr")
        return self

    def override(self, changes: dict) -> Recipe:
        def merge(data: dict, patch: dict) -> dict:
            for key, value in patch.items():
                if isinstance(value, dict) and isinstance(data.get(key), dict):
                    value = merge(data[key], value)
                data[key] = value
            return data

        return Recipe.model_validate(merge(self.model_dump(mode="json"), changes))

    def partition_spec(self) -> dict:
        return self.model_dump(
            mode="json",
            include={
                "seed": True,
                "preprocessing": True,
                "model": {"num_classes"},
                "federated": {"num_clients", "partition", "dirichlet_alpha", "dirichlet_min_size"},
            },
        )


class Storage(Schema):
    driver: Literal["local", "minio"]
    bucket: str
    endpoint: str
    root: Path


class Database(Schema):
    local_path: Path


class Boinc(Schema):
    project_dir: Path
    app_name: str
    app_version: str
    input_template: str
    output_template: str
    create_work_path: str
    results_dir: Path
    wrapper_version: str
    command_timeout: PositiveInt


class Logging(Schema):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(Schema):
    recipe: Recipe
    storage: Storage
    database: Database
    boinc: Boinc
    logging: Logging
    executor: Literal["local", "boinc", "dry-run"]


def load(path: Path | None = None) -> Settings:
    path = path or Path(os.getenv("CONFIG", "configs/default.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf8"))
    recipe = {key: raw.pop(key) for key in Recipe.model_fields}
    for section in ("storage", "database", "boinc", "logging"):
        for key in raw[section]:
            env = f"{section}_{key}".upper()
            if env in os.environ:
                raw[section][key] = os.environ[env]
    raw["executor"] = os.getenv("EXECUTOR", raw["executor"])
    return Settings(recipe=recipe, **raw)
