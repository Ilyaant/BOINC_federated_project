from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt, PositiveInt

from app.config import Recipe, Schema

Digest = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
ARCH = "fastvit_t8.apple_in1k"
VERSION = "1.0.0"
INPUTS = ("task.json", "base.safetensors", "partition.zip")
OUTPUTS = ("result.json", "update.safetensors")


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    if sha(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path.name}")


def atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(data)
        tmp.close()
        os.replace(tmp.name, path)


class Identity(Schema):
    experiment_id: PositiveInt
    round_id: PositiveInt
    round_number: PositiveInt
    logical_client_id: NonNegativeInt
    attempt_id: PositiveInt
    base_model_sha256: Digest
    config_sha256: Digest
    partition_sha256: Digest


class Task(Identity):
    config: Recipe
    classes: list[str]
    class_counts: dict[int, PositiveInt]

    def validate_inputs(self, slot: Path) -> None:
        if digest(self.config.model_dump(mode="json")) != self.config_sha256:
            raise ValueError("Config SHA256 mismatch")
        if (
            len(self.classes) != self.config.model.num_classes
            or sorted(set(self.classes)) != self.classes
            or set(self.class_counts) != set(range(len(self.classes)))
            or self.logical_client_id >= self.config.federated.num_clients
            or self.round_number > self.config.federated.rounds
        ):
            raise ValueError("Inconsistent task")
        verify(slot / INPUTS[1], self.base_model_sha256)
        verify(slot / INPUTS[2], self.partition_sha256)


class Result(Identity):
    architecture: Literal["fastvit_t8.apple_in1k"]
    worker_version: str
    update_sha256: Digest
    num_images: PositiveInt
    num_patches: PositiveInt
    train_loss: float = Field(ge=0)
    lr: float = Field(ge=0)
    metrics: dict[str, float | str]
    duration_seconds: float = Field(ge=0)
    log: list[str] = Field(max_length=1000)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": self.formatTime(record),
                "level": record.levelname,
                "logger": record.name,
                "message": super().format(record),
            }
        )


def configure_logging(level: str) -> None:
    stream = logging.StreamHandler()
    stream.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[stream], force=True)
