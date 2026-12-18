from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from .aggregation import (
    classification_summary_from_confusion,
    deserialize_confusion_matrix,
)


def validate_state(base: dict, state: dict) -> None:
    """Check named tensors before PyTorch can implicitly cast or broadcast them."""
    if not isinstance(base, dict) or not isinstance(state, dict) or not base:
        raise ValueError("Expected nonempty state dictionaries")
    if base.keys() != state.keys():
        raise ValueError(
            f"State keys differ: missing={base.keys() - state.keys()}, "
            f"extra={state.keys() - base.keys()}"
        )
    for name, expected in base.items():
        tensor = state[name]
        if not torch.is_tensor(expected) or not torch.is_tensor(tensor):
            raise ValueError(f"{name}: expected a tensor")
        if tensor.shape != expected.shape or tensor.dtype != expected.dtype:
            raise ValueError(
                f"{name}: expected {expected.dtype} {tuple(expected.shape)}, "
                f"got {tensor.dtype} {tuple(tensor.shape)}"
            )
        if tensor.layout != torch.strided or tensor.is_meta or tensor.is_quantized:
            raise ValueError(f"{name}: expected a dense tensor")
        if tensor.is_floating_point() or tensor.is_complex():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name}: nonfinite values")
        elif name.rsplit(".", 1)[-1] == "num_batches_tracked" and (
            tensor.numel() != 1 or tensor.dtype == torch.bool or tensor.item() < 0
        ):
            raise ValueError(f"{name}: invalid batch counter")


@torch.no_grad()
def fedavg(base: dict, updates: Iterable[tuple[int, dict]]) -> dict[str, torch.Tensor]:
    """Stream image-weighted updates on CPU without retaining client checkpoints.

    BatchNorm counters use the weighted mean truncated as on a PyTorch load
    from Flower. Other discrete buffers must agree; their semantics are unknown.
    """
    validate_state(base, base)
    total = 0
    sums: dict[str, torch.Tensor] = {}
    counters: dict[str, int] = {}
    result: dict[str, torch.Tensor] = {}
    for weight, state in updates:
        if type(weight) is not int or weight <= 0:
            raise ValueError("Aggregation weight must be a positive integer")
        validate_state(base, state)
        for name in base:
            value = state[name].cpu()
            if value.is_floating_point() or value.is_complex():
                if total == 0:
                    dtype = torch.complex128 if value.is_complex() else torch.float64
                    sums[name] = torch.zeros_like(value, dtype=dtype)
                sums[name].add_(value, alpha=weight)
            elif name.rsplit(".", 1)[-1] == "num_batches_tracked":
                # Python ints avoid both int64 overflow and loss above 2**53.
                counters[name] = counters.get(name, 0) + weight * int(value.item())
            elif total == 0:
                result[name] = value.detach().clone()
            elif not torch.equal(result[name], value):
                raise ValueError(f"{name}: conflicting discrete buffers")
        total += weight

    if not total:
        raise ValueError("No client updates")
    for name, template in base.items():
        if name in sums:
            result[name] = sums.pop(name).div_(total).to(template.dtype)
        elif name in counters:
            result[name] = torch.full_like(template, counters[name] // total, device="cpu")
    validate_state(base, result)
    return {name: result[name] for name in base}


def aggregate_metrics(metrics: list[tuple[int, dict]]) -> dict[str, float]:
    """Aggregate scalar metrics and reconstruct exact global macro metrics."""
    if len(metrics) == 0:
        return {}

    aggregated: dict[str, float] = {}
    scalar_names = {
        name
        for _, client_metrics in metrics
        for name, value in client_metrics.items()
        if not name.endswith("confusion_matrix") and isinstance(value, (bool, int, float))
    }

    for name in scalar_names:
        weighted_sum = 0.0
        metric_weight = 0
        for num_examples, client_metrics in metrics:
            value = client_metrics.get(name)
            if isinstance(value, (bool, int, float)):
                weighted_sum += num_examples * float(value)
                metric_weight += num_examples
        if metric_weight:
            aggregated[name] = weighted_sum / metric_weight

    summed_matrices: dict[str, np.ndarray] = {}
    for _, client_metrics in metrics:
        for name, value in client_metrics.items():
            if not name.endswith("confusion_matrix"):
                continue
            if not isinstance(value, (str, bytes)):
                raise TypeError(f"{name} must be serialized as str or bytes")

            matrix = deserialize_confusion_matrix(value)
            if name in summed_matrices:
                if summed_matrices[name].shape != matrix.shape:
                    raise ValueError(f"Inconsistent confusion matrix shape for {name}")
                summed_matrices[name] += matrix
            else:
                summed_matrices[name] = matrix.copy()

    for name, matrix in summed_matrices.items():
        metric_prefix = name.removesuffix("confusion_matrix")
        summary = classification_summary_from_confusion(matrix)
        for metric_name, value in summary.items():
            aggregated[f"{metric_prefix}{metric_name}"] = value

    return aggregated
