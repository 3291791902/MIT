"""Generic training utilities for MIT inverse conductivity models."""

from __future__ import annotations

import importlib
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gendata.generator import FORWARD_FORMAT_NAME, LEGACY_TRAINING_FORMAT_NAME


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "gendata" / "outputs" / "single_gaussian_loc_training.pt"
DEFAULT_MODEL_CLASS = "MIT_Inverse.FCNN:FCNN"


@dataclass
class Scaler:
    mean: torch.Tensor
    std: torch.Tensor

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / self.std

    def inverse_transform(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.std + self.mean


@dataclass
class TrainingConfig:
    data_path: Path = DEFAULT_DATA_PATH
    test_ratio: float = 0.2
    seed: int = 20260520
    device: str = "auto"
    epochs: int = 800
    batch_size: int = 64
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    model_class: str = DEFAULT_MODEL_CLASS
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    max_params: int = 5_000_000
    vacuum_loss_weight: float = 0.1
    print_every: int = 50
    show_samples: int = 5


@dataclass
class TrainingResult:
    model: nn.Module
    data_path: Path
    target_shape: tuple[int, ...]
    device: torch.device
    n_params: int
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_active_metrics: dict[str, float]
    test_active_metrics: dict[str, float]


def resolve_data_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return ROOT_DIR / path


def select_device(requested: str) -> torch.device:
    requested = str(requested).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
        return torch.device(requested)
    if requested != "cpu":
        raise ValueError("device must be 'auto', 'cpu', 'cuda', or a CUDA device string")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...], dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("dataset file must contain a dictionary")
    format_name = payload.get("format_name")
    if format_name == FORWARD_FORMAT_NAME:
        raise ValueError(
            "the selected file is detailed forward-calculation data; "
            "convert it first with gendata/convert_forward_to_training.py"
        )
    if format_name not in {None, LEGACY_TRAINING_FORMAT_NAME}:
        raise ValueError(f"unexpected dataset format_name: {format_name!r}")
    if "sensor_values" not in payload or "conductivity" not in payload:
        raise KeyError("dataset must contain sensor_values and conductivity")

    sensor_values = payload["sensor_values"].to(torch.float32)
    conductivity = payload["conductivity"].to(torch.float32)
    if "conductivity_mask" in payload:
        conductivity_mask = payload["conductivity_mask"].to(torch.bool)
    else:
        conductivity_mask = conductivity > 0.0

    if sensor_values.shape[0] != conductivity.shape[0]:
        raise ValueError("sensor_values and conductivity must have the same sample count")
    if conductivity_mask.shape != conductivity.shape:
        raise ValueError("conductivity_mask must have the same shape as conductivity")
    if sensor_values.shape[0] < 2:
        raise ValueError("at least two samples are required for a train/test split")

    if not torch.isfinite(sensor_values).all():
        raise ValueError("sensor_values contains NaN or Inf")
    if not torch.isfinite(conductivity).all():
        raise ValueError("conductivity contains NaN or Inf")

    n_samples = int(sensor_values.shape[0])
    target_shape = tuple(int(dim) for dim in conductivity.shape[1:])
    x = sensor_values.reshape(n_samples, -1).contiguous()
    y = conductivity.reshape(n_samples, -1).contiguous()
    mask = conductivity_mask.reshape(n_samples, -1).contiguous()
    sample_ids = payload.get("sample_ids")
    if sample_ids is None:
        sample_ids = [f"sample_{index:04d}" for index in range(n_samples)]
    else:
        sample_ids = list(sample_ids)
        if len(sample_ids) != n_samples:
            raise ValueError("sample_ids length must match the number of samples")
    display_payload = dict(payload)
    display_payload["sample_ids"] = sample_ids
    return x, y, mask, target_shape, display_payload


def random_split_indices(n_samples: int, test_ratio: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    indices = torch.randperm(n_samples, generator=generator)
    n_test = max(1, min(n_samples - 1, int(round(n_samples * test_ratio))))
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    return train_indices, test_indices


def make_scaler(values: torch.Tensor, min_std: float = 1.0e-12) -> Scaler:
    mean = values.mean(dim=0, keepdim=True)
    std = values.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std > min_std, std, torch.ones_like(std))
    return Scaler(mean=mean, std=std)


def load_model_class(model_class_path: str) -> type[nn.Module]:
    if ":" not in model_class_path:
        raise ValueError("model_class must use 'module.path:ClassName' format")
    module_name, class_name = model_class_path.split(":", 1)
    if not module_name or not class_name:
        raise ValueError("model_class must use 'module.path:ClassName' format")

    module = importlib.import_module(module_name)
    try:
        model_class = getattr(module, class_name)
    except AttributeError as exc:
        raise ValueError(f"module {module_name!r} does not define {class_name!r}") from exc
    if not isinstance(model_class, type) or not issubclass(model_class, nn.Module):
        raise TypeError("model_class must resolve to a torch.nn.Module subclass")
    return model_class


def build_model(
    model_class_path: str,
    input_dim: int,
    output_dim: int,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    resolved_kwargs = {} if model_kwargs is None else dict(model_kwargs)
    model_class = load_model_class(model_class_path)
    model = model_class(input_dim=input_dim, output_dim=output_dim, **resolved_kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError("model_class constructor must return a torch.nn.Module instance")
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def balanced_conductivity_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    vacuum_loss_weight: float,
) -> torch.Tensor:
    if vacuum_loss_weight < 0.0:
        raise ValueError("vacuum_loss_weight must be non-negative")
    err = (prediction - target).square()
    active = mask.to(err.dtype)
    vacuum = (~mask).to(err.dtype)

    active_count = active.sum(dim=1).clamp_min(1.0)
    vacuum_count = vacuum.sum(dim=1).clamp_min(1.0)
    active_mse = (err * active).sum(dim=1) / active_count
    vacuum_mse = (err * vacuum).sum(dim=1) / vacuum_count
    return (active_mse + vacuum_loss_weight * vacuum_mse).mean()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    vacuum_loss_weight: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for x_batch, y_batch, mask_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        mask_batch = mask_batch.to(device)

        optimizer.zero_grad(set_to_none=True)
        prediction = model(x_batch)
        loss = balanced_conductivity_loss(prediction, y_batch, mask_batch, vacuum_loss_weight)
        loss.backward()
        optimizer.step()

        batch_size = int(x_batch.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
    return total_loss / max(1, total_samples)


@torch.no_grad()
def predict_in_batches(model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int) -> torch.Tensor:
    model.eval()
    outputs = []
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].to(device)
        outputs.append(model(batch).cpu())
    return torch.cat(outputs, dim=0)


def regression_metrics(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, float]:
    if mask is not None:
        prediction = prediction[mask]
        target = target[mask]
    diff = prediction - target
    mse = diff.square().mean()
    mae = diff.abs().mean()
    rmse = torch.sqrt(mse)
    centered = target - target.mean()
    sse = diff.square().sum()
    sst = centered.square().sum()
    r2 = 1.0 - sse / sst if float(sst) > 0.0 else torch.tensor(float("nan"))
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
    }


def format_metrics(name: str, metrics: dict[str, float]) -> str:
    return (
        f"{name}: MSE={metrics['mse']:.6e}, RMSE={metrics['rmse']:.6e}, "
        f"MAE={metrics['mae']:.6e}, R2={metrics['r2']:.6f}"
    )


def unravel_index(flat_index: int, shape: Iterable[int]) -> tuple[int, ...]:
    dims = list(shape)
    coords = []
    rest = int(flat_index)
    for dim in reversed(dims):
        coords.append(rest % dim)
        rest //= dim
    return tuple(reversed(coords))


def print_peak_examples(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    target_shape: tuple[int, ...],
    sample_ids: list[str],
    max_examples: int,
) -> None:
    n_examples = min(max_examples, prediction.shape[0])
    if n_examples <= 0:
        return
    print("\nPeak conductivity comparison on test samples:")
    for i in range(n_examples):
        masked_pred = prediction[i].masked_fill(~mask[i], -float("inf"))
        masked_target = target[i].masked_fill(~mask[i], -float("inf"))
        pred_flat = int(torch.argmax(masked_pred).item())
        true_flat = int(torch.argmax(masked_target).item())
        pred_idx = unravel_index(pred_flat, target_shape)
        true_idx = unravel_index(true_flat, target_shape)
        index_distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(pred_idx, true_idx)))
        print(
            f"  {sample_ids[i]}: true_peak={float(target[i, true_flat]):.3f} at {true_idx}, "
            f"pred_peak={float(prediction[i, pred_flat]):.3f} at {pred_idx}, "
            f"index_distance={index_distance:.3f}"
        )


def _validate_config(config: TrainingConfig) -> None:
    if config.epochs < 1:
        raise ValueError("epochs must be at least 1")
    if config.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if config.print_every < 1:
        raise ValueError("print_every must be positive")
    if config.max_params < 1:
        raise ValueError("max_params must be positive")
    if not isinstance(config.model_kwargs, dict):
        raise TypeError("model_kwargs must be a dictionary")


def run_training(config: TrainingConfig) -> TrainingResult:
    _validate_config(config)
    set_seed(config.seed)
    device = select_device(config.device)
    data_path = resolve_data_path(Path(config.data_path))

    x, y, mask, target_shape, payload = load_dataset(data_path)
    train_idx, test_idx = random_split_indices(x.shape[0], config.test_ratio, config.seed)
    x_train_raw, x_test_raw = x[train_idx], x[test_idx]
    y_train_raw, y_test_raw = y[train_idx], y[test_idx]
    mask_train, mask_test = mask[train_idx], mask[test_idx]

    x_scaler = make_scaler(x_train_raw)
    y_scaler = make_scaler(y_train_raw)
    x_train = x_scaler.transform(x_train_raw)
    x_test = x_scaler.transform(x_test_raw)
    y_train = y_scaler.transform(y_train_raw)

    model = build_model(
        model_class_path=config.model_class,
        input_dim=x_train.shape[1],
        output_dim=y_train.shape[1],
        model_kwargs=config.model_kwargs,
    ).to(device)
    n_params = count_parameters(model)
    if n_params > config.max_params:
        raise ValueError(
            f"model has {n_params:,} trainable parameters, exceeding --max-params={config.max_params:,}"
        )

    print(f"Dataset: {data_path}")
    print(f"Model: {config.model_class}")
    print(f"Samples: total={x.shape[0]}, train={len(train_idx)}, test={len(test_idx)}")
    print(f"Input dim: {x_train.shape[1]}; output dim: {y_train.shape[1]}; target shape: {target_shape}")
    print(f"Device: {device}; trainable parameters: {n_params:,}")

    train_dataset = TensorDataset(x_train, y_train, mask_train)
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, config.vacuum_loss_weight)
        if epoch == 1 or epoch % config.print_every == 0 or epoch == config.epochs:
            print(f"Epoch {epoch:04d}/{config.epochs}: weighted_train_loss={train_loss:.6e}")

    y_train_pred_norm = predict_in_batches(model, x_train, device, config.batch_size)
    y_test_pred_norm = predict_in_batches(model, x_test, device, config.batch_size)
    y_train_pred = y_scaler.inverse_transform(y_train_pred_norm).clamp_min(0.0)
    y_test_pred = y_scaler.inverse_transform(y_test_pred_norm).clamp_min(0.0)

    train_metrics = regression_metrics(y_train_pred, y_train_raw)
    test_metrics = regression_metrics(y_test_pred, y_test_raw)
    train_active_metrics = regression_metrics(y_train_pred, y_train_raw, mask_train)
    test_active_metrics = regression_metrics(y_test_pred, y_test_raw, mask_test)

    print("\nAccuracy:")
    print(format_metrics("Train target", train_metrics))
    print(format_metrics("Test  target", test_metrics))
    print(format_metrics("Train active cells", train_active_metrics))
    print(format_metrics("Test  active cells", test_active_metrics))

    test_sample_ids = [payload["sample_ids"][int(index)] for index in test_idx.tolist()]
    print_peak_examples(
        prediction=y_test_pred,
        target=y_test_raw,
        mask=mask_test,
        target_shape=target_shape,
        sample_ids=test_sample_ids,
        max_examples=config.show_samples,
    )

    return TrainingResult(
        model=model,
        data_path=data_path,
        target_shape=target_shape,
        device=device,
        n_params=n_params,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        train_active_metrics=train_active_metrics,
        test_active_metrics=test_active_metrics,
    )
