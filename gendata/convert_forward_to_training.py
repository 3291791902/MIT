"""Convert MIT forward-calculation data into pure inverse-training tensors."""

from __future__ import annotations

import argparse
import math
import sys
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import torch


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gendata.generator import FORWARD_FORMAT_NAME, LEGACY_TRAINING_FORMAT_NAME  # noqa: E402


Bounds3D = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
GridSize3D = Tuple[int, int, int]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert detailed MIT forward-calculation data, or legacy inverse data, "
            "to pure training data containing only sensor_values and conductivity."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Input .pt data file.")
    parser.add_argument("--output", required=True, type=Path, help="Output pure training .pt file.")
    parser.add_argument(
        "--target-bounds",
        type=_finite_float,
        nargs=6,
        default=None,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Physical cuboid bounds in meters for the saved conductivity label.",
    )
    parser.add_argument(
        "--grid-size",
        type=_positive_int,
        nargs=3,
        default=None,
        metavar=("NX", "NY", "NZ"),
        help="Target conductivity grid size. Defaults to the input conductivity grid size.",
    )
    return parser.parse_args()


def convert_file(
    input_path: str | Path,
    output_path: str | Path,
    target_bounds: Bounds3D | Sequence[float] | None = None,
    grid_size: GridSize3D | Sequence[int] | None = None,
) -> Dict[str, torch.Tensor]:
    payload = torch.load(input_path, map_location="cpu", weights_only=False)
    training = convert_payload_to_training(payload, target_bounds=target_bounds, grid_size=grid_size)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(training, output_path)
    return training


def convert_payload_to_training(
    payload: Dict[str, Any],
    target_bounds: Bounds3D | Sequence[float] | None = None,
    grid_size: GridSize3D | Sequence[int] | None = None,
) -> Dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise TypeError("input file must contain a dictionary")
    _validate_source_format(payload)

    sensor_values = _required_tensor(payload, "sensor_values").detach().cpu().to(torch.float32)
    conductivity = _required_tensor(payload, "conductivity").detach().cpu().to(torch.float32)
    conductivity = _normalize_conductivity_tensor(payload, conductivity)
    if sensor_values.shape[0] != conductivity.shape[0]:
        raise ValueError("sensor_values and conductivity must have the same sample count")
    if not torch.isfinite(sensor_values).all():
        raise ValueError("sensor_values contains NaN or Inf")
    if not torch.isfinite(conductivity).all():
        raise ValueError("conductivity contains NaN or Inf")

    source_bounds, source_grid_size = _source_grid(payload, conductivity)
    resolved_bounds = _normalize_bounds(target_bounds) if target_bounds is not None else source_bounds
    resolved_grid_size = _normalize_grid_size(grid_size) if grid_size is not None else source_grid_size
    if resolved_bounds is None:
        if grid_size is not None:
            raise ValueError("grid_size conversion requires source grid metadata")
        converted_conductivity = conductivity.contiguous()
    else:
        _validate_target_bounds(source_bounds, resolved_bounds)
        if source_bounds == resolved_bounds and source_grid_size == resolved_grid_size:
            converted_conductivity = conductivity.contiguous()
        else:
            converted_conductivity = resample_conductivity(
                conductivity=conductivity,
                source_bounds=source_bounds,
                target_bounds=resolved_bounds,
                grid_size=resolved_grid_size,
            )

    return {
        "sensor_values": sensor_values.contiguous(),
        "conductivity": converted_conductivity.contiguous(),
    }


def resample_conductivity(
    conductivity: torch.Tensor,
    source_bounds: Bounds3D,
    target_bounds: Bounds3D,
    grid_size: GridSize3D,
) -> torch.Tensor:
    if conductivity.dim() != 4:
        raise ValueError("conductivity must have shape [N, nx, ny, nz]")
    points = _cell_centers(target_bounds, grid_size)
    x0, x1, wx = _axis_interp(points[:, 0], source_bounds[0], conductivity.shape[1])
    y0, y1, wy = _axis_interp(points[:, 1], source_bounds[1], conductivity.shape[2])
    z0, z1, wz = _axis_interp(points[:, 2], source_bounds[2], conductivity.shape[3])

    wx = wx.unsqueeze(0)
    wy = wy.unsqueeze(0)
    wz = wz.unsqueeze(0)
    c000 = conductivity[:, x0, y0, z0]
    c001 = conductivity[:, x0, y0, z1]
    c010 = conductivity[:, x0, y1, z0]
    c011 = conductivity[:, x0, y1, z1]
    c100 = conductivity[:, x1, y0, z0]
    c101 = conductivity[:, x1, y0, z1]
    c110 = conductivity[:, x1, y1, z0]
    c111 = conductivity[:, x1, y1, z1]

    c00 = c000 * (1.0 - wx) + c100 * wx
    c01 = c001 * (1.0 - wx) + c101 * wx
    c10 = c010 * (1.0 - wx) + c110 * wx
    c11 = c011 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c10 * wy
    c1 = c01 * (1.0 - wy) + c11 * wy
    values = c0 * (1.0 - wz) + c1 * wz
    return values.reshape(conductivity.shape[0], *grid_size).to(torch.float32)


def _validate_source_format(payload: Dict[str, Any]) -> None:
    format_name = payload.get("format_name")
    if format_name in {None, FORWARD_FORMAT_NAME, LEGACY_TRAINING_FORMAT_NAME}:
        return
    raise ValueError(f"unsupported input format_name: {format_name!r}")


def _required_tensor(payload: Dict[str, Any], key: str) -> torch.Tensor:
    try:
        value = payload[key]
    except KeyError as exc:
        raise KeyError(f"input payload is missing required key {key!r}") from exc
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{key} must be a torch.Tensor")
    return value


def _normalize_conductivity_tensor(payload: Dict[str, Any], conductivity: torch.Tensor) -> torch.Tensor:
    if conductivity.dim() == 4:
        return conductivity
    if payload.get("format_name") == LEGACY_TRAINING_FORMAT_NAME and conductivity.dim() == 2:
        grid_size = _metadata_grid_size(payload)
        if grid_size is None:
            raise ValueError(
                "legacy flattened conductivity with shape [N, nx*ny*nz] requires "
                "global_metadata grid_size or source_grid/target shape"
            )
        n_cells = math.prod(grid_size)
        if conductivity.shape[1] != n_cells:
            raise ValueError(
                "legacy flattened conductivity length does not match metadata grid size: "
                f"{conductivity.shape[1]} != {n_cells}"
            )
        return conductivity.reshape(conductivity.shape[0], *grid_size)
    raise ValueError(
        "conductivity must have shape [N, nx, ny, nz]; legacy MIT_INVERSE_TRAINING_DATA "
        "may also use flattened shape [N, nx*ny*nz] when grid metadata is present"
    )


def _metadata_grid_size(payload: Dict[str, Any]) -> GridSize3D | None:
    metadata = payload.get("global_metadata")
    if not isinstance(metadata, dict):
        return None
    for key in ("source_grid", "target"):
        grid_meta = metadata.get(key)
        if isinstance(grid_meta, dict) and "shape" in grid_meta:
            return _normalize_grid_size(grid_meta["shape"])
    if "grid_size" in metadata:
        return _normalize_grid_size(metadata["grid_size"])
    return None


def _source_grid(payload: Dict[str, Any], conductivity: torch.Tensor) -> Tuple[Bounds3D | None, GridSize3D]:
    metadata = payload.get("global_metadata")
    if not isinstance(metadata, dict):
        return None, _shape_grid_size(conductivity)

    for key in ("source_grid", "target"):
        grid_meta = metadata.get(key)
        if isinstance(grid_meta, dict) and "bounds_m" in grid_meta:
            bounds = _normalize_bounds(grid_meta["bounds_m"])
            shape = grid_meta.get("shape", conductivity.shape[1:])
            grid_size = _normalize_grid_size(shape)
            _validate_metadata_grid_size(grid_size, conductivity)
            return bounds, grid_size

    if "coord_range_m" in metadata:
        return _normalize_bounds(metadata["coord_range_m"]), _shape_grid_size(conductivity)
    return None, _shape_grid_size(conductivity)


def _validate_metadata_grid_size(grid_size: GridSize3D, conductivity: torch.Tensor) -> None:
    actual = _shape_grid_size(conductivity)
    if grid_size != actual:
        raise ValueError(f"metadata grid size {grid_size} does not match conductivity shape {actual}")


def _shape_grid_size(conductivity: torch.Tensor) -> GridSize3D:
    return tuple(int(dim) for dim in conductivity.shape[1:4])  # type: ignore[return-value]


def _normalize_grid_size(values: Sequence[int]) -> GridSize3D:
    if len(values) != 3:
        raise ValueError("grid_size must contain three dimensions")
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in values):
        raise TypeError("grid_size must contain integer values")
    result = tuple(int(value) for value in values)
    if any(value <= 0 for value in result):
        raise ValueError("grid_size dimensions must be positive")
    return result  # type: ignore[return-value]


def _normalize_bounds(values: Bounds3D | Sequence[float]) -> Bounds3D:
    if len(values) == 6 and not isinstance(values[0], (list, tuple)):
        flat = [float(value) for value in values]  # type: ignore[arg-type]
        bounds = ((flat[0], flat[1]), (flat[2], flat[3]), (flat[4], flat[5]))
    elif len(values) == 3:
        bounds = tuple((float(pair[0]), float(pair[1])) for pair in values)  # type: ignore[index]
    else:
        raise ValueError("bounds must be six floats or three (min, max) pairs")
    for axis, (low, high) in enumerate(bounds):
        if not math.isfinite(low) or not math.isfinite(high) or low >= high:
            raise ValueError(f"bounds axis {axis} must satisfy finite low < high")
    return bounds  # type: ignore[return-value]


def _validate_target_bounds(source_bounds: Bounds3D | None, target_bounds: Bounds3D) -> None:
    if source_bounds is None:
        raise ValueError("target-bounds conversion requires source grid metadata")
    for axis, ((src_low, src_high), (dst_low, dst_high)) in enumerate(zip(source_bounds, target_bounds)):
        if dst_low < src_low or dst_high > src_high:
            raise ValueError(f"target bounds on axis {axis} must stay inside the source bounds")


def _cell_centers(bounds: Bounds3D, grid_size: GridSize3D) -> torch.Tensor:
    axes = []
    for (low, high), n_cells in zip(bounds, grid_size):
        cell = (high - low) / float(n_cells)
        axes.append(torch.linspace(low + 0.5 * cell, high - 0.5 * cell, n_cells, dtype=torch.float32))
    grid = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([axis.reshape(-1) for axis in grid], dim=1)


def _axis_interp(coords: torch.Tensor, bounds: Tuple[float, float], n_cells: int):
    low, high = bounds
    cell = (high - low) / float(n_cells)
    fractional = (coords - low) / cell - 0.5
    i0 = torch.floor(fractional).to(torch.long)
    i1 = i0 + 1
    i0 = torch.clamp(i0, 0, n_cells - 1)
    i1 = torch.clamp(i1, 0, n_cells - 1)
    weight = torch.clamp(fractional - i0.to(torch.float32), 0.0, 1.0)
    return i0, i1, weight


def main() -> None:
    args = _parse_args()
    target_bounds = _normalize_bounds(args.target_bounds) if args.target_bounds is not None else None
    grid_size = _normalize_grid_size(args.grid_size) if args.grid_size is not None else None
    payload = convert_file(args.input, args.output, target_bounds=target_bounds, grid_size=grid_size)
    print(f"Wrote training data: {args.output.resolve()}")
    print(f"  sensor_values shape: {tuple(payload['sensor_values'].shape)}")
    print(f"  conductivity shape: {tuple(payload['conductivity'].shape)}")


if __name__ == "__main__":
    main()
