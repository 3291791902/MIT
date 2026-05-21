"""Example: generate inverse-training data for uniform-conductivity cuboids."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from MIT_Forward.A_distribution import ADistribution  # noqa: E402
from MIT_Forward.distribution import Cuboid  # noqa: E402
from MIT_Forward.sigma_distribution import SigmaDistribution  # noqa: E402
from MIT_Forward.utils import select_device  # noqa: E402

from gendata.generator import (  # noqa: E402
    ConductivityCase,
    DatasetConfig,
    MITForwardDataGenerator,
    SecondaryFieldConfig,
    SensorArray,
    SolveConfig,
)
from gendata.convert_forward_to_training import convert_file  # noqa: E402


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive finite number")
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def _parse_args():
    parser = argparse.ArgumentParser(description="Generate MIT inverse-training data for cuboids.")
    parser.add_argument("--output", default=str(THIS_DIR / "outputs" / "example_uniform_cuboids_raw.pt"))
    parser.add_argument(
        "--training-output",
        default=str(THIS_DIR / "outputs" / "example_uniform_cuboids_training.pt"),
        help="Pure training output written after converting the raw forward output.",
    )
    parser.add_argument("--skip-training-conversion", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=_positive_int, default=50)
    parser.add_argument("--conductivities", type=_positive_float, nargs="+", default=[500.0, 1000.0, 2000.0])
    parser.add_argument("--frequency", type=_positive_float, default=1.0e3)
    parser.add_argument("--B0", type=_positive_float, default=1.0e-3)
    parser.add_argument("--grid-size", type=_positive_int, nargs=3, default=[8, 8, 8], metavar=("NX", "NY", "NZ"))
    parser.add_argument("--coord-half-width", type=_positive_float, default=0.02)
    parser.add_argument(
        "--cuboid-size",
        type=_positive_float,
        nargs=3,
        default=[0.016, 0.012, 0.018],
        metavar=("SX", "SY", "SZ"),
    )
    parser.add_argument("--hidden-width", type=_positive_int, default=64)
    parser.add_argument("--hidden-depth", type=_positive_int, default=3)
    parser.add_argument("--batch-inside", type=_positive_int, default=64)
    parser.add_argument("--batch-boundary", type=_positive_int, default=64)
    parser.add_argument("--learning-rate", type=_positive_float, default=1.0e-3)
    parser.add_argument("--quad-order", type=_positive_int, default=2)
    parser.add_argument(
        "--measurement-mode",
        default="real_component",
        choices=[
            "real",
            "real_component",
            "complex",
            "complex_component",
            "component_plus_vector",
            "real_component_plus_vector",
        ],
    )
    parser.add_argument("--target-mode", default="full_grid", choices=["full", "full_grid", "box", "box_region"])
    parser.add_argument(
        "--target-box-bounds",
        type=_finite_float,
        nargs=6,
        default=None,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Physical bounds in meters for target_mode=box_region.",
    )
    parser.add_argument(
        "--target-box-index-ranges",
        type=_non_negative_int,
        nargs=6,
        default=None,
        metavar=("XSTART", "XSTOP", "YSTART", "YSTOP", "ZSTART", "ZSTOP"),
        help="Half-open cell index ranges for target_mode=box_region.",
    )
    parser.add_argument(
        "--training-grid-size",
        type=_positive_int,
        nargs=3,
        default=None,
        metavar=("NX", "NY", "NZ"),
        help="Conductivity grid size for converted training labels.",
    )
    parser.add_argument(
        "--save-secondary-b-vectors",
        "--save-secondary-vectors",
        dest="save_secondary_vectors",
        action="store_true",
    )
    parser.add_argument("--save-loss-history", action="store_true")
    parser.add_argument("--save-secondary-metadata", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def _cuboid_bounds(size: Sequence[float]) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    sx, sy, sz = [float(value) for value in size]
    return ((-0.5 * sx, 0.5 * sx), (-0.5 * sy, 0.5 * sy), (-0.5 * sz, 0.5 * sz))


def _make_case(
    sample_id: str,
    conductivity: float,
    coord_half_width: float,
    grid_size: Sequence[int],
    cuboid_size: Sequence[float],
    device: str,
) -> ConductivityCase:
    coord_range = (
        (-coord_half_width, coord_half_width),
        (-coord_half_width, coord_half_width),
        (-coord_half_width, coord_half_width),
    )
    sigma = SigmaDistribution(coord_range=coord_range, grid_size=tuple(grid_size), device=device)
    bounds = _cuboid_bounds(cuboid_size)
    sigma.set_conductivity_in_shape(
        Cuboid(
            corner_min=(bounds[0][0], bounds[1][0], bounds[2][0]),
            corner_max=(bounds[0][1], bounds[1][1], bounds[2][1]),
        ),
        conductivity=float(conductivity),
    )
    return ConductivityCase(
        sample_id=sample_id,
        sigma_distribution=sigma,
        metadata={
            "geometry": "axis_aligned_uniform_cuboid",
            "cuboid_bounds_m": [[float(a), float(b)] for a, b in bounds],
            "uniform_conductivity_S_per_m": float(conductivity),
        },
    )


def _default_sensors() -> SensorArray:
    # Simplified demo array: all six coils measure the z component.
    # Real inverse datasets often use multiple coil orientations.
    positions = torch.tensor(
        [
            [0.04, 0.0, 0.0],
            [-0.04, 0.0, 0.0],
            [0.0, 0.04, 0.0],
            [0.0, -0.04, 0.0],
            [0.0, 0.0, 0.04],
            [0.0, 0.0, -0.04],
        ],
        dtype=torch.float32,
    )
    directions = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return SensorArray(
        positions_m=positions,
        directions=directions,
        names=["x_plus", "x_minus", "y_plus", "y_minus", "z_plus", "z_minus"],
        metadata={
            "description": "Simplified six-sensor demo around the cuboid; all sensors are z-oriented.",
            "orientation_note": "Use additional x/y/z-oriented sensors for richer inverse-training data.",
        },
    )


def _target_bounds_from_args(values) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] | None:
    if values is None:
        return None
    return ((values[0], values[1]), (values[2], values[3]), (values[4], values[5]))


def _target_index_ranges_from_args(values) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]] | None:
    if values is None:
        return None
    return ((values[0], values[1]), (values[2], values[3]), (values[4], values[5]))


def _target_bounds_from_index_ranges(
    coord_half_width: float,
    grid_size: Sequence[int],
    index_ranges: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    bounds = []
    for axis, (start, stop) in enumerate(index_ranges):
        n_cells = int(grid_size[axis])
        if start >= stop or stop > n_cells:
            raise ValueError("--target-box-index-ranges must satisfy 0 <= start < stop <= grid size")
        cell = (2.0 * coord_half_width) / float(n_cells)
        bounds.append((-coord_half_width + start * cell, -coord_half_width + stop * cell))
    return bounds[0], bounds[1], bounds[2]


def main():
    args = _parse_args()
    if args.target_box_bounds is not None and args.target_box_index_ranges is not None:
        raise ValueError("--target-box-bounds and --target-box-index-ranges are mutually exclusive")
    if (
        args.target_mode in {"box", "box_region"}
        and args.target_box_bounds is None
        and args.target_box_index_ranges is None
    ):
        raise ValueError("--target-mode box_region requires --target-box-bounds or --target-box-index-ranges")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = select_device(args.device)
    hidden_layers = [args.hidden_width for _ in range(args.hidden_depth)]

    cases = [
        _make_case(
            sample_id=f"uniform_cuboid_sigma_{conductivity:g}",
            conductivity=conductivity,
            coord_half_width=args.coord_half_width,
            grid_size=args.grid_size,
            cuboid_size=args.cuboid_size,
            device=device,
        )
        for conductivity in args.conductivities
    ]

    A_distribution = ADistribution.from_uniform_B(B_value=(0.0, 0.0, args.B0), origin=(0.0, 0.0, 0.0), device=device)
    sensors = _default_sensors()

    solve_config = SolveConfig(
        hidden_layers_psi=hidden_layers,
        activation="silu",
        n_epochs_psi=args.epochs,
        batch_size_inside_psi=args.batch_inside,
        batch_size_boundary_psi=args.batch_boundary,
        learning_rate_psi=args.learning_rate,
        beta4=1.0,
        beta5=1.0,
        beta_gauge=1.0e-4,
        print_every=max(1, args.epochs // 5),
        verbose=not args.quiet,
    )
    secondary_config = SecondaryFieldConfig(
        quad_order=args.quad_order,
        source_chunk_size=32768,
        sensor_chunk_size=64,
    )
    dataset_config = DatasetConfig(
        measurement_mode=args.measurement_mode,
        save_secondary_B_vectors=args.save_secondary_vectors,
        save_loss_history=args.save_loss_history,
        save_secondary_metadata=args.save_secondary_metadata,
        base_seed=args.seed,
    )

    generator = MITForwardDataGenerator(
        A_distribution=A_distribution,
        frequency_hz=args.frequency,
        sensors=sensors,
        solve_config=solve_config,
        secondary_field_config=secondary_config,
        dataset_config=dataset_config,
        device=device,
        global_metadata={
            "example": "uniform_conductivity_cuboids",
            "command_note": "Raw forward data generated by gendata/example.py",
        },
    )
    payload = generator.generate(cases, args.output)

    print(f"Wrote raw forward data: {Path(args.output).resolve()}")
    print(f"  samples: {len(payload['sample_ids'])}")
    print(f"  sensor_values shape: {tuple(payload['sensor_values'].shape)}")
    print(f"  conductivity shape: {tuple(payload['conductivity'].shape)}")

    if not args.skip_training_conversion:
        target_bounds = None
        if args.target_mode in {"box", "box_region"}:
            target_bounds = _target_bounds_from_args(args.target_box_bounds)
            index_ranges = _target_index_ranges_from_args(args.target_box_index_ranges)
            if target_bounds is None and index_ranges is not None:
                target_bounds = _target_bounds_from_index_ranges(
                    args.coord_half_width,
                    args.grid_size,
                    index_ranges,
                )
        training = convert_file(
            input_path=args.output,
            output_path=args.training_output,
            target_bounds=target_bounds,
            grid_size=args.training_grid_size,
        )
        print(f"Wrote pure training data: {Path(args.training_output).resolve()}")
        print(f"  sensor_values shape: {tuple(training['sensor_values'].shape)}")
        print(f"  conductivity shape: {tuple(training['conductivity'].shape)}")


if __name__ == "__main__":
    main()
