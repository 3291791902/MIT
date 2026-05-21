"""Generate MIT inverse data with one random-location Gaussian anomaly.

Each sample uses the same axis-aligned cuboid conductor inside the same larger
vacuum box.  The cuboid has a uniform background conductivity plus one
isotropic Gaussian conductivity increase whose peak and variance are fixed and
whose center is sampled randomly.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence, Tuple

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


CoordRange3D = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]


RAW_OUTPUT_PATH = THIS_DIR / "outputs" / "single_gaussian_loc_raw.pt"
TRAINING_OUTPUT_PATH = THIS_DIR / "outputs" / "single_gaussian_loc_training.pt"
DEVICE_REQUEST = "auto"
SEED = 20260520

N_SAMPLES = 10
GRID_SIZE = (24, 24, 24)
COORD_HALF_WIDTH_M = 0.02
CUBOID_SIZE_M = (0.016, 0.012, 0.018)

BASE_CONDUCTIVITY_S_PER_M = 1000.0
GAUSSIAN_PEAK_DELTA_S_PER_M = 500.0
GAUSSIAN_STD_M = 0.003
VACUUM_CONDUCTIVITY_S_PER_M = 0.0

FREQUENCY_HZ = 1.0e3
UNIFORM_B_T = (0.0, 0.0, 1.0e-3)

SENSOR_DISTANCE_FROM_ORIGIN_M = 0.016

HIDDEN_LAYERS_PSI = (64, 64, 64)
N_EPOCHS_PSI = 100
BATCH_SIZE_INSIDE_PSI = 64
BATCH_SIZE_BOUNDARY_PSI = 64
LEARNING_RATE_PSI = 1.0e-3
QUAD_ORDER = 2

TRAINING_TARGET_BOUNDS_M: CoordRange3D = ((-0.010, 0.010), (-0.008, 0.008), (-0.011, 0.011))
TRAINING_GRID_SIZE = (16, 12, 18)


def _coord_range() -> CoordRange3D:
    h = COORD_HALF_WIDTH_M
    return ((-h, h), (-h, h), (-h, h))


def _cuboid_bounds() -> CoordRange3D:
    sx, sy, sz = CUBOID_SIZE_M
    return ((-0.5 * sx, 0.5 * sx), (-0.5 * sy, 0.5 * sy), (-0.5 * sz, 0.5 * sz))


def _cuboid() -> Cuboid:
    bounds = _cuboid_bounds()
    return Cuboid(
        corner_min=(bounds[0][0], bounds[1][0], bounds[2][0]),
        corner_max=(bounds[0][1], bounds[1][1], bounds[2][1]),
    )


def _bounds_to_list(bounds: CoordRange3D) -> list[list[float]]:
    return [[float(low), float(high)] for low, high in bounds]


def _covariance_matrix_m2() -> list[list[float]]:
    variance = GAUSSIAN_STD_M**2
    return [
        [variance, 0.0, 0.0],
        [0.0, variance, 0.0],
        [0.0, 0.0, variance],
    ]


def _validate_constants() -> None:
    if N_SAMPLES <= 0:
        raise ValueError("N_SAMPLES must be positive")
    if any(size <= 0 for size in GRID_SIZE):
        raise ValueError("GRID_SIZE values must be positive")
    if COORD_HALF_WIDTH_M <= 0.0:
        raise ValueError("COORD_HALF_WIDTH_M must be positive")
    if any(size <= 0.0 for size in CUBOID_SIZE_M):
        raise ValueError("CUBOID_SIZE_M values must be positive")
    if any(size > 2.0 * COORD_HALF_WIDTH_M for size in CUBOID_SIZE_M):
        raise ValueError("the cuboid must fit inside the vacuum coordinate range")
    if BASE_CONDUCTIVITY_S_PER_M <= 0.0:
        raise ValueError("BASE_CONDUCTIVITY_S_PER_M must be positive")
    if GAUSSIAN_PEAK_DELTA_S_PER_M <= 0.0:
        raise ValueError("GAUSSIAN_PEAK_DELTA_S_PER_M must be positive")
    if GAUSSIAN_STD_M <= 0.0:
        raise ValueError("GAUSSIAN_STD_M must be positive")
    if FREQUENCY_HZ <= 0.0:
        raise ValueError("FREQUENCY_HZ must be positive")

    cuboid_half_extent = max(0.5 * size for size in CUBOID_SIZE_M)
    if not cuboid_half_extent < SENSOR_DISTANCE_FROM_ORIGIN_M < COORD_HALF_WIDTH_M:
        raise ValueError(
            "SENSOR_DISTANCE_FROM_ORIGIN_M must place sensors outside the cuboid "
            "and inside the vacuum coordinate range"
        )


def _active_cuboid_cell_centers() -> torch.Tensor:
    probe = SigmaDistribution(coord_range=_coord_range(), grid_size=GRID_SIZE, device="cpu")
    mask = _cuboid().is_inside(probe.grid_coords)
    centers = probe.grid_coords[mask].detach().cpu()
    if centers.numel() == 0:
        raise ValueError("cuboid selects no active grid cells; increase cuboid size or grid resolution")
    return centers


def _sample_gaussian_centers(active_centers: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    selected = torch.randint(active_centers.shape[0], (N_SAMPLES,), generator=generator)
    return active_centers[selected].clone()


def _gaussian_conductivity_values(coords: torch.Tensor, center_m: torch.Tensor) -> torch.Tensor:
    center = center_m.to(device=coords.device, dtype=coords.dtype)
    rel = coords - center
    squared_radius = torch.sum(rel * rel, dim=1)
    gaussian = torch.exp(-squared_radius / (2.0 * GAUSSIAN_STD_M**2))
    return BASE_CONDUCTIVITY_S_PER_M + GAUSSIAN_PEAK_DELTA_S_PER_M * gaussian


def _make_case(sample_index: int, center_m: torch.Tensor, device: str) -> ConductivityCase:
    sigma = SigmaDistribution(coord_range=_coord_range(), grid_size=GRID_SIZE, device=device)
    cuboid_mask = _cuboid().is_inside(sigma.grid_coords).reshape(GRID_SIZE)
    center_device = center_m.to(device=device, dtype=torch.float32)

    def conductivity_func(coords: torch.Tensor) -> torch.Tensor:
        return _gaussian_conductivity_values(coords, center_device)

    sigma.set_conductivity_by_function(func=conductivity_func, region_mask=cuboid_mask)

    center_list = [float(value) for value in center_m.tolist()]
    return ConductivityCase(
        sample_id=f"single_gaussian_loc_{sample_index:04d}",
        sigma_distribution=sigma,
        metadata={
            "geometry": "axis_aligned_cuboid_with_single_isotropic_gaussian_anomaly",
            "cuboid_bounds_m": _bounds_to_list(_cuboid_bounds()),
            "base_conductivity_S_per_m": BASE_CONDUCTIVITY_S_PER_M,
            "vacuum_conductivity_S_per_m": VACUUM_CONDUCTIVITY_S_PER_M,
            "gaussian_center_m": center_list,
            "gaussian_center_sampling": "uniform_with_replacement_over_active_cuboid_cell_centers",
            "gaussian_peak_delta_S_per_m": GAUSSIAN_PEAK_DELTA_S_PER_M,
            "gaussian_peak_total_conductivity_S_per_m": (
                BASE_CONDUCTIVITY_S_PER_M + GAUSSIAN_PEAK_DELTA_S_PER_M
            ),
            "gaussian_std_m": GAUSSIAN_STD_M,
            "gaussian_variance_m2": GAUSSIAN_STD_M**2,
            "gaussian_covariance_m2": _covariance_matrix_m2(),
        },
    )


def _make_cases(device: str) -> list[ConductivityCase]:
    active_centers = _active_cuboid_cell_centers()
    sampled_centers = _sample_gaussian_centers(active_centers)
    return [_make_case(index, sampled_centers[index], device) for index in range(N_SAMPLES)]


def _make_sensors() -> SensorArray:
    r = SENSOR_DISTANCE_FROM_ORIGIN_M
    face_positions = [
        ("x_plus", (r, 0.0, 0.0)),
        ("x_minus", (-r, 0.0, 0.0)),
        ("y_plus", (0.0, r, 0.0)),
        ("y_minus", (0.0, -r, 0.0)),
        ("z_plus", (0.0, 0.0, r)),
        ("z_minus", (0.0, 0.0, -r)),
    ]
    axes = [
        ("x", (1.0, 0.0, 0.0)),
        ("y", (0.0, 1.0, 0.0)),
        ("z", (0.0, 0.0, 1.0)),
    ]

    positions = []
    directions = []
    names = []
    for face_name, position in face_positions:
        for axis_name, direction in axes:
            positions.append(position)
            directions.append(direction)
            names.append(f"{face_name}_{axis_name}")

    sensors = SensorArray(
        positions_m=torch.tensor(positions, dtype=torch.float32),
        directions=torch.tensor(directions, dtype=torch.float32),
        names=names,
        metadata={
            "description": "Six vacuum-space face positions, each measuring x/y/z components.",
            "position_radius_m": SENSOR_DISTANCE_FROM_ORIGIN_M,
            "components_per_position": ["x", "y", "z"],
        },
    )
    _validate_sensors_are_in_vacuum(sensors)
    return sensors


def _validate_sensors_are_in_vacuum(sensors: SensorArray) -> None:
    positions = sensors.positions_m
    coord_range = _coord_range()
    for axis, (low, high) in enumerate(coord_range):
        if torch.any((positions[:, axis] < low) | (positions[:, axis] > high)):
            raise ValueError("sensor positions must stay inside the vacuum coordinate range")
    if torch.any(_cuboid().is_inside(positions)):
        raise ValueError("sensor positions must be outside the conductive cuboid")


def _make_generator(device: str) -> MITForwardDataGenerator:
    A_distribution = ADistribution.from_uniform_B(
        B_value=UNIFORM_B_T,
        origin=(0.0, 0.0, 0.0),
        device=device,
    )
    solve_config = SolveConfig(
        hidden_layers_psi=HIDDEN_LAYERS_PSI,
        activation="silu",
        n_epochs_psi=N_EPOCHS_PSI,
        batch_size_inside_psi=BATCH_SIZE_INSIDE_PSI,
        batch_size_boundary_psi=BATCH_SIZE_BOUNDARY_PSI,
        learning_rate_psi=LEARNING_RATE_PSI,
        beta4=1.0,
        beta5=1.0,
        beta_gauge=1.0e-4,
        print_every=max(1, N_EPOCHS_PSI // 5),
        verbose=False,
    )
    secondary_config = SecondaryFieldConfig(
        quad_order=QUAD_ORDER,
        source_chunk_size=32768,
        sensor_chunk_size=64,
    )
    dataset_config = DatasetConfig(
        target_mode="full_grid",
        measurement_mode="real_component",
        save_secondary_B_vectors=True,
        save_loss_history=True,
        save_secondary_metadata=True,
        base_seed=SEED,
    )
    return MITForwardDataGenerator(
        A_distribution=A_distribution,
        frequency_hz=FREQUENCY_HZ,
        sensors=_make_sensors(),
        solve_config=solve_config,
        secondary_field_config=secondary_config,
        dataset_config=dataset_config,
        device=device,
        global_metadata={
            "dataset": "single_gaussian_location_randomized_cuboids",
            "script": "gendata/generate_single_gaussian_loc.py",
            "description": (
                "Same cuboid conductor in the same vacuum box for every sample; "
                "uniform background conductivity plus one fixed-variance, "
                "fixed-peak isotropic Gaussian conductivity increase with random location."
            ),
            "coord_range_m": _bounds_to_list(_coord_range()),
            "cuboid_bounds_m": _bounds_to_list(_cuboid_bounds()),
            "base_conductivity_S_per_m": BASE_CONDUCTIVITY_S_PER_M,
            "vacuum_conductivity_S_per_m": VACUUM_CONDUCTIVITY_S_PER_M,
            "gaussian_peak_delta_S_per_m": GAUSSIAN_PEAK_DELTA_S_PER_M,
            "gaussian_std_m": GAUSSIAN_STD_M,
            "gaussian_covariance_m2": _covariance_matrix_m2(),
            "center_sampling": "uniform_with_replacement_over_active_cuboid_cell_centers",
            "uniform_B_T": list(UNIFORM_B_T),
        },
    )


def main() -> None:
    _validate_constants()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = select_device(DEVICE_REQUEST)
    print(f"Device: {device}")
    print(f"Generating {N_SAMPLES} raw forward samples into {RAW_OUTPUT_PATH.resolve()}")

    cases = _make_cases(device)
    generator = _make_generator(device)
    payload = generator.generate(cases, RAW_OUTPUT_PATH)

    print(f"Wrote raw forward data: {RAW_OUTPUT_PATH.resolve()}")
    print(f"  samples: {len(payload['sample_ids'])}")
    print(f"  sensor_values shape: {tuple(payload['sensor_values'].shape)}")
    print(f"  conductivity shape: {tuple(payload['conductivity'].shape)}")

    training = convert_file(
        input_path=RAW_OUTPUT_PATH,
        output_path=TRAINING_OUTPUT_PATH,
        target_bounds=TRAINING_TARGET_BOUNDS_M,
        grid_size=TRAINING_GRID_SIZE,
    )
    print(f"Wrote pure training data: {TRAINING_OUTPUT_PATH.resolve()}")
    print(f"  sensor_values shape: {tuple(training['sensor_values'].shape)}")
    print(f"  conductivity shape: {tuple(training['conductivity'].shape)}")


if __name__ == "__main__":
    main()
