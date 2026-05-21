"""Generic MIT forward-calculation data generation utilities.

This module intentionally treats ``MIT_Forward`` as an external forward solver
and does not modify any files inside that project.
"""

from __future__ import annotations

import datetime as _dt
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from MIT_Forward.A_distribution import ADistribution
from MIT_Forward.sigma_distribution import SigmaDistribution
from MIT_Forward.solver import EddyCurrentSolver
from MIT_Forward.utils import select_device


IndexRange3D = Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]
Bounds3D = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
FORWARD_FORMAT_NAME = "MIT_FORWARD_CALCULATION_DATA"
LEGACY_TRAINING_FORMAT_NAME = "MIT_INVERSE_TRAINING_DATA"


@dataclass
class SensorArray:
    """Fixed sensor locations and orientations.

    ``directions`` are normalized during construction.  Sensor values are the
    dot product of the secondary magnetic field with these unit directions.
    """

    positions_m: Any
    directions: Any
    names: Optional[Sequence[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        positions = torch.as_tensor(self.positions_m, dtype=torch.float32)
        directions = torch.as_tensor(self.directions, dtype=torch.float32)
        if positions.dim() != 2 or positions.shape[1] != 3:
            raise ValueError("sensor positions_m must have shape (Ns, 3)")
        if directions.shape != positions.shape:
            raise ValueError("sensor directions must have the same shape as positions_m")
        if not torch.isfinite(positions).all() or not torch.isfinite(directions).all():
            raise ValueError("sensor positions_m and directions must not contain NaN or Inf")
        norms = torch.linalg.norm(directions, dim=1)
        if torch.any(norms <= 0):
            raise ValueError("sensor directions must be non-zero vectors")
        self.positions_m = positions.detach().clone()
        self.directions = (directions / norms[:, None]).detach().clone()
        if self.names is None:
            self.names = [f"sensor_{i:04d}" for i in range(positions.shape[0])]
        else:
            self.names = list(self.names)
            if len(self.names) != positions.shape[0]:
                raise ValueError("sensor names length must match the number of sensors")

    @property
    def n_sensors(self) -> int:
        return int(self.positions_m.shape[0])

    def tensors_for_device(self, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.positions_m.to(device), self.directions.to(device)


@dataclass
class ConductivityCase:
    """One forward-calculation sample's conductivity distribution."""

    sample_id: str
    sigma_distribution: SigmaDistribution
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SolveConfig:
    """Configuration forwarded to ``EddyCurrentSolver.solve``."""

    hidden_layers_psi: Sequence[int] = field(default_factory=lambda: [64, 64, 64, 64])
    activation: str = "tanh"
    input_scale: float = 10.0
    n_epochs_psi: int = 10000
    batch_size_inside_psi: int = 256
    batch_size_boundary_psi: int = 128
    learning_rate_psi: float = 1e-3
    beta4: float = 1.0
    beta5: float = 1.0
    beta_gauge: float = 0.0
    print_every: int = 500
    verbose: bool = True
    save_models: bool = False
    model_path_psi: str = "model_psi.pt"
    use_fixed_dataset: bool = False
    fixed_dataset_inside_psi: int = 10000
    fixed_dataset_boundary_psi: int = 5000
    print_loss_components: bool = False
    weight_decay_psi: float = 0.0
    clip_grad_norm_psi: float = 0.0
    loss_scale_psi: Optional[float] = None

    def __post_init__(self):
        if len(self.hidden_layers_psi) == 0:
            raise ValueError("hidden_layers_psi must contain at least one layer")
        if any(not isinstance(width, Integral) or isinstance(width, bool) for width in self.hidden_layers_psi):
            raise TypeError("hidden_layers_psi values must be integers")
        self.hidden_layers_psi = [int(width) for width in self.hidden_layers_psi]
        if any(width <= 0 for width in self.hidden_layers_psi):
            raise ValueError("hidden_layers_psi values must be positive")
        integer_fields = {
            "n_epochs_psi": self.n_epochs_psi,
            "batch_size_inside_psi": self.batch_size_inside_psi,
            "batch_size_boundary_psi": self.batch_size_boundary_psi,
            "print_every": self.print_every,
            "fixed_dataset_inside_psi": self.fixed_dataset_inside_psi,
            "fixed_dataset_boundary_psi": self.fixed_dataset_boundary_psi,
        }
        for name, value in integer_fields.items():
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
        positive_fields = {
            "input_scale": self.input_scale,
            "batch_size_inside_psi": self.batch_size_inside_psi,
            "batch_size_boundary_psi": self.batch_size_boundary_psi,
            "learning_rate_psi": self.learning_rate_psi,
            "print_every": self.print_every,
        }
        for name, value in positive_fields.items():
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError(f"{name} must be a positive finite value")
        if self.n_epochs_psi < 0:
            raise ValueError("n_epochs_psi must be non-negative")
        if any(not math.isfinite(float(weight)) or weight < 0 for weight in (self.beta4, self.beta5, self.beta_gauge)):
            raise ValueError("loss weights must be finite and non-negative")
        if self.use_fixed_dataset and (self.fixed_dataset_inside_psi <= 0 or self.fixed_dataset_boundary_psi <= 0):
            raise ValueError("fixed dataset sizes must be positive")
        if any(
            not math.isfinite(float(value)) or value < 0
            for value in (self.weight_decay_psi, self.clip_grad_norm_psi)
        ):
            raise ValueError("weight_decay_psi and clip_grad_norm_psi must be finite and non-negative")
        if self.loss_scale_psi is not None and (
            not math.isfinite(float(self.loss_scale_psi)) or self.loss_scale_psi < 0
        ):
            raise ValueError("loss_scale_psi must be non-negative or None")

    def to_solver_kwargs(self) -> Dict[str, Any]:
        return {
            "hidden_layers_psi": list(self.hidden_layers_psi),
            "activation": self.activation,
            "input_scale": self.input_scale,
            "n_epochs_psi": self.n_epochs_psi,
            "batch_size_inside_psi": self.batch_size_inside_psi,
            "batch_size_boundary_psi": self.batch_size_boundary_psi,
            "learning_rate_psi": self.learning_rate_psi,
            "beta4": self.beta4,
            "beta5": self.beta5,
            "beta_gauge": self.beta_gauge,
            "print_every": self.print_every,
            "verbose": self.verbose,
            "save_models": self.save_models,
            "model_path_psi": self.model_path_psi,
            "use_fixed_dataset": self.use_fixed_dataset,
            "fixed_dataset_inside_psi": self.fixed_dataset_inside_psi,
            "fixed_dataset_boundary_psi": self.fixed_dataset_boundary_psi,
            "print_loss_components": self.print_loss_components,
            "weight_decay_psi": self.weight_decay_psi,
            "clip_grad_norm_psi": self.clip_grad_norm_psi,
            "loss_scale_psi": self.loss_scale_psi,
        }

    def to_metadata(self) -> Dict[str, Any]:
        return dict(self.to_solver_kwargs())


@dataclass
class SecondaryFieldConfig:
    """Configuration forwarded to ``get_secondary_B_at_points``."""

    quad_order: int = 3
    source_chunk_size: int = 65536
    sensor_chunk_size: int = 256
    min_distance: Optional[float] = None
    conductivity_threshold: float = 0.0

    def __post_init__(self):
        integer_fields = {
            "quad_order": self.quad_order,
            "source_chunk_size": self.source_chunk_size,
            "sensor_chunk_size": self.sensor_chunk_size,
        }
        for name, value in integer_fields.items():
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
        if self.quad_order < 1:
            raise ValueError("quad_order must be >= 1")
        if self.source_chunk_size < 1 or self.sensor_chunk_size < 1:
            raise ValueError("chunk sizes must be positive")
        if self.min_distance is not None and (
            not math.isfinite(float(self.min_distance)) or self.min_distance <= 0
        ):
            raise ValueError("min_distance must be a positive finite value when provided")
        if not math.isfinite(float(self.conductivity_threshold)) or self.conductivity_threshold < 0:
            raise ValueError("conductivity_threshold must be finite and non-negative")

    def to_solver_kwargs(self, return_complex: bool, return_metadata: bool) -> Dict[str, Any]:
        return {
            "quad_order": self.quad_order,
            "source_chunk_size": self.source_chunk_size,
            "sensor_chunk_size": self.sensor_chunk_size,
            "min_distance": self.min_distance,
            "conductivity_threshold": self.conductivity_threshold,
            "return_complex": return_complex,
            "return_metadata": return_metadata,
        }

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "quad_order": self.quad_order,
            "source_chunk_size": self.source_chunk_size,
            "sensor_chunk_size": self.sensor_chunk_size,
            "min_distance": self.min_distance,
            "conductivity_threshold": self.conductivity_threshold,
        }


@dataclass
class DatasetConfig:
    """Saved forward-calculation format and optional-output controls.

    ``target_*`` fields are kept for backward-compatible configuration parsing,
    but raw forward output always stores the complete conductivity grid. Use
    ``gendata.convert_forward_to_training`` to crop/resample labels for training.
    """

    target_mode: str = "full_grid"
    target_box_index_ranges: Optional[IndexRange3D] = None
    target_box_bounds_m: Optional[Bounds3D] = None
    measurement_mode: str = "real_component"
    save_secondary_B_vectors: bool = False
    save_loss_history: bool = False
    save_secondary_metadata: bool = False
    auxiliary_points_m: Optional[Any] = None
    save_auxiliary_current_density: bool = False
    save_auxiliary_primary_B: bool = False
    save_auxiliary_secondary_B: bool = False
    base_seed: Optional[int] = None

    def __post_init__(self):
        if self.target_box_index_ranges is not None and self.target_box_bounds_m is not None:
            raise ValueError("target_box_index_ranges and target_box_bounds_m are mutually exclusive")
        target_mode = self.normalized_target_mode()
        _ = self.normalized_measurement_mode()
        if (
            target_mode == "box_region"
            and self.target_box_index_ranges is None
            and self.target_box_bounds_m is None
        ):
            raise ValueError("target_mode='box_region' requires target_box_index_ranges or target_box_bounds_m")
        if self.base_seed is not None and (
            not isinstance(self.base_seed, Integral) or isinstance(self.base_seed, bool)
        ):
            raise TypeError("base_seed must be an integer or None")
        self.auxiliary_points_tensor()

    def normalized_measurement_mode(self) -> str:
        aliases = {
            "real": "real_component",
            "real_component": "real_component",
            "complex": "complex_component",
            "complex_component": "complex_component",
            "component_plus_vector": "real_component_plus_vector",
            "real_component_plus_vector": "real_component_plus_vector",
        }
        try:
            return aliases[self.measurement_mode]
        except KeyError as exc:
            allowed = ", ".join(
                (
                    "real",
                    "real_component",
                    "complex",
                    "complex_component",
                    "component_plus_vector",
                    "real_component_plus_vector",
                )
            )
            raise ValueError(f"measurement_mode must be one of: {allowed}") from exc

    def normalized_target_mode(self) -> str:
        aliases = {"full": "full_grid", "full_grid": "full_grid", "box": "box_region", "box_region": "box_region"}
        try:
            return aliases[self.target_mode]
        except KeyError as exc:
            allowed = ", ".join(sorted(aliases))
            raise ValueError(f"target_mode must be one of: {allowed}") from exc

    def auxiliary_points_tensor(self) -> Optional[torch.Tensor]:
        if self.auxiliary_points_m is None:
            return None
        points = torch.as_tensor(self.auxiliary_points_m, dtype=torch.float32)
        if points.dim() != 2 or points.shape[1] != 3:
            raise ValueError("auxiliary_points_m must have shape (Na, 3)")
        if not torch.isfinite(points).all():
            raise ValueError("auxiliary_points_m must not contain NaN or Inf")
        return points

    def to_metadata(self) -> Dict[str, Any]:
        aux_points = self.auxiliary_points_tensor()
        return {
            "target_mode": self.normalized_target_mode(),
            "target_box_index_ranges": self.target_box_index_ranges,
            "target_box_bounds_m": self.target_box_bounds_m,
            "measurement_mode": self.normalized_measurement_mode(),
            "save_secondary_B_vectors": self.save_secondary_B_vectors,
            "save_loss_history": self.save_loss_history,
            "save_secondary_metadata": self.save_secondary_metadata,
            "has_auxiliary_points": aux_points is not None,
            "save_auxiliary_current_density": self.save_auxiliary_current_density,
            "save_auxiliary_primary_B": self.save_auxiliary_primary_B,
            "save_auxiliary_secondary_B": self.save_auxiliary_secondary_B,
            "base_seed": self.base_seed,
        }


class MITForwardDataGenerator:
    """
    Generate detailed forward-calculation data by repeatedly running MIT_Forward.

    ``global_metadata`` is user-supplied dataset-level metadata.  In the saved
    payload it is stored as ``payload["global_metadata"]["user_metadata"]`` to
    distinguish it from the generator's required metadata fields.
    """

    def __init__(
        self,
        A_distribution: ADistribution,
        frequency_hz: float,
        sensors: SensorArray,
        solve_config: Optional[SolveConfig] = None,
        secondary_field_config: Optional[SecondaryFieldConfig] = None,
        dataset_config: Optional[DatasetConfig] = None,
        device: str = "cpu",
        use_gpu: bool = False,
        global_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.A_distribution = A_distribution
        self.frequency_hz = float(frequency_hz)
        if not math.isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError("frequency_hz must be a positive finite value")
        self.sensors = sensors
        self.solve_config = solve_config or SolveConfig()
        self.secondary_field_config = secondary_field_config or SecondaryFieldConfig()
        self.dataset_config = dataset_config or DatasetConfig()
        self._validate_raw_dataset_config()
        self.device = self._select_device(device, use_gpu)
        self.use_gpu = use_gpu
        self.global_metadata = global_metadata or {}

    def generate(self, conductivity_cases: Iterable[ConductivityCase], output_path: str | Path) -> Dict[str, Any]:
        cases = list(conductivity_cases)
        if not cases:
            raise ValueError("conductivity_cases must contain at least one case")

        self._validate_case_grids(cases)
        source_grid_meta = self._build_source_grid_metadata(cases[0].sigma_distribution)
        measurement_mode = self.dataset_config.normalized_measurement_mode()
        return_complex = measurement_mode == "complex_component"
        save_vectors = self.dataset_config.save_secondary_B_vectors or measurement_mode == "real_component_plus_vector"
        aux_points_cpu = self.dataset_config.auxiliary_points_tensor()
        aux_points_device = aux_points_cpu.to(self.device) if aux_points_cpu is not None else None

        sensor_values: List[torch.Tensor] = []
        conductivity_targets: List[torch.Tensor] = []
        conductivity_masks: List[torch.Tensor] = []
        sample_metadata: List[Dict[str, Any]] = []
        loss_histories: List[torch.Tensor] = []
        secondary_metadata_all: List[Dict[str, Any]] = []
        secondary_vectors: List[torch.Tensor] = []
        auxiliary_J: List[torch.Tensor] = []
        auxiliary_primary_B: List[torch.Tensor] = []
        auxiliary_secondary_B: List[torch.Tensor] = []

        sensor_positions, sensor_directions = self.sensors.tensors_for_device(self.device)

        with _preserve_torch_rng(self.dataset_config.base_seed is not None):
            for sample_index, case in enumerate(cases):
                if self.dataset_config.base_seed is not None:
                    sample_seed = int(self.dataset_config.base_seed) + sample_index
                    torch.manual_seed(sample_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(sample_seed)

                solver = EddyCurrentSolver(
                    sigma_distribution=case.sigma_distribution,
                    A_distribution=self.A_distribution,
                    frequency=self.frequency_hz,
                    device=self.device,
                    use_gpu=self.use_gpu,
                )
                solve_kwargs = self.solve_config.to_solver_kwargs()
                if solve_kwargs["save_models"]:
                    solve_kwargs["model_path_psi"] = _model_path_for_case(
                        solve_kwargs["model_path_psi"],
                        case.sample_id,
                        sample_index,
                        len(cases),
                    )
                solver.solve(**solve_kwargs)

                B_secondary, B_metadata = self._compute_secondary_field(
                    solver=solver,
                    sensor_positions=sensor_positions,
                    return_complex=return_complex,
                    return_metadata=self.dataset_config.save_secondary_metadata,
                )
                sensor_values.append(self._project_sensor_values(B_secondary, sensor_directions, measurement_mode))

                if save_vectors:
                    secondary_vectors.append(self._field_tensor_for_storage(B_secondary))

                target, target_mask = self._extract_full_conductivity(case.sigma_distribution)
                conductivity_targets.append(target)
                conductivity_masks.append(target_mask)

                metadata = {
                    "sample_id": str(case.sample_id),
                    "case_metadata": case.metadata,
                    "n_active_conductivity_cells": int(case.sigma_distribution.mask.sum().item()),
                }
                if self.dataset_config.save_loss_history:
                    history = torch.as_tensor(solver.get_training_history().get("psi_loss", []), dtype=torch.float32)
                    loss_histories.append(history.cpu())
                    metadata["psi_loss_length"] = int(history.numel())
                    metadata["psi_loss_final"] = float(history[-1].item()) if history.numel() else None
                if self.dataset_config.save_secondary_metadata:
                    secondary_metadata_all.append(B_metadata)
                sample_metadata.append(metadata)

                if aux_points_device is not None:
                    if self.dataset_config.save_auxiliary_current_density:
                        with torch.enable_grad():
                            J = solver.get_J_at_points(aux_points_device, create_graph=False)
                        auxiliary_J.append(J.detach().cpu().to(torch.float32))
                    if self.dataset_config.save_auxiliary_primary_B:
                        auxiliary_primary_B.append(
                            solver.get_primary_B_at_points(aux_points_device).detach().cpu().to(torch.float32)
                        )
                    if self.dataset_config.save_auxiliary_secondary_B:
                        B_aux = solver.get_secondary_B_at_points(
                            aux_points_device,
                            **self.secondary_field_config.to_solver_kwargs(return_complex=False, return_metadata=False),
                        )
                        auxiliary_secondary_B.append(B_aux.detach().cpu().to(torch.float32))

        payload = self._assemble_payload(
            cases=cases,
            sensor_values=sensor_values,
            conductivity_targets=conductivity_targets,
            conductivity_masks=conductivity_masks,
            sample_metadata=sample_metadata,
            source_grid_meta=source_grid_meta,
            measurement_mode=measurement_mode,
        )

        if save_vectors:
            payload["secondary_B_vectors_T"] = torch.stack(secondary_vectors, dim=0)
        if self.dataset_config.save_loss_history:
            payload["loss_history"] = loss_histories
        if self.dataset_config.save_secondary_metadata:
            payload["secondary_field_metadata"] = secondary_metadata_all
        if aux_points_cpu is not None:
            payload["auxiliary_points_m"] = aux_points_cpu
            if self.dataset_config.save_auxiliary_current_density:
                payload["auxiliary_J_A_per_m2"] = torch.stack(auxiliary_J, dim=0)
            if self.dataset_config.save_auxiliary_primary_B:
                payload["auxiliary_primary_B_T"] = torch.stack(auxiliary_primary_B, dim=0)
            if self.dataset_config.save_auxiliary_secondary_B:
                payload["auxiliary_secondary_B_T"] = torch.stack(auxiliary_secondary_B, dim=0)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, output_path)
        return payload

    def _compute_secondary_field(
        self,
        solver: EddyCurrentSolver,
        sensor_positions: torch.Tensor,
        return_complex: bool,
        return_metadata: bool,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        result = solver.get_secondary_B_at_points(
            sensor_positions,
            **self.secondary_field_config.to_solver_kwargs(
                return_complex=return_complex,
                return_metadata=return_metadata,
            ),
        )
        if not return_metadata:
            return result, {}

        metadata = dict(result)
        B_secondary = metadata.pop("B_secondary")
        compact_metadata: Dict[str, Any] = {}
        for key, value in metadata.items():
            if isinstance(value, torch.Tensor):
                compact_metadata[key] = value.detach().cpu()
            else:
                compact_metadata[key] = value
        return B_secondary, compact_metadata

    def _project_sensor_values(
        self,
        B_secondary: torch.Tensor,
        sensor_directions: torch.Tensor,
        measurement_mode: str,
    ) -> torch.Tensor:
        directions = sensor_directions.to(device=B_secondary.device, dtype=torch.float32)
        if B_secondary.is_complex():
            component = torch.sum(B_secondary * directions.to(B_secondary.dtype), dim=1)
            return torch.stack([component.real, component.imag], dim=-1).detach().cpu().to(torch.float32)
        component = torch.sum(B_secondary * directions.to(B_secondary.dtype), dim=1)
        if measurement_mode == "real_component_plus_vector":
            return component.detach().cpu().to(torch.float32)
        if measurement_mode == "real_component":
            return component.detach().cpu().to(torch.float32)
        raise ValueError(f"Unsupported measurement_mode for real B field: {measurement_mode}")

    def _field_tensor_for_storage(self, field: torch.Tensor) -> torch.Tensor:
        if field.is_complex():
            return torch.stack([field.real, field.imag], dim=-1).detach().cpu().to(torch.float32)
        return field.detach().cpu().to(torch.float32)

    def _assemble_payload(
        self,
        cases: Sequence[ConductivityCase],
        sensor_values: Sequence[torch.Tensor],
        conductivity_targets: Sequence[torch.Tensor],
        conductivity_masks: Sequence[torch.Tensor],
        sample_metadata: Sequence[Dict[str, Any]],
        source_grid_meta: Dict[str, Any],
        measurement_mode: str,
    ) -> Dict[str, Any]:
        first_sigma = cases[0].sigma_distribution
        omega = 2.0 * math.pi * self.frequency_hz
        return {
            "format_name": FORWARD_FORMAT_NAME,
            "format_version": 1,
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "global_metadata": {
                "units": {
                    "length": "m",
                    "conductivity": "S/m",
                    "magnetic_flux_density": "T",
                    "frequency": "Hz",
                    "angular_frequency": "rad/s",
                    "current_density": "A/m^2",
                },
                "frequency_Hz": self.frequency_hz,
                "omega_rad_per_s": omega,
                "coord_range_m": _coord_range_to_list(first_sigma.coord_range),
                "grid_size": list(first_sigma.grid_size),
                "cell_size_m": [float(first_sigma.dx), float(first_sigma.dy), float(first_sigma.dz)],
                "sensor_names": list(self.sensors.names),
                "sensor_positions_m": self.sensors.positions_m.detach().cpu(),
                "sensor_directions": self.sensors.directions.detach().cpu(),
                "sensor_metadata": self.sensors.metadata,
                "A_distribution": _describe_A_distribution(self.A_distribution),
                "solve_config": self.solve_config.to_metadata(),
                "secondary_field_config": self.secondary_field_config.to_metadata(),
                "dataset_config": self.dataset_config.to_metadata(),
                "source_grid": source_grid_meta,
                "target": source_grid_meta,
                "measurement_mode": measurement_mode,
                "user_metadata": self.global_metadata,
            },
            "sample_ids": [str(case.sample_id) for case in cases],
            "sensor_values": torch.stack(sensor_values, dim=0),
            "conductivity": torch.stack(conductivity_targets, dim=0),
            "conductivity_mask": torch.stack(conductivity_masks, dim=0),
            "sample_metadata": list(sample_metadata),
        }

    def _build_source_grid_metadata(self, sigma: SigmaDistribution) -> Dict[str, Any]:
        return {
            "target_mode": "full_grid",
            "shape": list(sigma.grid_size),
            "index_ranges": [[0, int(sigma.nx)], [0, int(sigma.ny)], [0, int(sigma.nz)]],
            "bounds_m": _coord_range_to_list(sigma.coord_range),
        }

    def _extract_full_conductivity(self, sigma: SigmaDistribution) -> Tuple[torch.Tensor, torch.Tensor]:
        data = sigma.data.detach().cpu().to(torch.float32)
        mask = sigma.mask.detach().cpu().to(torch.bool)
        return data, mask

    def _validate_case_grids(self, cases: Sequence[ConductivityCase]) -> None:
        first = cases[0].sigma_distribution
        reference_range = _coord_range_to_list(first.coord_range)
        reference_grid = tuple(first.grid_size)
        for case in cases:
            sigma = case.sigma_distribution
            if tuple(sigma.grid_size) != reference_grid:
                raise ValueError("all conductivity cases must share the same grid_size")
            if _coord_range_to_list(sigma.coord_range) != reference_range:
                raise ValueError("all conductivity cases must share the same coord_range")
            if int(sigma.mask.sum().item()) == 0:
                raise ValueError(f"conductivity case {case.sample_id!r} has no active cells")

    def _validate_raw_dataset_config(self) -> None:
        if (
            self.dataset_config.normalized_target_mode() != "full_grid"
            or self.dataset_config.target_box_index_ranges is not None
            or self.dataset_config.target_box_bounds_m is not None
        ):
            raise ValueError(
                "MITForwardDataGenerator writes full-grid raw forward data only; "
                "use gendata/convert_forward_to_training.py to crop or resample training labels"
            )

    def _select_device(self, requested: str, use_gpu: bool) -> str:
        return select_device(requested, use_gpu=use_gpu)


@contextmanager
def _preserve_torch_rng(enabled: bool):
    if not enabled:
        yield
        return
    cpu_state = torch.random.get_rng_state()
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_states)


def _coord_range_to_list(coord_range) -> List[List[float]]:
    return [[float(axis_range[0]), float(axis_range[1])] for axis_range in coord_range]


def _describe_A_distribution(A_distribution: ADistribution) -> Dict[str, Any]:
    mode = getattr(A_distribution, "mode", None)
    info: Dict[str, Any] = {"mode": mode}
    if mode == "uniform_B":
        if A_distribution.B_value is not None:
            info["B_value_T"] = A_distribution.B_value.detach().cpu().tolist()
        if A_distribution.origin is not None:
            info["origin_m"] = A_distribution.origin.detach().cpu().tolist()
    elif mode == "grid" and getattr(A_distribution, "grid_distribution", None) is not None:
        grid = A_distribution.grid_distribution
        info["coord_range_m"] = _coord_range_to_list(grid.coord_range)
        info["grid_size"] = list(grid.grid_size)
        info["data_serialized"] = False
        info["mask_serialized"] = False
    elif mode == "function":
        info["metadata"] = dict(getattr(A_distribution, "metadata", {}) or {})
        info["callable_serialized"] = False
    else:
        info["metadata"] = dict(getattr(A_distribution, "metadata", {}) or {})
    return info


def _safe_path_token(value: str) -> str:
    token = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value))
    return token or "sample"


def _model_path_for_case(path_template: str, sample_id: str, sample_index: int, n_cases: int) -> str:
    if not path_template:
        raise ValueError("model_path_psi must not be empty when save_models=True")
    if "{sample_id}" in path_template or "{sample_index}" in path_template:
        path = path_template.replace("{sample_id}", _safe_path_token(sample_id))
        return path.replace("{sample_index}", str(sample_index))
    if n_cases <= 1:
        return path_template
    path = Path(path_template)
    return str(path.with_name(f"{path.stem}_{sample_index:04d}_{_safe_path_token(sample_id)}{path.suffix}"))


