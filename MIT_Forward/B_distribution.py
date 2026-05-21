"""Cell-centered vector distribution for magnetic flux density B in T."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    from .distribution import Distribution, Shape3D
except ImportError:  # pragma: no cover - script-style imports.
    from distribution import Distribution, Shape3D


class BDistribution(Distribution):
    """Magnetic-field distribution with optional boundary-normal tracking."""

    def __init__(
        self,
        coord_range: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        grid_size: Tuple[int, int, int],
        device: str = "cpu",
    ):
        super().__init__(
            coord_range=coord_range,
            grid_size=grid_size,
            is_vector=True,
            track_boundary_normals=True,
            device=device,
        )

    def set_B_in_shape(self, shape: Shape3D, B: Tuple[float, float, float]):
        """Set B inside a voxelized shape."""
        self.set_value_in_shape(shape, B)

    def set_B_in_mask(self, mask: torch.Tensor, B: Tuple[float, float, float]):
        """Set B inside a boolean mask."""
        self.set_value_in_mask(mask, B)

    def set_B_by_function(
        self,
        shape: Optional[Shape3D] = None,
        func=None,
        region_mask: Optional[torch.Tensor] = None,
    ):
        """Set B values from func(coords) within a shape, mask, or the full grid."""
        self.set_value_by_function(shape, func, region_mask)

    def set_uniform_B_in_region(
        self,
        B: Tuple[float, float, float],
        region_mask: Optional[torch.Tensor] = None,
    ):
        """Set a constant B vector in region_mask or across the full grid."""
        if region_mask is None:
            region_mask = torch.ones(self.grid_size, dtype=torch.bool, device=self.device)
        self.set_value_in_mask(region_mask, B)

    def set_B_by_function_in_region(self, func, region_mask: Optional[torch.Tensor] = None):
        """Set B from func(coords) in region_mask or across the full grid."""
        if region_mask is None:
            region_mask = torch.ones(self.grid_size, dtype=torch.bool, device=self.device)
        self.set_value_by_function(None, func, region_mask)

    def get_B_at_point(self, point: torch.Tensor) -> torch.Tensor:
        """Return nearest-cell B at point."""
        return self.get_value_at_point(point)

    def interpolate_B(
        self,
        points: torch.Tensor,
        requires_grad: bool = False,
        out_of_bounds: str = "raise",
    ) -> torch.Tensor:
        """Return trilinearly interpolated B values with shape (N, 3)."""
        return self.interpolate(points, requires_grad, out_of_bounds=out_of_bounds)

    def get_boundary_points_and_normals(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return super().get_boundary_points_and_normals()

    def get_B_distribution(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return active cell centers and B values."""
        return self.get_all_points_and_values()

    def get_inside_points(self) -> torch.Tensor:
        """Return active cell centers."""
        return super().get_inside_points()

    def sample_inside_points(
        self,
        n_points: int,
        avoid_boundary: bool = False,
        margin: float = 0.0,
        allow_repeat: bool = False,
    ) -> torch.Tensor:
        """Sample random points from active cells."""
        return super().sample_inside_points(
            n_points,
            avoid_boundary=avoid_boundary,
            margin=margin,
            allow_repeat=allow_repeat,
        )

    def _filter_sample_indices(self, indices: torch.Tensor, avoid_boundary: bool, margin: float) -> torch.Tensor:
        return super()._filter_sample_indices(indices, avoid_boundary, margin)

    def sample_boundary_points(
        self,
        n_points: int,
        jitter: bool = False,
        allow_repeat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample boundary cell centers and their outward normals."""
        return super().sample_boundary_points(n_points, jitter=jitter, allow_repeat=allow_repeat)
