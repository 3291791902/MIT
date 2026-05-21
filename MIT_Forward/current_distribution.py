"""Cell-centered vector distribution for current density J in A/m^2."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    from .distribution import Distribution, Shape3D
except ImportError:  # pragma: no cover - script-style imports.
    from distribution import Distribution, Shape3D


class CurrentDistribution(Distribution):
    """Current-density distribution without boundary-normal tracking."""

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
            track_boundary_normals=False,
            device=device,
        )

    def set_current_in_shape(self, shape: Shape3D, current: Tuple[float, float, float]):
        """Set current density inside a voxelized shape."""
        self.set_value_in_shape(shape, current)

    def set_current_in_mask(self, mask: torch.Tensor, current: Tuple[float, float, float]):
        """Set current density inside a boolean mask."""
        self.set_value_in_mask(mask, current)

    def set_current_by_function(
        self,
        shape: Optional[Shape3D] = None,
        func=None,
        region_mask: Optional[torch.Tensor] = None,
    ):
        """Set current density from func(coords) within a shape, mask, or full grid."""
        self.set_value_by_function(shape, func, region_mask)

    def get_current_at_point(self, point: torch.Tensor) -> torch.Tensor:
        """Return nearest-cell current density at point."""
        return self.get_value_at_point(point)

    def interpolate_current(
        self,
        points: torch.Tensor,
        requires_grad: bool = False,
        out_of_bounds: str = "raise",
    ) -> torch.Tensor:
        """Return trilinearly interpolated current density with shape (N, 3)."""
        return self.interpolate(points, requires_grad, out_of_bounds=out_of_bounds)

    def get_current_magnitude_at_point(self, point: torch.Tensor) -> torch.Tensor:
        """Return current-density magnitude at point."""
        current = self.get_current_at_point(point)
        return torch.norm(current) if current.dim() == 1 else torch.norm(current, dim=1)

    def get_current_distribution(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return active cell centers and current-density values."""
        return self.get_all_points_and_values()

    def get_current_magnitude_distribution(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return active cell centers and current-density magnitudes."""
        points, current = self.get_all_points_and_values()
        return points, torch.norm(current, dim=1)
