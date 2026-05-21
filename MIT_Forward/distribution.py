"""
Cell-centered 3D distributions and simple voxelized geometry helpers.

Distribution stores scalar or vector data on a regular grid.  Grid values live
at cell centers, while coord_range describes the physical bounding box in m.
Interpolation is trilinear over cell-centered values and raises on
out-of-bounds points by default.
"""

from __future__ import annotations

import math
from numbers import Integral
from abc import ABC, abstractmethod
from typing import Callable, Optional, Tuple, Union

import torch


class Shape3D(ABC):
    """Abstract base class for voxelizable 3D shapes."""

    @abstractmethod
    def is_inside(self, points: torch.Tensor) -> torch.Tensor:
        """Return a boolean mask indicating whether each point is inside the shape."""

    @abstractmethod
    def get_surface_points_and_normals(
        self,
        grid_coords: torch.Tensor,
        cell_size: Tuple[float, float, float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return approximate surface points and outward normals on the grid."""


class Sphere(Shape3D):
    """Sphere defined by center and radius."""

    def __init__(self, center: Tuple[float, float, float], radius: float):
        if not math.isfinite(float(radius)) or float(radius) <= 0:
            raise ValueError("radius must be a positive finite value")
        self.center = torch.tensor(center, dtype=torch.float32)
        self.radius = float(radius)

    def is_inside(self, points: torch.Tensor) -> torch.Tensor:
        diff = points - self.center.to(points.device, points.dtype)
        return torch.sum(diff ** 2, dim=1) <= self.radius ** 2

    def get_surface_points_and_normals(
        self,
        grid_coords: torch.Tensor,
        cell_size: Tuple[float, float, float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = grid_coords.device
        center = self.center.to(device, grid_coords.dtype)
        boundary_mask = _boundary_mask_from_shape(self, grid_coords, cell_size)
        boundary_points = grid_coords[boundary_mask]
        if len(boundary_points) == 0:
            return boundary_points, torch.zeros((0, 3), device=device, dtype=grid_coords.dtype)
        normals = boundary_points - center
        normals = _normalize_normals(normals)
        return boundary_points, normals


class Ellipsoid(Shape3D):
    """Axis-aligned ellipsoid defined by center and semi-axis lengths."""

    def __init__(
        self,
        center: Tuple[float, float, float],
        semi_axes: Tuple[float, float, float],
    ):
        if any(not math.isfinite(float(axis)) or float(axis) <= 0 for axis in semi_axes):
            raise ValueError("semi_axes must contain positive finite values")
        self.center = torch.tensor(center, dtype=torch.float32)
        self.semi_axes = torch.tensor(semi_axes, dtype=torch.float32)

    def is_inside(self, points: torch.Tensor) -> torch.Tensor:
        center = self.center.to(points.device, points.dtype)
        semi_axes = self.semi_axes.to(points.device, points.dtype)
        normalized = (points - center) / semi_axes
        return torch.sum(normalized ** 2, dim=1) <= 1.0

    def get_surface_points_and_normals(
        self,
        grid_coords: torch.Tensor,
        cell_size: Tuple[float, float, float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = grid_coords.device
        center = self.center.to(device, grid_coords.dtype)
        semi_axes = self.semi_axes.to(device, grid_coords.dtype)
        boundary_mask = _boundary_mask_from_shape(self, grid_coords, cell_size)
        boundary_points = grid_coords[boundary_mask]
        if len(boundary_points) == 0:
            return boundary_points, torch.zeros((0, 3), device=device, dtype=grid_coords.dtype)
        normals = (boundary_points - center) / (semi_axes ** 2)
        normals = _normalize_normals(normals)
        return boundary_points, normals


class Cuboid(Shape3D):
    """Axis-aligned cuboid defined by opposite corners."""

    def __init__(
        self,
        corner_min: Tuple[float, float, float],
        corner_max: Tuple[float, float, float],
    ):
        if any(not math.isfinite(float(value)) for value in (*corner_min, *corner_max)):
            raise ValueError("cuboid corners must contain finite values")
        if any(float(a) >= float(b) for a, b in zip(corner_min, corner_max)):
            raise ValueError("corner_min must be strictly less than corner_max on every axis")
        self.corner_min = torch.tensor(corner_min, dtype=torch.float32)
        self.corner_max = torch.tensor(corner_max, dtype=torch.float32)

    def is_inside(self, points: torch.Tensor) -> torch.Tensor:
        corner_min = self.corner_min.to(points.device, points.dtype)
        corner_max = self.corner_max.to(points.device, points.dtype)
        return torch.all(points >= corner_min, dim=1) & torch.all(points <= corner_max, dim=1)

    def get_surface_points_and_normals(
        self,
        grid_coords: torch.Tensor,
        cell_size: Tuple[float, float, float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = grid_coords.device
        dtype = grid_coords.dtype
        corner_min = self.corner_min.to(device, dtype)
        corner_max = self.corner_max.to(device, dtype)
        dx, dy, dz = cell_size

        boundary_mask = _boundary_mask_from_shape(self, grid_coords, cell_size)
        boundary_points = grid_coords[boundary_mask]
        if len(boundary_points) == 0:
            return boundary_points, torch.zeros((0, 3), device=device, dtype=dtype)

        normals = torch.zeros_like(boundary_points)
        tol = torch.tensor([dx, dy, dz], device=device, dtype=dtype)
        for axis in range(3):
            normals[:, axis] = torch.where(
                torch.abs(boundary_points[:, axis] - corner_min[axis]) < tol[axis],
                torch.tensor(-1.0, device=device, dtype=dtype),
                normals[:, axis],
            )
            normals[:, axis] = torch.where(
                torch.abs(boundary_points[:, axis] - corner_max[axis]) < tol[axis],
                torch.tensor(1.0, device=device, dtype=dtype),
                normals[:, axis],
            )
        normals = _normalize_normals(normals)
        return boundary_points, normals


class Cylinder(Shape3D):
    """Axis-aligned cylinder with selectable x, y, or z axis."""

    def __init__(
        self,
        center: Tuple[float, float, float],
        radius: float,
        height: float,
        axis: str = "z",
    ):
        if not math.isfinite(float(radius)) or float(radius) <= 0:
            raise ValueError("radius must be a positive finite value")
        if not math.isfinite(float(height)) or float(height) <= 0:
            raise ValueError("height must be a positive finite value")
        self.center = torch.tensor(center, dtype=torch.float32)
        self.radius = float(radius)
        self.height = float(height)
        self.axis = axis.lower()
        if self.axis not in {"x", "y", "z"}:
            raise ValueError("axis must be 'x', 'y', or 'z'")

    def is_inside(self, points: torch.Tensor) -> torch.Tensor:
        center = self.center.to(points.device, points.dtype)
        diff = points - center
        if self.axis == "z":
            radial_dist = torch.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2)
            axial_check = torch.abs(diff[:, 2]) <= self.height / 2
        elif self.axis == "y":
            radial_dist = torch.sqrt(diff[:, 0] ** 2 + diff[:, 2] ** 2)
            axial_check = torch.abs(diff[:, 1]) <= self.height / 2
        else:
            radial_dist = torch.sqrt(diff[:, 1] ** 2 + diff[:, 2] ** 2)
            axial_check = torch.abs(diff[:, 0]) <= self.height / 2
        return (radial_dist <= self.radius) & axial_check

    def get_surface_points_and_normals(
        self,
        grid_coords: torch.Tensor,
        cell_size: Tuple[float, float, float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = grid_coords.device
        dtype = grid_coords.dtype
        center = self.center.to(device, dtype)
        dx, dy, dz = cell_size
        boundary_mask = _boundary_mask_from_shape(self, grid_coords, cell_size)
        boundary_points = grid_coords[boundary_mask]
        if len(boundary_points) == 0:
            return boundary_points, torch.zeros((0, 3), device=device, dtype=dtype)

        normals = torch.zeros_like(boundary_points)
        diff = boundary_points - center
        eps = torch.finfo(dtype).eps
        if self.axis == "z":
            radial_dist = torch.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2)
            side = radial_dist > self.radius - max(dx, dy)
            normals[side, 0] = diff[side, 0] / (radial_dist[side] + eps)
            normals[side, 1] = diff[side, 1] / (radial_dist[side] + eps)
            cap = torch.abs(diff[:, 2]) > self.height / 2 - dz
            normals[cap, 2] = torch.sign(diff[cap, 2])
        elif self.axis == "y":
            radial_dist = torch.sqrt(diff[:, 0] ** 2 + diff[:, 2] ** 2)
            side = radial_dist > self.radius - max(dx, dz)
            normals[side, 0] = diff[side, 0] / (radial_dist[side] + eps)
            normals[side, 2] = diff[side, 2] / (radial_dist[side] + eps)
            cap = torch.abs(diff[:, 1]) > self.height / 2 - dy
            normals[cap, 1] = torch.sign(diff[cap, 1])
        else:
            radial_dist = torch.sqrt(diff[:, 1] ** 2 + diff[:, 2] ** 2)
            side = radial_dist > self.radius - max(dy, dz)
            normals[side, 1] = diff[side, 1] / (radial_dist[side] + eps)
            normals[side, 2] = diff[side, 2] / (radial_dist[side] + eps)
            cap = torch.abs(diff[:, 0]) > self.height / 2 - dx
            normals[cap, 0] = torch.sign(diff[cap, 0])
        normals = _normalize_normals(normals)
        return boundary_points, normals


def _normalize_normals(normals: torch.Tensor) -> torch.Tensor:
    """Normalize normal vectors and replace degenerate rows with +x."""
    if normals.numel() == 0:
        return normals
    norms = torch.norm(normals, dim=1, keepdim=True)
    normalized = normals / torch.clamp(norms, min=1e-10)
    degenerate = norms.squeeze(-1) <= 1e-10
    if torch.any(degenerate):
        normalized[degenerate] = torch.tensor([1.0, 0.0, 0.0], device=normals.device, dtype=normals.dtype)
    return normalized


def _boundary_mask_from_shape(
    shape: Shape3D,
    grid_coords: torch.Tensor,
    cell_size: Tuple[float, float, float],
) -> torch.Tensor:
    """Approximate shape boundary by checking a six-neighbor stencil."""
    inside = shape.is_inside(grid_coords)
    if len(grid_coords) < 2:
        return inside
    unique_x = torch.unique(grid_coords[:, 0])
    unique_y = torch.unique(grid_coords[:, 1])
    unique_z = torch.unique(grid_coords[:, 2])
    dx = torch.min(torch.diff(unique_x)).item() if len(unique_x) > 1 else float(cell_size[0])
    dy = torch.min(torch.diff(unique_y)).item() if len(unique_y) > 1 else float(cell_size[1])
    dz = torch.min(torch.diff(unique_z)).item() if len(unique_z) > 1 else float(cell_size[2])
    offsets = torch.tensor(
        [[dx, 0, 0], [-dx, 0, 0], [0, dy, 0], [0, -dy, 0], [0, 0, dz], [0, 0, -dz]],
        dtype=grid_coords.dtype,
        device=grid_coords.device,
    )
    boundary_mask = torch.zeros(len(grid_coords), dtype=torch.bool, device=grid_coords.device)
    for offset in offsets:
        neighbor_inside = shape.is_inside(grid_coords + offset)
        boundary_mask |= inside & ~neighbor_inside
    return boundary_mask


class Distribution:
    """Regular cell-centered scalar or vector distribution."""

    def __init__(
        self,
        coord_range: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        grid_size: Tuple[int, int, int],
        is_vector: bool = False,
        track_boundary_normals: bool = False,
        device: str = "cpu",
    ):
        if len(coord_range) != 3:
            raise ValueError("coord_range must contain three (min, max) ranges")
        if len(grid_size) != 3:
            raise ValueError("grid_size must contain three dimensions")
        if not all(isinstance(g, Integral) and not isinstance(g, bool) for g in grid_size):
            raise TypeError("grid_size must contain integer values")
        grid_size = tuple(int(g) for g in grid_size)
        if any(g <= 0 for g in grid_size):
            raise ValueError("grid_size must be positive in all dimensions")
        normalized_range = []
        for axis, bounds in enumerate(coord_range):
            if len(bounds) != 2:
                raise ValueError("each coord_range entry must be a (min, max) pair")
            lower = float(bounds[0])
            upper = float(bounds[1])
            if not math.isfinite(lower) or not math.isfinite(upper) or not lower < upper:
                raise ValueError(f"coord_range axis {axis} must contain finite values with min < max")
            normalized_range.append((lower, upper))

        self.coord_range = tuple(normalized_range)
        self.grid_size = grid_size
        self.is_vector = is_vector
        self.track_boundary_normals = track_boundary_normals
        self.device = device

        (self.x_min, self.x_max), (self.y_min, self.y_max), (self.z_min, self.z_max) = self.coord_range
        self.nx, self.ny, self.nz = grid_size
        self.dx = (self.x_max - self.x_min) / self.nx
        self.dy = (self.y_max - self.y_min) / self.ny
        self.dz = (self.z_max - self.z_min) / self.nz
        self.cell_size = (self.dx, self.dy, self.dz)

        data_shape = (self.nx, self.ny, self.nz, 3) if is_vector else (self.nx, self.ny, self.nz)
        self.data = torch.zeros(data_shape, dtype=torch.float32, device=device)
        self.mask = torch.zeros((self.nx, self.ny, self.nz), dtype=torch.bool, device=device)

        if track_boundary_normals:
            self.boundary_normals = torch.zeros((self.nx, self.ny, self.nz, 3), dtype=torch.float32, device=device)
            self.boundary_mask = torch.zeros((self.nx, self.ny, self.nz), dtype=torch.bool, device=device)
            self.boundary_face_indices = torch.zeros((0, 3), dtype=torch.long, device=device)
            self.boundary_face_normals = torch.zeros((0, 3), dtype=torch.float32, device=device)
        else:
            self.boundary_normals = None
            self.boundary_mask = None
            self.boundary_face_indices = None
            self.boundary_face_normals = None

        x = torch.linspace(self.x_min + self.dx / 2, self.x_max - self.dx / 2, self.nx, device=device)
        y = torch.linspace(self.y_min + self.dy / 2, self.y_max - self.dy / 2, self.ny, device=device)
        z = torch.linspace(self.z_min + self.dz / 2, self.z_max - self.dz / 2, self.nz, device=device)
        self.grid_x, self.grid_y, self.grid_z = torch.meshgrid(x, y, z, indexing="ij")
        self.grid_coords = torch.stack([self.grid_x.flatten(), self.grid_y.flatten(), self.grid_z.flatten()], dim=1)

    def _validate_points(self, points: torch.Tensor) -> torch.Tensor:
        if isinstance(points, torch.Tensor):
            points = points.to(device=self.device, dtype=torch.float32)
        else:
            points = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        if points.dim() != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        if not torch.isfinite(points).all():
            raise ValueError("points must not contain NaN or Inf")
        return points

    def _clear_boundary_data(self):
        if not self.track_boundary_normals:
            return
        self.boundary_mask.zero_()
        self.boundary_normals.zero_()
        self.boundary_face_indices = torch.zeros((0, 3), dtype=torch.long, device=self.device)
        self.boundary_face_normals = torch.zeros((0, 3), dtype=torch.float32, device=self.device)

    def _coords_in_box(self, points: torch.Tensor) -> torch.Tensor:
        return (
            (points[:, 0] >= self.x_min)
            & (points[:, 0] <= self.x_max)
            & (points[:, 1] >= self.y_min)
            & (points[:, 1] <= self.y_max)
            & (points[:, 2] >= self.z_min)
            & (points[:, 2] <= self.z_max)
        )

    def _coords_to_cell_indices(self, points: torch.Tensor) -> torch.Tensor:
        """Map physical coordinates to owning cell indices after bounds checking."""
        points = self._validate_points(points)
        if not self._coords_in_box(points).all():
            raise ValueError("Some points are outside coord_range")
        ix = torch.floor((points[:, 0] - self.x_min) / self.dx).long()
        iy = torch.floor((points[:, 1] - self.y_min) / self.dy).long()
        iz = torch.floor((points[:, 2] - self.z_min) / self.dz).long()
        ix = torch.clamp(ix, 0, self.nx - 1)
        iy = torch.clamp(iy, 0, self.ny - 1)
        iz = torch.clamp(iz, 0, self.nz - 1)
        return torch.stack([ix, iy, iz], dim=1)

    def _coords_to_indices(self, points: torch.Tensor) -> torch.Tensor:
        """Backward-compatible alias for cell index ownership."""
        return self._coords_to_cell_indices(points)

    def _indices_to_coords(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.to(self.device)
        coords = torch.zeros_like(indices.float())
        coords[:, 0] = indices[:, 0] * self.dx + self.x_min + self.dx / 2
        coords[:, 1] = indices[:, 1] * self.dy + self.y_min + self.dy / 2
        coords[:, 2] = indices[:, 2] * self.dz + self.z_min + self.dz / 2
        return coords

    def _boundary_face_points(self, face_indices: torch.Tensor, face_normals: torch.Tensor) -> torch.Tensor:
        points = self._indices_to_coords(face_indices)
        offsets = torch.tensor([self.dx, self.dy, self.dz], dtype=points.dtype, device=self.device)
        return points + 0.5 * face_normals.to(points.dtype) * offsets

    def _random_cell_offsets(self, n_points: int, dtype: torch.dtype) -> torch.Tensor:
        offsets = torch.empty((n_points, 3), dtype=dtype, device=self.device)
        offsets[:, 0] = (torch.rand(n_points, device=self.device) - 0.5) * self.dx
        offsets[:, 1] = (torch.rand(n_points, device=self.device) - 0.5) * self.dy
        offsets[:, 2] = (torch.rand(n_points, device=self.device) - 0.5) * self.dz
        return offsets

    def _tangent_jitter_offsets(self, normals: torch.Tensor) -> torch.Tensor:
        offsets = self._random_cell_offsets(normals.shape[0], normals.dtype)
        normals = _normalize_normals(normals.to(dtype=offsets.dtype, device=self.device))
        normal_component = torch.sum(offsets * normals, dim=1, keepdim=True) * normals
        return offsets - normal_component

    def _detect_boundary_from_mask(self):
        """Detect voxel-boundary cells from self.mask and assign outward normals."""
        if not self.track_boundary_normals or self.boundary_normals is None or self.boundary_mask is None:
            return
        self._clear_boundary_data()
        mask = self.mask
        padded = torch.nn.functional.pad(mask.to(torch.float32), (1, 1, 1, 1, 1, 1), mode="constant", value=0)
        center = padded[1:-1, 1:-1, 1:-1] > 0.5
        face_indices = []
        face_normals = []
        cell_normals = torch.zeros_like(self.boundary_normals)
        for axis in range(3):
            axis_component = torch.zeros_like(self.boundary_mask, dtype=torch.float32)
            for shift, sign in [(-1, 1.0), (1, -1.0)]:
                neighbor = torch.roll(padded, shifts=shift, dims=axis)[1:-1, 1:-1, 1:-1] > 0.5
                boundary = center & ~neighbor
                self.boundary_mask |= boundary
                axis_component = torch.where(
                    boundary & (axis_component == 0),
                    torch.tensor(sign, dtype=torch.float32, device=self.device),
                    axis_component,
                )
                indices = torch.nonzero(boundary, as_tuple=False)
                if len(indices) > 0:
                    normals = torch.zeros((len(indices), 3), dtype=torch.float32, device=self.device)
                    normals[:, axis] = sign
                    face_indices.append(indices)
                    face_normals.append(normals)
            cell_normals[..., axis] = axis_component
        self.boundary_mask &= mask
        self.boundary_normals.copy_(cell_normals)
        if face_indices:
            self.boundary_face_indices = torch.cat(face_indices, dim=0)
            self.boundary_face_normals = torch.cat(face_normals, dim=0)
        else:
            self.boundary_face_indices = torch.zeros((0, 3), dtype=torch.long, device=self.device)
            self.boundary_face_normals = torch.zeros((0, 3), dtype=torch.float32, device=self.device)
        indices = torch.nonzero(self.boundary_mask, as_tuple=False)
        if len(indices) > 0:
            normals = self.boundary_normals[indices[:, 0], indices[:, 1], indices[:, 2]]
            norms = torch.norm(normals, dim=1, keepdim=True)
            normals = normals / torch.clamp(norms, min=1e-10)
            zero_normal = norms.squeeze(-1) <= 1e-10
            if torch.any(zero_normal):
                zero_indices = indices[zero_normal]
                for cell in zero_indices:
                    same_cell = torch.all(self.boundary_face_indices == cell, dim=1)
                    if torch.any(same_cell):
                        normals[torch.all(indices == cell, dim=1)] = self.boundary_face_normals[same_cell][0]
            self.boundary_normals[indices[:, 0], indices[:, 1], indices[:, 2]] = normals

    def set_value_in_shape(self, shape: Shape3D, value: Union[float, Tuple[float, float, float], torch.Tensor]):
        inside = shape.is_inside(self.grid_coords)
        indices = self._coords_to_indices(self.grid_coords[inside])
        if len(indices) == 0:
            return
        self._set_data_at_indices(indices, value)
        self.mask[indices[:, 0], indices[:, 1], indices[:, 2]] = True
        if self.track_boundary_normals:
            self._clear_boundary_data()
            boundary_points, normals = shape.get_surface_points_and_normals(self.grid_coords, self.cell_size)
            if len(boundary_points) > 0:
                boundary_indices = self._coords_to_indices(boundary_points)
                self.boundary_normals[
                    boundary_indices[:, 0], boundary_indices[:, 1], boundary_indices[:, 2]
                ] = normals
                self.boundary_mask[boundary_indices[:, 0], boundary_indices[:, 1], boundary_indices[:, 2]] = True

    def _set_data_at_indices(
        self,
        indices: torch.Tensor,
        value: Union[float, Tuple[float, float, float], torch.Tensor],
    ):
        if isinstance(value, torch.Tensor):
            value = value.to(self.device)
        elif isinstance(value, (tuple, list)):
            value = torch.tensor(value, dtype=torch.float32, device=self.device)
        self.data[indices[:, 0], indices[:, 1], indices[:, 2]] = value

    def set_value_in_mask(self, mask: torch.Tensor, value: Union[float, Tuple[float, float, float], torch.Tensor]):
        mask = mask.to(self.device, dtype=torch.bool)
        if isinstance(value, torch.Tensor):
            value = value.to(self.device)
        elif isinstance(value, (tuple, list)):
            value = torch.tensor(value, dtype=torch.float32, device=self.device)
        self.data[mask] = value
        self.mask[mask] = True
        if self.track_boundary_normals:
            self._detect_boundary_from_mask()

    def set_value_by_function(
        self,
        shape: Optional[Shape3D],
        func: Callable[[torch.Tensor], torch.Tensor],
        region_mask: Optional[torch.Tensor] = None,
    ):
        if func is None:
            raise ValueError("func must be provided")
        if shape is not None:
            selected_mask = shape.is_inside(self.grid_coords)
            coords = self.grid_coords[selected_mask]
            indices = self._coords_to_indices(coords) if len(coords) > 0 else torch.zeros((0, 3), device=self.device)
        elif region_mask is not None:
            region_mask = region_mask.to(self.device, dtype=torch.bool)
            indices = torch.nonzero(region_mask, as_tuple=False)
            coords = self._indices_to_coords(indices)
        else:
            coords = self.grid_coords
            indices = self._coords_to_indices(coords)
        if len(indices) == 0:
            return
        values = func(coords)
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if not self.is_vector and values.dim() > 1:
            values = values.squeeze(-1)
        self.data[indices[:, 0], indices[:, 1], indices[:, 2]] = values
        self.mask[indices[:, 0], indices[:, 1], indices[:, 2]] = True
        if self.track_boundary_normals:
            if shape is not None:
                self._clear_boundary_data()
                boundary_points, normals = shape.get_surface_points_and_normals(self.grid_coords, self.cell_size)
                if len(boundary_points) > 0:
                    boundary_indices = self._coords_to_indices(boundary_points)
                    self.boundary_normals[
                        boundary_indices[:, 0], boundary_indices[:, 1], boundary_indices[:, 2]
                    ] = normals
                    self.boundary_mask[boundary_indices[:, 0], boundary_indices[:, 1], boundary_indices[:, 2]] = True
            else:
                self._detect_boundary_from_mask()

    def delete_value_in_shape(self, shape: Shape3D):
        inside = shape.is_inside(self.grid_coords)
        indices = self._coords_to_indices(self.grid_coords[inside])
        if len(indices) == 0:
            return
        self.data[indices[:, 0], indices[:, 1], indices[:, 2]] = 0.0
        self.mask[indices[:, 0], indices[:, 1], indices[:, 2]] = False
        if self.track_boundary_normals:
            self._detect_boundary_from_mask()

    def delete_value_in_mask(self, mask: torch.Tensor):
        mask = mask.to(self.device, dtype=torch.bool)
        self.data[mask] = 0.0
        self.mask[mask] = False
        if self.track_boundary_normals:
            self._detect_boundary_from_mask()

    def get_value_at_point(self, point: torch.Tensor) -> torch.Tensor:
        if not isinstance(point, torch.Tensor):
            point = torch.as_tensor(point, dtype=torch.float32, device=self.device)
        single_point = point.dim() == 1
        if point.dim() == 1:
            point = point.unsqueeze(0)
        indices = self._coords_to_indices(point)
        values = self.data[indices[:, 0], indices[:, 1], indices[:, 2]]
        return values.squeeze(0) if single_point else values

    def interpolate(
        self,
        points: torch.Tensor,
        requires_grad: bool = False,
        out_of_bounds: str = "raise",
    ) -> torch.Tensor:
        """Trilinearly interpolate data at points with explicit out-of-bounds policy."""
        if out_of_bounds not in {"raise", "clamp", "zero"}:
            raise ValueError("out_of_bounds must be one of 'raise', 'clamp', or 'zero'")
        points = self._validate_points(points)
        if requires_grad and not points.requires_grad:
            points = points.clone().requires_grad_(True)

        in_box = self._coords_in_box(points)
        if out_of_bounds == "raise" and not in_box.all():
            raise ValueError("Some interpolation points are outside coord_range")

        interp_points = points
        if out_of_bounds in {"clamp", "zero"}:
            interp_points = torch.stack(
                [
                    torch.clamp(points[:, 0], self.x_min, self.x_max),
                    torch.clamp(points[:, 1], self.y_min, self.y_max),
                    torch.clamp(points[:, 2], self.z_min, self.z_max),
                ],
                dim=1,
            )

        x_idx = (interp_points[:, 0] - self.x_min) / self.dx - 0.5
        y_idx = (interp_points[:, 1] - self.y_min) / self.dy - 0.5
        z_idx = (interp_points[:, 2] - self.z_min) / self.dz - 0.5

        x0 = torch.floor(x_idx).long()
        y0 = torch.floor(y_idx).long()
        z0 = torch.floor(z_idx).long()
        x1 = x0 + 1
        y1 = y0 + 1
        z1 = z0 + 1

        x0 = torch.clamp(x0, 0, self.nx - 1)
        x1 = torch.clamp(x1, 0, self.nx - 1)
        y0 = torch.clamp(y0, 0, self.ny - 1)
        y1 = torch.clamp(y1, 0, self.ny - 1)
        z0 = torch.clamp(z0, 0, self.nz - 1)
        z1 = torch.clamp(z1, 0, self.nz - 1)

        xd = (x_idx - x0.float()).clamp(0, 1).unsqueeze(-1)
        yd = (y_idx - y0.float()).clamp(0, 1).unsqueeze(-1)
        zd = (z_idx - z0.float()).clamp(0, 1).unsqueeze(-1)

        def sample(ix, iy, iz):
            values = self.data[ix, iy, iz]
            return values if self.is_vector else values.unsqueeze(-1)

        c000 = sample(x0, y0, z0)
        c001 = sample(x0, y0, z1)
        c010 = sample(x0, y1, z0)
        c011 = sample(x0, y1, z1)
        c100 = sample(x1, y0, z0)
        c101 = sample(x1, y0, z1)
        c110 = sample(x1, y1, z0)
        c111 = sample(x1, y1, z1)

        c00 = c000 * (1 - xd) + c100 * xd
        c01 = c001 * (1 - xd) + c101 * xd
        c10 = c010 * (1 - xd) + c110 * xd
        c11 = c011 * (1 - xd) + c111 * xd
        c0 = c00 * (1 - yd) + c10 * yd
        c1 = c01 * (1 - yd) + c11 * yd
        result = c0 * (1 - zd) + c1 * zd
        if not self.is_vector:
            result = result.squeeze(-1)
        if out_of_bounds == "zero" and not in_box.all():
            if self.is_vector:
                result = torch.where(in_box.unsqueeze(-1), result, torch.zeros_like(result))
            else:
                result = torch.where(in_box, result, torch.zeros_like(result))
        return result

    def set_boundary_normals_manually(self, points: torch.Tensor, normals: torch.Tensor):
        if not self.track_boundary_normals:
            raise RuntimeError("Boundary normal tracking is not enabled")
        indices = self._coords_to_indices(points)
        normals = normals.to(self.device, dtype=torch.float32)
        normals = normals / (torch.norm(normals, dim=1, keepdim=True) + 1e-10)
        self.boundary_normals[indices[:, 0], indices[:, 1], indices[:, 2]] = normals
        self.boundary_mask[indices[:, 0], indices[:, 1], indices[:, 2]] = True
        self.boundary_face_indices = torch.zeros((0, 3), dtype=torch.long, device=self.device)
        self.boundary_face_normals = torch.zeros((0, 3), dtype=torch.float32, device=self.device)

    def get_boundary_points_and_normals(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.track_boundary_normals:
            raise RuntimeError("Boundary normal tracking is not enabled")
        if self.boundary_face_indices is not None and len(self.boundary_face_indices) > 0:
            normals = self.boundary_face_normals
            points = self._boundary_face_points(self.boundary_face_indices, normals)
            return points, normals
        indices = torch.nonzero(self.boundary_mask, as_tuple=False)
        if len(indices) == 0:
            return torch.zeros((0, 3), device=self.device), torch.zeros((0, 3), device=self.device)
        points = self._indices_to_coords(indices)
        normals = self.boundary_normals[indices[:, 0], indices[:, 1], indices[:, 2]]
        return points, normals

    def get_all_points_and_values(self) -> Tuple[torch.Tensor, torch.Tensor]:
        indices = torch.nonzero(self.mask, as_tuple=False)
        if len(indices) == 0:
            value_shape = (0, 3) if self.is_vector else (0,)
            return torch.zeros((0, 3), device=self.device), torch.zeros(value_shape, device=self.device)
        points = self._indices_to_coords(indices)
        values = self.data[indices[:, 0], indices[:, 1], indices[:, 2]]
        return points, values

    def get_inside_points(self) -> torch.Tensor:
        """Return active cell centers."""
        indices = torch.nonzero(self.mask, as_tuple=False)
        if len(indices) == 0:
            return torch.zeros((0, 3), device=self.device)
        return self._indices_to_coords(indices)

    def sample_inside_points(
        self,
        n_points: int,
        avoid_boundary: bool = False,
        margin: float = 0.0,
        allow_repeat: bool = False,
    ) -> torch.Tensor:
        """Sample random points from active cells."""
        if not isinstance(n_points, Integral) or isinstance(n_points, bool):
            raise TypeError("n_points must be an integer")
        if n_points < 0:
            raise ValueError("n_points must be non-negative")
        if n_points == 0:
            return torch.zeros((0, 3), device=self.device)
        indices = torch.nonzero(self.mask, as_tuple=False)
        if len(indices) == 0:
            return torch.zeros((0, 3), device=self.device)
        indices = self._filter_sample_indices(indices, avoid_boundary, margin)
        if len(indices) == 0:
            return torch.zeros((0, 3), device=self.device)
        if allow_repeat:
            selected = indices[torch.randint(0, len(indices), (n_points,), device=self.device)]
        else:
            perm = torch.randperm(len(indices), device=self.device)
            selected = indices[perm[: min(n_points, len(indices))]]
        base_coords = self._indices_to_coords(selected)
        return base_coords + self._random_cell_offsets(len(selected), base_coords.dtype)

    def _filter_sample_indices(self, indices: torch.Tensor, avoid_boundary: bool, margin: float) -> torch.Tensor:
        if avoid_boundary and self.boundary_mask is not None:
            keep = ~self.boundary_mask[indices[:, 0], indices[:, 1], indices[:, 2]]
            indices = indices[keep]
        if margin > 0.0 and len(indices) > 0:
            coords = self._indices_to_coords(indices)
            keep = (
                (coords[:, 0] >= self.x_min + margin)
                & (coords[:, 0] <= self.x_max - margin)
                & (coords[:, 1] >= self.y_min + margin)
                & (coords[:, 1] <= self.y_max - margin)
                & (coords[:, 2] >= self.z_min + margin)
                & (coords[:, 2] <= self.z_max - margin)
            )
            indices = indices[keep]
        return indices

    def sample_boundary_points(
        self,
        n_points: int,
        jitter: bool = False,
        allow_repeat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample boundary points and outward normals."""
        if not isinstance(n_points, Integral) or isinstance(n_points, bool):
            raise TypeError("n_points must be an integer")
        if n_points < 0:
            raise ValueError("n_points must be non-negative")
        if n_points == 0:
            return torch.zeros((0, 3), device=self.device), torch.zeros((0, 3), device=self.device)
        if not self.track_boundary_normals:
            raise RuntimeError("Boundary normal tracking is not enabled")
        if self.boundary_face_indices is not None and len(self.boundary_face_indices) > 0:
            n_faces = len(self.boundary_face_indices)
            if allow_repeat:
                selected = torch.randint(0, n_faces, (n_points,), device=self.device)
            else:
                perm = torch.randperm(n_faces, device=self.device)
                selected = perm[: min(n_points, n_faces)]
            face_indices = self.boundary_face_indices[selected]
            normals = self.boundary_face_normals[selected]
            points = self._boundary_face_points(face_indices, normals)
            if jitter:
                points = points + self._tangent_jitter_offsets(normals)
            return points, normals

        indices = torch.nonzero(self.boundary_mask, as_tuple=False)
        if len(indices) == 0:
            return torch.zeros((0, 3), device=self.device), torch.zeros((0, 3), device=self.device)
        if allow_repeat:
            selected = indices[torch.randint(0, len(indices), (n_points,), device=self.device)]
        else:
            perm = torch.randperm(len(indices), device=self.device)
            selected = indices[perm[: min(n_points, len(indices))]]
        points = self._indices_to_coords(selected)
        normals = self.boundary_normals[selected[:, 0], selected[:, 1], selected[:, 2]]
        if not jitter:
            return points, normals
        return points + self._tangent_jitter_offsets(normals), normals

    def get_grid_points(self) -> torch.Tensor:
        return self.grid_coords

    def to(self, device: str):
        self.device = device
        self.data = self.data.to(device)
        self.mask = self.mask.to(device)
        self.grid_coords = self.grid_coords.to(device)
        self.grid_x = self.grid_x.to(device)
        self.grid_y = self.grid_y.to(device)
        self.grid_z = self.grid_z.to(device)
        if self.track_boundary_normals:
            self.boundary_normals = self.boundary_normals.to(device)
            self.boundary_mask = self.boundary_mask.to(device)
            self.boundary_face_indices = self.boundary_face_indices.to(device)
            self.boundary_face_normals = self.boundary_face_normals.to(device)
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")
