"""
Prescribed vector-potential distributions for the MIT forward solver.

The main solver treats A0(r) as an input field.  This module intentionally
does not expose training methods or depend on the legacy A-network path.
"""

from __future__ import annotations

import copy
from numbers import Integral
from typing import Callable, Optional, Tuple

import numpy as np
import torch

try:
    from .B_distribution import BDistribution
    from .distribution import Distribution
except ImportError:  # pragma: no cover - script-style imports.
    from B_distribution import BDistribution
    from distribution import Distribution


class ADistribution:
    """
    Vector potential A0(r) in T*m.

    Parameters are normally supplied through one of the class constructors.
    All public point-evaluation methods expect points with shape (N, 3) and
    return tensors with shape (N, 3), unless stated otherwise.
    """

    def __init__(
        self,
        mode: str,
        device: str = "cpu",
        B_value: Optional[torch.Tensor] = None,
        origin: Optional[torch.Tensor] = None,
        func: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        grid_distribution: Optional[Distribution] = None,
        metadata: Optional[dict] = None,
    ):
        self.mode = mode
        self.device = device
        self.B_value = B_value.to(device) if B_value is not None else None
        self.origin = origin.to(device) if origin is not None else None
        self.func = func
        self.grid_distribution = grid_distribution.to(device) if grid_distribution is not None else None
        self.metadata = metadata or {}
        self._poincare_B_distribution = None
        self._poincare_nodes = None
        self._poincare_weights = None
        self._poincare_out_of_bounds = None

    @classmethod
    def from_uniform_B(
        cls,
        B_value: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        device: str = "cpu",
    ) -> "ADistribution":
        """
        Build A(r) = 0.5 * B x (r - origin) for a uniform primary B field.

        B is in T, origin and points are in m, and A is returned in T*m.
        """
        return cls(
            mode="uniform_B",
            device=device,
            B_value=torch.tensor(B_value, dtype=torch.float32, device=device),
            origin=torch.tensor(origin, dtype=torch.float32, device=device),
        )

    @classmethod
    def from_function(
        cls,
        func: Callable[[torch.Tensor], torch.Tensor],
        coord_range=None,
        device: str = "cpu",
        metadata: Optional[dict] = None,
    ) -> "ADistribution":
        """
        Build A from a callable func(points) -> A_values.

        For PINN training, func should use torch operations and preserve the
        autograd graph when points.requires_grad is True.  Numpy-returning
        functions can be used for inference, but derivatives of A are then not
        available.
        """
        meta = dict(metadata or {})
        meta["coord_range"] = coord_range
        return cls(
            mode="function",
            device=device,
            func=func,
            metadata=meta,
        )

    @classmethod
    def from_grid(
        cls,
        coord_range,
        grid_size,
        A_values,
        mask: Optional[torch.Tensor] = None,
        device: str = "cpu",
        metadata: Optional[dict] = None,
    ) -> "ADistribution":
        """
        Build a cell-centered trilinear grid A distribution.

        A_values must have shape (nx, ny, nz, 3) or (nx*ny*nz, 3).  The
        interpolation region is a voxel approximation over coord_range.
        """
        dist = Distribution(
            coord_range=coord_range,
            grid_size=grid_size,
            is_vector=True,
            track_boundary_normals=False,
            device=device,
        )
        values = torch.as_tensor(A_values, dtype=torch.float32, device=device)
        if values.shape == (grid_size[0] * grid_size[1] * grid_size[2], 3):
            values = values.reshape(*grid_size, 3)
        expected = (*grid_size, 3)
        if tuple(values.shape) != expected:
            raise ValueError(f"A_values must have shape {expected} or (nx*ny*nz, 3)")
        dist.data = values
        if mask is None:
            dist.mask = torch.ones(grid_size, dtype=torch.bool, device=device)
        else:
            dist.mask = mask.to(device=device, dtype=torch.bool)
        return cls(mode="grid", device=device, grid_distribution=dist, metadata=metadata)

    @classmethod
    def from_B_poincare(
        cls,
        B_distribution: BDistribution,
        origin: Optional[Tuple[float, float, float]] = None,
        n_quad: int = 16,
        out_of_bounds: str = "raise",
        device: str = "cpu",
    ) -> "ADistribution":
        """
        Build A from B through the Poincare gauge integral.

        A(r) = int_0^1 t * B(origin + t*(r-origin)) x (r-origin) dt.
        The input B field should be approximately divergence-free in the
        integrated region.
        """
        if not isinstance(n_quad, Integral) or isinstance(n_quad, bool) or int(n_quad) < 1:
            raise ValueError("n_quad must be a positive integer")
        n_quad = int(n_quad)
        if origin is None:
            origin_tensor = torch.tensor(
                [
                    0.5 * (B_distribution.x_min + B_distribution.x_max),
                    0.5 * (B_distribution.y_min + B_distribution.y_max),
                    0.5 * (B_distribution.z_min + B_distribution.z_max),
                ],
                dtype=torch.float32,
                device=device,
            )
        else:
            origin_tensor = torch.tensor(origin, dtype=torch.float32, device=device)

        nodes_np, weights_np = np.polynomial.legendre.leggauss(n_quad)
        nodes = torch.tensor((nodes_np + 1.0) * 0.5, dtype=torch.float32, device=device)
        weights = torch.tensor(weights_np * 0.5, dtype=torch.float32, device=device)
        B_distribution = copy.deepcopy(B_distribution).to(device)

        distribution = cls(
            mode="function",
            device=device,
            func=None,
            origin=origin_tensor,
            metadata={"source": "B_poincare", "n_quad": n_quad},
        )
        distribution._poincare_B_distribution = B_distribution
        distribution._poincare_nodes = nodes
        distribution._poincare_weights = weights
        distribution._poincare_out_of_bounds = out_of_bounds

        def poincare_func(points: torch.Tensor, owner=distribution) -> torch.Tensor:
            origin_local = owner.origin.to(points.device, points.dtype)
            nodes_local = owner._poincare_nodes.to(points.device, points.dtype)
            weights_local = owner._poincare_weights.to(points.device, points.dtype)
            rel = points - origin_local
            A = torch.zeros_like(points)
            for node, weight in zip(nodes_local, weights_local):
                eval_points = origin_local + node * rel
                B = owner._poincare_B_distribution.interpolate_B(
                    eval_points,
                    requires_grad=points.requires_grad,
                    out_of_bounds=owner._poincare_out_of_bounds,
                )
                A = A + weight * node * torch.cross(B, rel, dim=1)
            return A

        distribution.func = poincare_func
        return distribution

    def _prepare_points(self, points: torch.Tensor) -> torch.Tensor:
        points = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        if points.dim() != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        if not torch.isfinite(points).all():
            raise ValueError("points must not contain NaN or Inf")
        return points

    def get_A(self, points: torch.Tensor) -> torch.Tensor:
        """
        Evaluate A0(points).

        points has shape (N, 3) in m.  The returned tensor has shape (N, 3) in
        T*m and preserves autograd when the underlying mode supports it.
        """
        points = self._prepare_points(points)
        dtype = points.dtype

        if self.mode == "uniform_B":
            if self.B_value is None or self.origin is None:
                raise RuntimeError("uniform_B ADistribution requires B_value and origin")
            B = self.B_value.to(device=points.device, dtype=dtype).expand_as(points)
            origin = self.origin.to(device=points.device, dtype=dtype)
            rel = points - origin
            return 0.5 * torch.cross(B, rel, dim=1)

        if self.mode == "function":
            if self.func is None:
                raise RuntimeError("function ADistribution requires a callable func")
            values = self.func(points)
            values = torch.as_tensor(values, dtype=dtype, device=points.device)
            if values.dim() != 2 or values.shape[1] != 3 or values.shape[0] != points.shape[0]:
                raise ValueError("A function must return shape (N, 3)")
            return values

        if self.mode == "grid":
            return self.interpolate_A(points, requires_grad=points.requires_grad, out_of_bounds="raise")

        raise RuntimeError(f"Unknown ADistribution mode: {self.mode}")

    def interpolate_A(
        self,
        points: torch.Tensor,
        requires_grad: bool = False,
        out_of_bounds: str = "raise",
    ) -> torch.Tensor:
        """
        Interpolate grid A at points.

        This is only available for grid mode.  The result has shape (N, 3).
        """
        if self.grid_distribution is None:
            raise RuntimeError("interpolate_A is only available for grid A distributions")
        points = self._prepare_points(points)
        return self.grid_distribution.interpolate(
            points,
            requires_grad=requires_grad,
            out_of_bounds=out_of_bounds,
        )

    def _component_gradient(
        self,
        component: torch.Tensor,
        points: torch.Tensor,
        axis: int,
        create_graph: bool,
        retain_graph: bool,
    ) -> torch.Tensor:
        if not component.requires_grad:
            return torch.zeros(points.shape[0], dtype=points.dtype, device=points.device)
        grad = torch.autograd.grad(
            component.sum(),
            points,
            create_graph=create_graph,
            retain_graph=retain_graph,
            allow_unused=True,
        )[0]
        if grad is None:
            return torch.zeros(points.shape[0], dtype=points.dtype, device=points.device)
        return grad[:, axis]

    def compute_curl(self, points: torch.Tensor) -> torch.Tensor:
        """
        Compute curl(A) at points using autograd when needed.

        For uniform_B mode the constant B field is returned directly.
        """
        points = self._prepare_points(points)
        if self.mode == "uniform_B":
            return self.B_value.to(device=points.device, dtype=points.dtype).expand_as(points)

        with torch.enable_grad():
            coords = points.clone().requires_grad_(True)
            A = self.get_A(coords)
            if self.mode == "function" and not A.requires_grad:
                raise RuntimeError(
                    "Function-based ADistribution did not preserve autograd. "
                    "Use torch operations in func(points) when curl/divergence is required."
                )
            Ax, Ay, Az = A[:, 0], A[:, 1], A[:, 2]
            dAx_dy = self._component_gradient(Ax, coords, 1, True, True)
            dAx_dz = self._component_gradient(Ax, coords, 2, True, True)
            dAy_dx = self._component_gradient(Ay, coords, 0, True, True)
            dAy_dz = self._component_gradient(Ay, coords, 2, True, True)
            dAz_dx = self._component_gradient(Az, coords, 0, True, True)
            dAz_dy = self._component_gradient(Az, coords, 1, True, True)
            return torch.stack([dAz_dy - dAy_dz, dAx_dz - dAz_dx, dAy_dx - dAx_dy], dim=1)

    def get_curl_A(self, points: torch.Tensor) -> torch.Tensor:
        """Alias for compute_curl(points), returning the primary B field in T."""
        return self.compute_curl(points)

    def compute_divergence(self, points: torch.Tensor) -> torch.Tensor:
        """Compute div(A) at points; the result has shape (N,)."""
        points = self._prepare_points(points)
        if self.mode == "uniform_B":
            return torch.zeros(points.shape[0], dtype=points.dtype, device=points.device)

        with torch.enable_grad():
            coords = points.clone().requires_grad_(True)
            A = self.get_A(coords)
            if self.mode == "function" and not A.requires_grad:
                raise RuntimeError(
                    "Function-based ADistribution did not preserve autograd. "
                    "Use torch operations in func(points) when divergence is required."
                )
            div = torch.zeros(coords.shape[0], dtype=coords.dtype, device=coords.device)
            for axis in range(3):
                div = div + self._component_gradient(A[:, axis], coords, axis, True, True)
            return div

    def save(self, path: str):
        """Save serializable A distributions. Function-mode callables cannot be saved."""
        if self.mode == "function":
            raise RuntimeError("Function-based ADistribution cannot be serialized safely")
        payload = {
            "format_version": 1,
            "mode": self.mode,
            "metadata": self.metadata,
        }
        if self.mode == "uniform_B":
            payload.update(
                {
                    "B_value": self.B_value,
                    "origin": self.origin,
                }
            )
        if self.mode == "grid":
            payload.update(
                {
                    "coord_range": self.grid_distribution.coord_range,
                    "grid_size": self.grid_distribution.grid_size,
                    "data": self.grid_distribution.data,
                    "mask": self.grid_distribution.mask,
                }
            )
        torch.save(payload, path)

    @staticmethod
    def load(path: str, device: str = "cpu") -> "ADistribution":
        """Load a distribution saved with save(path)."""
        payload = torch.load(path, map_location=device, weights_only=False)
        if int(payload.get("format_version", 1)) != 1:
            raise RuntimeError(f"Unsupported ADistribution format_version: {payload.get('format_version')}")
        mode = payload["mode"]
        if mode == "uniform_B":
            return ADistribution(
                mode="uniform_B",
                device=device,
                B_value=payload["B_value"],
                origin=payload["origin"],
                metadata=payload.get("metadata", {}),
            )
        if mode == "grid":
            return ADistribution.from_grid(
                coord_range=payload["coord_range"],
                grid_size=tuple(payload["grid_size"]),
                A_values=payload["data"],
                mask=payload.get("mask"),
                device=device,
                metadata=payload.get("metadata", {}),
            )
        raise RuntimeError(f"Unsupported saved ADistribution mode: {mode}")

    def to(self, device: str):
        """Move tensor-backed state to device and return self."""
        self.device = device
        if self.B_value is not None:
            self.B_value = self.B_value.to(device)
        if self.origin is not None:
            self.origin = self.origin.to(device)
        if self.grid_distribution is not None:
            self.grid_distribution = self.grid_distribution.to(device)
        if self._poincare_B_distribution is not None:
            self._poincare_B_distribution = self._poincare_B_distribution.to(device)
        if self._poincare_nodes is not None:
            self._poincare_nodes = self._poincare_nodes.to(device)
        if self._poincare_weights is not None:
            self._poincare_weights = self._poincare_weights.to(device)
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")
