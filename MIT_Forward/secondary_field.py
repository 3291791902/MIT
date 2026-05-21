"""
Secondary magnetic field calculation by Biot-Savart volume integration.

The integration domain is the voxelized conductor mask in SigmaDistribution.
It is not an analytic geometry integral; increasing grid resolution improves
the geometry approximation, while increasing quad_order improves integration
inside each voxel.
"""

from __future__ import annotations

import math
from numbers import Integral
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import torch


class SecondaryFieldCalculator:
    """
    Compute B_s from a current-density object with get_J(points).

    get_J is assumed to return real amplitude current density by default in
    A/m^2.  compute_Bs returns real amplitude B_s in T unless
    return_complex=True is requested.
    """

    def __init__(
        self,
        net_J,
        sigma_distribution,
        mu0: float = 4 * math.pi * 1e-7,
        device: str = "cpu",
    ):
        self.net_J = net_J
        self.sigma_distribution = sigma_distribution.to(device)
        self.mu0 = mu0
        self.device = device
        self._source_cache: Optional[Dict] = None

    def clear_cache(self):
        """Clear cached source quadrature points and weights."""
        self._source_cache = None

    def _source_cell_indices(self, conductivity_threshold: float = 0.0) -> torch.Tensor:
        mask = self.sigma_distribution.mask
        if conductivity_threshold > 0.0:
            mask = mask & (self.sigma_distribution.data > conductivity_threshold)
        return torch.nonzero(mask, as_tuple=False)

    def _gauss_rule(self, quad_order: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(quad_order, Integral) or isinstance(quad_order, bool) or quad_order < 1:
            raise ValueError("quad_order must be >= 1")
        quad_order = int(quad_order)
        nodes_np, weights_np = np.polynomial.legendre.leggauss(quad_order)
        nodes = torch.tensor(nodes_np, dtype=dtype, device=self.device)
        weights = torch.tensor(weights_np, dtype=dtype, device=self.device)
        return nodes, weights

    def _compute_dtype(self) -> torch.dtype:
        data_dtype = self.sigma_distribution.data.dtype
        if data_dtype in {torch.float16, torch.bfloat16} or not data_dtype.is_floating_point:
            return torch.float32
        return data_dtype

    def _build_source_quadrature(
        self,
        quad_order: int,
        conductivity_threshold: float,
        dtype: torch.dtype,
    ) -> Dict:
        indices = self._source_cell_indices(conductivity_threshold)
        if len(indices) == 0:
            return {
                "points": torch.zeros((0, 3), dtype=dtype, device=self.device),
                "weights": torch.zeros((0,), dtype=dtype, device=self.device),
                "n_source_cells": 0,
                "quad_order": quad_order,
                "conductivity_threshold": conductivity_threshold,
            }

        centers = self.sigma_distribution._indices_to_coords(indices).to(dtype=dtype, device=self.device)
        nodes, weights_1d = self._gauss_rule(quad_order, dtype)

        offsets = []
        weights = []
        cell_volume_scale = self.sigma_distribution.dx * self.sigma_distribution.dy * self.sigma_distribution.dz / 8.0
        for ix, wx in zip(nodes, weights_1d):
            for iy, wy in zip(nodes, weights_1d):
                for iz, wz in zip(nodes, weights_1d):
                    offsets.append(
                        torch.tensor(
                            [
                                0.5 * self.sigma_distribution.dx * ix.item(),
                                0.5 * self.sigma_distribution.dy * iy.item(),
                                0.5 * self.sigma_distribution.dz * iz.item(),
                            ],
                            dtype=dtype,
                            device=self.device,
                        )
                    )
                    weights.append(wx * wy * wz * cell_volume_scale)

        offsets = torch.stack(offsets, dim=0)
        weights = torch.stack(weights, dim=0)
        points = centers[:, None, :] + offsets[None, :, :]
        points = points.reshape(-1, 3)
        weights = weights.repeat(centers.shape[0])

        return {
            "points": points,
            "weights": weights,
            "n_source_cells": centers.shape[0],
            "quad_order": quad_order,
            "conductivity_threshold": conductivity_threshold,
        }

    def precompute_sources(self, quad_order: int = 3, conductivity_threshold: float = 0.0):
        """
        Cache source quadrature points and weights for the current voxel mask.

        The cache stores geometry only.  J is re-evaluated during compute_Bs so
        model changes are reflected without stale current values.
        """
        dtype = self._compute_dtype()
        self._source_cache = self._build_source_quadrature(quad_order, conductivity_threshold, dtype)
        return self._source_cache

    def _get_sources(
        self,
        quad_order: int,
        conductivity_threshold: float,
        dtype: torch.dtype,
    ) -> Dict:
        cache = self._source_cache
        if (
            cache is not None
            and cache["quad_order"] == quad_order
            and cache["conductivity_threshold"] == conductivity_threshold
            and cache["points"].dtype == dtype
        ):
            return cache
        return self._build_source_quadrature(quad_order, conductivity_threshold, dtype)

    def _iter_source_chunks(
        self,
        source_points: torch.Tensor,
        weights: torch.Tensor,
        source_chunk_size: int,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        if (
            not isinstance(source_chunk_size, Integral)
            or isinstance(source_chunk_size, bool)
            or source_chunk_size < 1
        ):
            raise ValueError("source_chunk_size must be >= 1")
        source_chunk_size = int(source_chunk_size)
        for start in range(0, source_points.shape[0], source_chunk_size):
            end = min(start + source_chunk_size, source_points.shape[0])
            yield source_points[start:end], weights[start:end]

    def compute_Bs(
        self,
        sensor_points: torch.Tensor,
        quad_order: int = 3,
        source_chunk_size: int = 65536,
        sensor_chunk_size: int = 256,
        min_distance: Optional[float] = None,
        conductivity_threshold: float = 0.0,
        return_metadata: bool = False,
        return_complex: bool = False,
    ):
        """
        Compute secondary magnetic field at sensor_points.

        sensor_points has shape (Ns, 3) in m.  The return value has shape
        (Ns, 3) in T.  By default it is a real amplitude field B_s_amp.  With
        return_complex=True, the returned field is the complex frequency-domain
        phasor implied by NetJ.get_J(..., return_complex=True).

        min_distance, when provided, clamps |sensor-source| to that distance as
        a numerical protection only; it is not a physical regularization.
        """
        sensor_points = torch.as_tensor(sensor_points, dtype=self._compute_dtype(), device=self.device)
        if sensor_points.dim() != 2 or sensor_points.shape[1] != 3:
            raise ValueError("sensor_points must have shape (Ns, 3)")
        if not torch.isfinite(sensor_points).all():
            raise ValueError("sensor_points must not contain NaN or Inf")
        if (
            not isinstance(sensor_chunk_size, Integral)
            or isinstance(sensor_chunk_size, bool)
            or sensor_chunk_size < 1
        ):
            raise ValueError("sensor_chunk_size must be >= 1")
        sensor_chunk_size = int(sensor_chunk_size)
        if not math.isfinite(float(conductivity_threshold)) or conductivity_threshold < 0:
            raise ValueError("conductivity_threshold must be finite and non-negative")

        sources = self._get_sources(quad_order, conductivity_threshold, sensor_points.dtype)
        source_points = sources["points"]
        weights = sources["weights"]
        output_dtype = torch.complex128 if (return_complex and sensor_points.dtype == torch.float64) else (
            torch.complex64 if return_complex else sensor_points.dtype
        )
        B_all = torch.zeros((sensor_points.shape[0], 3), dtype=output_dtype, device=self.device)

        if source_points.shape[0] == 0:
            if return_metadata:
                return self._metadata(B_all, quad_order, sources, return_complex)
            return B_all

        coefficient = self.mu0 / (4.0 * math.pi)

        for src_points, src_weights in self._iter_source_chunks(source_points, weights, source_chunk_size):
            with torch.enable_grad():
                J = self.net_J.get_J(
                    src_points,
                    return_complex=return_complex,
                    create_graph=False,
                )
            J = J.detach()
            src_points = src_points.detach()
            src_weights = src_weights.detach()

            for sensor_start in range(0, sensor_points.shape[0], sensor_chunk_size):
                sensor_end = min(sensor_start + sensor_chunk_size, sensor_points.shape[0])
                sensors = sensor_points[sensor_start:sensor_end]
                # Biot-Savart uses R = x - r' and J(r') x R / |R|^3.
                # Reversing either R or the cross-product order flips the sign.
                R = sensors[:, None, :] - src_points[None, :, :]
                r2 = torch.sum(R * R, dim=-1)
                if min_distance is None:
                    if torch.any(r2 <= 0):
                        raise ValueError(
                            "sensor_points include a source quadrature point; pass min_distance "
                            "explicitly if numerical clamping is intended"
                        )
                else:
                    if not math.isfinite(float(min_distance)) or min_distance <= 0:
                        raise ValueError("min_distance must be a positive finite value when provided")
                    r2 = torch.clamp(r2, min=min_distance * min_distance)
                r = torch.sqrt(r2)
                kernel = R / (r[..., None] ** 3)
                kernel = kernel.to(J.dtype)
                src_weights_eff = src_weights.to(J.dtype)
                contrib = torch.cross(J[None, :, :], kernel, dim=-1)
                contrib = contrib * src_weights_eff[None, :, None]
                B_all[sensor_start:sensor_end] += coefficient * contrib.sum(dim=1)

        if return_metadata:
            return self._metadata(B_all, quad_order, sources, return_complex)
        return B_all

    def _metadata(self, B, quad_order: int, sources: Dict, return_complex: bool) -> Dict:
        return {
            "B_secondary": B,
            "quad_order": quad_order,
            "n_source_cells": sources["n_source_cells"],
            "n_source_quadrature_points": int(sources["points"].shape[0]),
            "mu0": self.mu0,
            "domain": "voxelized sigma_distribution.mask",
            "return_complex": return_complex,
        }

    def to(self, device: str):
        self.device = device
        self.sigma_distribution = self.sigma_distribution.to(device)
        if hasattr(self.net_J, "to"):
            self.net_J = self.net_J.to(device)
        self.clear_cache()
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")
