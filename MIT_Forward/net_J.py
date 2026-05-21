"""
Current-density evaluation from prescribed A0 and trained psi.

Default convention:

    J_amp(r) = -sigma(r) * [omega*A0(r) + grad(psi)(r)]

This is a real amplitude field.  A complex phasor can be requested explicitly
with return_complex=True, using exp(i*omega*t) convention:

    J_complex = -i * sigma * [omega*A0 + grad(psi)].
"""

from __future__ import annotations

import torch

try:
    from .sigma_distribution import SigmaDistribution
except ImportError:  # pragma: no cover - script-style imports.
    from sigma_distribution import SigmaDistribution


class NetJ:
    """No-training current-density wrapper."""

    def __init__(
        self,
        A_distribution,
        net_psi,
        sigma_distribution: SigmaDistribution,
        omega: float,
        device: str = "cpu",
    ):
        self.A_distribution = A_distribution
        self.net_psi = net_psi
        self.sigma_distribution = sigma_distribution
        self.omega = omega
        self.device = device

    def get_J(
        self,
        points: torch.Tensor,
        return_complex: bool = False,
        create_graph: bool = False,
    ) -> torch.Tensor:
        """
        Evaluate current density at points.

        points has shape (N, 3) in m.  The returned tensor has shape (N, 3) in
        A/m^2.  By default this is the real amplitude J_amp.  With
        return_complex=True it is the complex phasor for exp(i*omega*t).

        Conductivity is interpolated with requires_grad=False.  If you need
        div(J), build J manually with conductivity interpolation using
        requires_grad=True so spatial sigma gradients are present.
        """
        if isinstance(points, torch.Tensor):
            points = points.to(device=self.device, dtype=torch.float32)
        else:
            points = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        if points.dim() != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        if not torch.isfinite(points).all():
            raise ValueError("points must not contain NaN or Inf")

        sigma = self.sigma_distribution.interpolate_conductivity(
            points,
            requires_grad=False,
            out_of_bounds="raise",
        )
        A = self.A_distribution.get_A(points)
        grad_psi = self.net_psi.get_grad_psi(
            points,
            create_graph=create_graph,
            retain_graph=create_graph,
        )
        base = self.omega * A + grad_psi
        J_amp = -sigma.unsqueeze(-1) * base

        if return_complex:
            cdtype = torch.complex128 if J_amp.dtype == torch.float64 else torch.complex64
            return (-1j) * sigma.unsqueeze(-1).to(cdtype) * base.to(cdtype)
        return J_amp

    def get_J_magnitude(self, points: torch.Tensor) -> torch.Tensor:
        """Return |J_amp| with shape (N,)."""
        return torch.norm(self.get_J(points), dim=1)

    def get_J_components(self, points: torch.Tensor) -> tuple:
        """Return Jx, Jy, Jz components of J_amp."""
        J = self.get_J(points)
        return J[:, 0], J[:, 1], J[:, 2]

    def get_A_at_points(self, points: torch.Tensor) -> torch.Tensor:
        """Return A0(points) with shape (N, 3) in T*m."""
        return self.A_distribution.get_A(torch.as_tensor(points, dtype=torch.float32, device=self.device))

    def get_grad_psi_at_points(
        self,
        points: torch.Tensor,
        create_graph: bool = False,
    ) -> torch.Tensor:
        """Return grad(psi)(points) with shape (N, 3)."""
        return self.net_psi.get_grad_psi(
            torch.as_tensor(points, dtype=torch.float32, device=self.device),
            create_graph=create_graph,
            retain_graph=create_graph,
        )

    def get_sigma_at_points(self, points: torch.Tensor) -> torch.Tensor:
        """Return sigma(points) with shape (N,) in S/m."""
        return self.sigma_distribution.interpolate_conductivity(
            torch.as_tensor(points, dtype=torch.float32, device=self.device),
            out_of_bounds="raise",
        )

    def evaluate_on_grid(self, n_points_per_dim: int = 50) -> tuple:
        """
        Evaluate J on a cell-centered sampling grid.

        Returns coords (M, 3), J (M, 3), and |J| (M,).
        """
        x_min, x_max = self.sigma_distribution.x_min, self.sigma_distribution.x_max
        y_min, y_max = self.sigma_distribution.y_min, self.sigma_distribution.y_max
        z_min, z_max = self.sigma_distribution.z_min, self.sigma_distribution.z_max

        dx = (x_max - x_min) / n_points_per_dim
        dy = (y_max - y_min) / n_points_per_dim
        dz = (z_max - z_min) / n_points_per_dim
        x = torch.linspace(x_min + dx / 2, x_max - dx / 2, n_points_per_dim, device=self.device)
        y = torch.linspace(y_min + dy / 2, y_max - dy / 2, n_points_per_dim, device=self.device)
        z = torch.linspace(z_min + dz / 2, z_max - dz / 2, n_points_per_dim, device=self.device)
        grid_x, grid_y, grid_z = torch.meshgrid(x, y, z, indexing="ij")
        coords = torch.stack([grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], dim=1)
        J = self.get_J(coords)
        return coords, J, torch.norm(J, dim=1)

    def evaluate_inside_object(self, n_points: int = 1000) -> tuple:
        """Sample the conductor mask and evaluate J_amp inside it."""
        coords = self.sigma_distribution.sample_inside_points(n_points)
        if len(coords) == 0:
            return coords, torch.zeros((0, 3), device=self.device), torch.zeros((0,), device=self.device)
        J = self.get_J(coords)
        return coords, J, torch.norm(J, dim=1)

    def to(self, device: str):
        self.device = device
        self.A_distribution = self.A_distribution.to(device)
        self.net_psi = self.net_psi.to(device)
        self.sigma_distribution = self.sigma_distribution.to(device)
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")
