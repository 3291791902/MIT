"""
PINN solver for the scalar potential psi.

The equation is

    div(sigma * grad(psi)) + div(sigma * omega * A0) = 0

with insulating boundary condition

    (omega * A0 + grad(psi)) dot n = 0.
"""

from __future__ import annotations

import math
from numbers import Integral
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .sigma_distribution import SigmaDistribution
except ImportError:  # pragma: no cover - script-style imports.
    from sigma_distribution import SigmaDistribution


class NeuralNetworkPsi(nn.Module):
    """Scalar neural network: input (x, y, z), output psi."""

    def __init__(
        self,
        hidden_layers: Sequence[int] = (64, 64, 64, 64),
        activation: str = "tanh",
        input_scale: float = 1.0,
    ):
        super().__init__()
        hidden_layers = list(hidden_layers)
        if len(hidden_layers) == 0:
            raise ValueError("hidden_layers must contain at least one layer")

        self.hidden_layers = list(hidden_layers)
        self.activation_name = activation
        self.input_scale = input_scale
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(3, hidden_layers[0]))
        for i in range(len(hidden_layers) - 1):
            self.layers.append(nn.Linear(hidden_layers[i], hidden_layers[i + 1]))
        self.layers.append(nn.Linear(hidden_layers[-1], 1))

        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "relu":
            self.activation = torch.relu
        elif activation == "sin":
            self.activation = torch.sin
        elif activation == "silu":
            self.activation = F.silu
        else:
            raise ValueError("activation must be one of tanh, relu, sin, or silu")

        self._init_weights()

    def _init_weights(self):
        for layer in self.layers[:-1]:
            if isinstance(layer, nn.Linear):
                if self.activation_name in {"relu", "silu"}:
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        final_layer = self.layers[-1]
        if isinstance(final_layer, nn.Linear):
            nn.init.zeros_(final_layer.weight)
            nn.init.zeros_(final_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.input_scale
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x).squeeze(-1)


class NetPsi:
    """
    PINN wrapper for psi.

    sigma_distribution supplies sigma in S/m.  A_distribution supplies A0 in
    T*m.  omega is in rad/s.  The trained psi is the real-amplitude potential
    convention used by J_amp = -sigma * (omega*A0 + grad(psi)).
    """

    def __init__(
        self,
        sigma_distribution: SigmaDistribution,
        A_distribution,
        omega: float,
        hidden_layers: Sequence[int] = (64, 64, 64, 64),
        activation: str = "tanh",
        input_scale: float = 10.0,
        device: str = "cpu",
    ):
        self.sigma_distribution = sigma_distribution
        self.A_distribution = A_distribution
        self.omega = omega
        self.device = device

        self.net = NeuralNetworkPsi(hidden_layers, activation, input_scale).to(device)
        self.hidden_layers = list(hidden_layers)
        self.activation = activation
        self.input_scale = float(input_scale)
        self.optimizer = None
        self.scheduler = None
        self.loss_history: list[float] = []

    def _validate_training_args(
        self,
        n_epochs: int,
        batch_size_inside: int,
        batch_size_boundary: int,
        learning_rate: float,
        print_every: int,
        weight_decay: float,
        clip_grad_norm: float,
    ) -> None:
        integer_fields = {
            "n_epochs": n_epochs,
            "batch_size_inside": batch_size_inside,
            "batch_size_boundary": batch_size_boundary,
            "print_every": print_every,
        }
        for name, value in integer_fields.items():
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
        if n_epochs < 0:
            raise ValueError("n_epochs must be non-negative")
        if batch_size_inside <= 0 or batch_size_boundary <= 0:
            raise ValueError("batch sizes must be positive")
        if not math.isfinite(float(learning_rate)) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite value")
        if print_every <= 0:
            raise ValueError("print_every must be positive")
        if not math.isfinite(float(weight_decay)) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(float(clip_grad_norm)) or clip_grad_norm < 0:
            raise ValueError("clip_grad_norm must be finite and non-negative")

    def _prepare_coords(self, coords: torch.Tensor, requires_grad: bool) -> torch.Tensor:
        if isinstance(coords, torch.Tensor):
            coords = coords.to(device=self.device, dtype=torch.float32)
        else:
            coords = torch.as_tensor(coords, dtype=torch.float32, device=self.device)
        if coords.dim() != 2 or coords.shape[1] != 3:
            raise ValueError("coords must have shape (N, 3)")
        if not torch.isfinite(coords).all():
            raise ValueError("coords must not contain NaN or Inf")
        if requires_grad and not coords.requires_grad:
            coords = coords.clone().requires_grad_(True)
        elif not requires_grad and coords.requires_grad:
            coords = coords.detach()
        return coords

    def compute_gradient(
        self,
        coords: torch.Tensor,
        create_graph: bool = True,
        retain_graph: bool = True,
    ) -> torch.Tensor:
        """
        Compute grad(psi) at coords.

        coords has shape (N, 3), grad(psi) has shape (N, 3).  Use
        create_graph=True during PDE training and False for inference.
        """
        coords = self._prepare_coords(coords, requires_grad=True)
        psi = self.net(coords)
        return self._gradient_or_zeros(psi, coords, create_graph=create_graph, retain_graph=retain_graph)

    def _gradient_or_zeros(
        self,
        values: torch.Tensor,
        coords: torch.Tensor,
        create_graph: bool,
        retain_graph: bool,
    ) -> torch.Tensor:
        if not values.requires_grad:
            return torch.zeros_like(coords)
        grad = torch.autograd.grad(
            values.sum(),
            coords,
            create_graph=create_graph,
            retain_graph=retain_graph,
            allow_unused=True,
        )[0]
        if grad is None:
            return torch.zeros_like(coords)
        return grad

    def _divergence(
        self,
        coords: torch.Tensor,
        vector_field: torch.Tensor,
        create_graph: bool = True,
    ) -> torch.Tensor:
        div = torch.zeros(coords.shape[0], dtype=coords.dtype, device=coords.device)
        for axis in range(3):
            component = vector_field[:, axis]
            if not component.requires_grad:
                continue
            grad_component = torch.autograd.grad(
                component.sum(),
                coords,
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if grad_component is not None:
                div = div + grad_component[:, axis]
        return div

    def compute_div_sigma_grad_psi(self, coords: torch.Tensor) -> torch.Tensor:
        coords = self._prepare_coords(coords, requires_grad=True)
        sigma = self.sigma_distribution.interpolate_conductivity(
            coords,
            requires_grad=True,
            out_of_bounds="raise",
        )
        psi = self.net(coords)
        grad_psi = self._gradient_or_zeros(psi, coords, create_graph=True, retain_graph=True)
        return self._divergence(coords, sigma.unsqueeze(-1) * grad_psi, create_graph=True)

    def compute_div_sigma_omega_A(self, coords: torch.Tensor) -> torch.Tensor:
        coords = self._prepare_coords(coords, requires_grad=True)
        sigma = self.sigma_distribution.interpolate_conductivity(
            coords,
            requires_grad=True,
            out_of_bounds="raise",
        )
        A = self.A_distribution.get_A(coords)
        if getattr(self.A_distribution, "mode", None) == "function" and not A.requires_grad:
            raise RuntimeError(
                "A_distribution.from_function returned values without autograd history. "
                "Use torch operations in func(points) for PINN training."
            )
        sigma_omega_A = sigma.unsqueeze(-1) * self.omega * A
        return self._divergence(coords, sigma_omega_A, create_graph=True)

    def compute_loss(
        self,
        inside_points: torch.Tensor,
        boundary_points: torch.Tensor,
        boundary_normals: torch.Tensor,
        beta4: float = 1.0,
        beta5: float = 1.0,
        beta_gauge: float = 0.0,
        loss_scale: float = 1.0,
        boundary_scale: Optional[float] = None,
        return_components: bool = False,
    ):
        """
        Compute PINN loss.

        loss_scale and boundary_scale are residual amplitude scales, not
        squared-loss scales.  beta_gauge applies a (mean(psi))^2 gauge penalty
        to fix the arbitrary additive constant.
        """
        if boundary_scale is None:
            boundary_scale = loss_scale
        if any(not math.isfinite(float(weight)) or weight < 0 for weight in (beta4, beta5, beta_gauge)):
            raise ValueError("loss weights must be finite and non-negative")
        if (
            not math.isfinite(float(loss_scale))
            or not math.isfinite(float(boundary_scale))
            or loss_scale < 0
            or boundary_scale < 0
        ):
            raise ValueError("loss_scale and boundary_scale must be finite and non-negative")
        loss_scale = max(float(loss_scale), 1e-30)
        boundary_scale = max(float(boundary_scale), 1e-30)

        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        loss_components: Dict[str, torch.Tensor] = {
            "loss_pde": torch.tensor(0.0, device=self.device),
            "loss_boundary": torch.tensor(0.0, device=self.device),
            "loss_gauge": torch.tensor(0.0, device=self.device),
        }

        if len(inside_points) > 0:
            div_sigma_grad_psi = self.compute_div_sigma_grad_psi(inside_points)
            div_sigma_omega_A = self.compute_div_sigma_omega_A(inside_points)
            pde_residual = div_sigma_grad_psi + div_sigma_omega_A
            loss_pde = torch.mean((pde_residual / loss_scale) ** 2)
            loss_components["loss_pde"] = loss_pde.detach()
            total_loss = total_loss + beta4 * loss_pde

            if beta_gauge > 0.0:
                coords = self._prepare_coords(inside_points, requires_grad=False)
                # Gauge penalty fixes the arbitrary additive constant by enforcing mean(psi)=0.
                loss_gauge = torch.mean(self.net(coords)) ** 2
                loss_components["loss_gauge"] = loss_gauge.detach()
                total_loss = total_loss + beta_gauge * loss_gauge

        if len(boundary_points) > 0:
            boundary_points = self._prepare_coords(boundary_points, requires_grad=True)
            boundary_normals = boundary_normals.to(self.device)
            grad_psi = self.compute_gradient(boundary_points, create_graph=True, retain_graph=True)
            A_boundary = self.A_distribution.get_A(boundary_points)
            boundary_condition = torch.sum(
                (self.omega * A_boundary + grad_psi) * boundary_normals,
                dim=1,
            )
            loss_boundary = torch.mean((boundary_condition / boundary_scale) ** 2)
            loss_components["loss_boundary"] = loss_boundary.detach()
            total_loss = total_loss + beta5 * loss_boundary

        if return_components:
            return total_loss, loss_components
        return total_loss

    def _run_training_loop(
        self,
        n_epochs: int,
        batch_provider: Callable[[], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        beta4: float,
        beta5: float,
        beta_gauge: float,
        learning_rate: float,
        print_every: int,
        verbose: bool,
        print_loss_components: bool,
        weight_decay: float,
        clip_grad_norm: float,
        loss_scale: float,
    ) -> list[float]:
        self.net.train()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=500
        )
        self.loss_history = []

        for epoch in range(n_epochs):
            self.optimizer.zero_grad()
            inside_points, boundary_points, boundary_normals = batch_provider()

            result = self.compute_loss(
                inside_points,
                boundary_points,
                boundary_normals,
                beta4=beta4,
                beta5=beta5,
                beta_gauge=beta_gauge,
                loss_scale=loss_scale,
                return_components=print_loss_components,
            )
            if print_loss_components:
                loss, loss_components = result
            else:
                loss = result
                loss_components = {}

            loss.backward()

            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), clip_grad_norm)

            self.optimizer.step()
            self.scheduler.step(loss.item())
            self.loss_history.append(loss.item())

            if verbose and (epoch == 0 or (epoch + 1) % print_every == 0):
                if print_loss_components:
                    print(
                        f"Epoch {epoch + 1}/{n_epochs}, Loss: {loss.item():.6e}, "
                        f"loss_pde: {loss_components['loss_pde'].item():.6e}, "
                        f"loss_boundary: {loss_components['loss_boundary'].item():.6e}, "
                        f"loss_gauge: {loss_components['loss_gauge'].item():.6e}"
                    )
                else:
                    print(f"Epoch {epoch + 1}/{n_epochs}, Loss: {loss.item():.6e}")

        return self.loss_history

    def train(
        self,
        n_epochs: int = 10000,
        batch_size_inside: int = 256,
        batch_size_boundary: int = 128,
        beta4: float = 1.0,
        beta5: float = 1.0,
        beta_gauge: float = 0.0,
        learning_rate: float = 1e-3,
        print_every: int = 500,
        verbose: bool = True,
        print_loss_components: bool = False,
        weight_decay: float = 0.0,
        clip_grad_norm: float = 0.0,
        loss_scale: float = 1.0,
    ) -> list[float]:
        self._validate_training_args(
            n_epochs,
            batch_size_inside,
            batch_size_boundary,
            learning_rate,
            print_every,
            weight_decay,
            clip_grad_norm,
        )
        def batch_provider() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            inside_points = self.sigma_distribution.sample_inside_points(batch_size_inside)
            boundary_points, boundary_normals = self.sigma_distribution.sample_boundary_points(batch_size_boundary)
            return inside_points, boundary_points, boundary_normals

        return self._run_training_loop(
            n_epochs=n_epochs,
            batch_provider=batch_provider,
            beta4=beta4,
            beta5=beta5,
            beta_gauge=beta_gauge,
            learning_rate=learning_rate,
            print_every=print_every,
            verbose=verbose,
            print_loss_components=print_loss_components,
            weight_decay=weight_decay,
            clip_grad_norm=clip_grad_norm,
            loss_scale=loss_scale,
        )

    def train_with_fixed_dataset(
        self,
        inside_points: torch.Tensor,
        boundary_points: torch.Tensor,
        boundary_normals: torch.Tensor,
        n_epochs: int = 10000,
        batch_size_inside: int = 256,
        batch_size_boundary: int = 128,
        beta4: float = 1.0,
        beta5: float = 1.0,
        beta_gauge: float = 0.0,
        learning_rate: float = 1e-3,
        print_every: int = 500,
        verbose: bool = True,
        print_loss_components: bool = False,
        weight_decay: float = 0.0,
        clip_grad_norm: float = 0.0,
        loss_scale: float = 1.0,
    ) -> list[float]:
        self._validate_training_args(
            n_epochs,
            batch_size_inside,
            batch_size_boundary,
            learning_rate,
            print_every,
            weight_decay,
            clip_grad_norm,
        )
        inside_points = inside_points.to(self.device)
        boundary_points = boundary_points.to(self.device)
        boundary_normals = boundary_normals.to(self.device)
        n_inside = len(inside_points)
        n_boundary = len(boundary_points)

        def batch_provider() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if n_inside > 0 and batch_size_inside < n_inside:
                idx = torch.randperm(n_inside, device=self.device)[:batch_size_inside]
                batch_inside = inside_points[idx]
            else:
                batch_inside = inside_points

            if n_boundary > 0 and batch_size_boundary < n_boundary:
                idx = torch.randperm(n_boundary, device=self.device)[:batch_size_boundary]
                batch_boundary = boundary_points[idx]
                batch_normals = boundary_normals[idx]
            else:
                batch_boundary = boundary_points
                batch_normals = boundary_normals
            return batch_inside, batch_boundary, batch_normals

        return self._run_training_loop(
            n_epochs=n_epochs,
            batch_provider=batch_provider,
            beta4=beta4,
            beta5=beta5,
            beta_gauge=beta_gauge,
            learning_rate=learning_rate,
            print_every=print_every,
            verbose=verbose,
            print_loss_components=print_loss_components,
            weight_decay=weight_decay,
            clip_grad_norm=clip_grad_norm,
            loss_scale=loss_scale,
        )

    def get_psi(self, points: torch.Tensor) -> torch.Tensor:
        points = self._prepare_coords(points, requires_grad=False)
        return self.net(points)

    def get_grad_psi(
        self,
        points: torch.Tensor,
        create_graph: bool = False,
        retain_graph: bool = False,
    ) -> torch.Tensor:
        return self.compute_gradient(points, create_graph=create_graph, retain_graph=retain_graph)

    def save(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "net_state_dict": self.net.state_dict(),
                "loss_history": self.loss_history,
                "omega": self.omega,
                "hidden_layers": self.hidden_layers,
                "activation": self.activation,
                "input_scale": self.input_scale,
            },
            path,
        )

    def load_checkpoint(self, checkpoint: Dict, load_omega: bool = True) -> Dict:
        hidden_layers = checkpoint.get("hidden_layers")
        if hidden_layers is not None and list(hidden_layers) != self.hidden_layers:
            raise ValueError(
                "Checkpoint hidden_layers do not match this NetPsi instance: "
                f"{list(hidden_layers)} != {self.hidden_layers}"
            )
        activation = checkpoint.get("activation")
        if activation is not None and activation != self.activation:
            raise ValueError(
                "Checkpoint activation does not match this NetPsi instance: "
                f"{activation!r} != {self.activation!r}"
            )
        input_scale = checkpoint.get("input_scale")
        if input_scale is not None and not math.isclose(
            float(input_scale),
            self.input_scale,
            rel_tol=1e-9,
            abs_tol=0.0,
        ):
            raise ValueError(
                "Checkpoint input_scale does not match this NetPsi instance: "
                f"{float(input_scale)} != {self.input_scale}"
            )
        self.net.load_state_dict(checkpoint["net_state_dict"])
        self.loss_history = checkpoint.get("loss_history", [])
        if load_omega:
            self.omega = checkpoint.get("omega", self.omega)
        return checkpoint

    def load(self, path: str, load_omega: bool = True) -> Dict:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        return self.load_checkpoint(checkpoint, load_omega=load_omega)

    def _move_optimizer_state(self, device: str) -> None:
        if self.optimizer is None:
            return
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)

    def to(self, device: str):
        self.device = device
        self.net = self.net.to(device)
        self.sigma_distribution = self.sigma_distribution.to(device)
        self.A_distribution = self.A_distribution.to(device)
        self._move_optimizer_state(device)
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")
