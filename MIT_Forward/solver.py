"""
Forward MIT eddy-current solver.

Main flow:

    prescribed A0(r) -> PINN psi(r) -> J(r) -> optional B_s(x)
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import torch

try:
    from .A_distribution import ADistribution
    from .B_distribution import BDistribution
    from .net_J import NetJ
    from .net_psi import NetPsi
    from .secondary_field import SecondaryFieldCalculator
    from .sigma_distribution import SigmaDistribution
    from .utils import select_device
except ImportError:  # pragma: no cover - script-style imports.
    from A_distribution import ADistribution
    from B_distribution import BDistribution
    from net_J import NetJ
    from net_psi import NetPsi
    from secondary_field import SecondaryFieldCalculator
    from sigma_distribution import SigmaDistribution
    from utils import select_device


class EddyCurrentSolver:
    """
    MIT forward solver using a prescribed vector potential.

    Required inputs are sigma_distribution, A_distribution, and frequency.
    B_distribution is optional and only used for validation of curl(A).
    """

    def __init__(
        self,
        sigma_distribution: SigmaDistribution,
        A_distribution: ADistribution,
        frequency: float,
        device: str = "cpu",
        use_gpu: bool = False,
        B_distribution: Optional[BDistribution] = None,
    ):
        self.device = select_device(device, use_gpu=use_gpu)

        self.sigma_distribution = sigma_distribution.to(self.device)
        self.A_distribution = A_distribution.to(self.device)
        self.B_distribution = B_distribution.to(self.device) if B_distribution is not None else None
        self.frequency = float(frequency)
        if not math.isfinite(self.frequency) or self.frequency <= 0:
            raise ValueError("frequency must be a positive finite value")
        self.omega = 2 * math.pi * self.frequency

        self.net_psi: Optional[NetPsi] = None
        self.net_J: Optional[NetJ] = None
        self.secondary_field_calculator: Optional[SecondaryFieldCalculator] = None
        self.training_history = {"psi_loss": []}

    def solve(
        self,
        hidden_layers_psi: Sequence[int] = (64, 64, 64, 64),
        activation: str = "tanh",
        input_scale: float = 10.0,
        n_epochs_psi: int = 10000,
        batch_size_inside_psi: int = 256,
        batch_size_boundary_psi: int = 128,
        learning_rate_psi: float = 1e-3,
        beta4: float = 1.0,
        beta5: float = 1.0,
        beta_gauge: float = 0.0,
        print_every: int = 500,
        verbose: bool = True,
        save_models: bool = False,
        model_path_psi: str = "model_psi.pt",
        use_fixed_dataset: bool = False,
        fixed_dataset_inside_psi: int = 10000,
        fixed_dataset_boundary_psi: int = 5000,
        print_loss_components: bool = False,
        weight_decay_psi: float = 0.0,
        clip_grad_norm_psi: float = 0.0,
        loss_scale_psi: Optional[float] = None,
    ) -> NetJ:
        if int(self.sigma_distribution.mask.sum().item()) == 0:
            raise ValueError("sigma_distribution has no active conductor cells; set conductivity before solve().")
        if save_models and not model_path_psi:
            raise ValueError("model_path_psi must not be empty when save_models=True")

        if verbose:
            print("=" * 60)
            print("Starting Eddy Current Solver")
            print("=" * 60)
            print(f"Frequency: {self.frequency} Hz")
            print(f"Angular frequency: {self.omega:.6e} rad/s")
            print(f"Device: {self.device}")
            print(f"Use fixed dataset: {use_fixed_dataset}")
            print("=" * 60)
            print("\n[Step 1/3] Using prescribed vector potential A_distribution")
            print("[Step 2/3] Training NetPsi for scalar potential psi")
            print("-" * 60)

        if loss_scale_psi is None:
            _, sigma_vals = self.sigma_distribution.get_conductivity_distribution()
            if len(sigma_vals) > 0:
                sigma_avg = sigma_vals.mean().item()
                loss_scale_psi = max(sigma_avg * self.omega, 1.0)
            else:
                loss_scale_psi = 1.0
            if verbose:
                print(f"[Info] Auto-computed residual scale loss_scale_psi = {loss_scale_psi:.4e}")
        else:
            loss_scale_psi = float(loss_scale_psi)
        if not math.isfinite(loss_scale_psi) or loss_scale_psi < 0:
            raise ValueError("loss_scale_psi must be non-negative or None")
        if loss_scale_psi == 0:
            loss_scale_psi = 1.0
        if use_fixed_dataset and (fixed_dataset_inside_psi <= 0 or fixed_dataset_boundary_psi <= 0):
            raise ValueError("fixed dataset sizes must be positive when use_fixed_dataset=True")

        self.net_psi = NetPsi(
            sigma_distribution=self.sigma_distribution,
            A_distribution=self.A_distribution,
            omega=self.omega,
            hidden_layers=hidden_layers_psi,
            activation=activation,
            input_scale=input_scale,
            device=self.device,
        )

        if use_fixed_dataset:
            if verbose:
                print(
                    "Sampling fixed dataset for NetPsi: "
                    f"{fixed_dataset_inside_psi} inside points, "
                    f"{fixed_dataset_boundary_psi} boundary points"
                )
            inside_points_psi = self.sigma_distribution.sample_inside_points(fixed_dataset_inside_psi)
            boundary_points_psi, boundary_normals_psi = self.sigma_distribution.sample_boundary_points(
                fixed_dataset_boundary_psi
            )
            loss_history_psi = self.net_psi.train_with_fixed_dataset(
                inside_points=inside_points_psi,
                boundary_points=boundary_points_psi,
                boundary_normals=boundary_normals_psi,
                n_epochs=n_epochs_psi,
                batch_size_inside=batch_size_inside_psi,
                batch_size_boundary=batch_size_boundary_psi,
                beta4=beta4,
                beta5=beta5,
                beta_gauge=beta_gauge,
                learning_rate=learning_rate_psi,
                print_every=print_every,
                verbose=verbose,
                print_loss_components=print_loss_components,
                weight_decay=weight_decay_psi,
                clip_grad_norm=clip_grad_norm_psi,
                loss_scale=loss_scale_psi,
            )
        else:
            loss_history_psi = self.net_psi.train(
                n_epochs=n_epochs_psi,
                batch_size_inside=batch_size_inside_psi,
                batch_size_boundary=batch_size_boundary_psi,
                beta4=beta4,
                beta5=beta5,
                beta_gauge=beta_gauge,
                learning_rate=learning_rate_psi,
                print_every=print_every,
                verbose=verbose,
                print_loss_components=print_loss_components,
                weight_decay=weight_decay_psi,
                clip_grad_norm=clip_grad_norm_psi,
                loss_scale=loss_scale_psi,
            )

        self.training_history["psi_loss"] = loss_history_psi

        if save_models:
            Path(model_path_psi).parent.mkdir(parents=True, exist_ok=True)
            self.net_psi.save(model_path_psi)
            if verbose:
                print(f"Model psi saved to {model_path_psi}")

        if verbose:
            print("\n[Step 3/3] Creating NetJ and SecondaryFieldCalculator")
            print("=" * 60)

        self.net_J = NetJ(
            A_distribution=self.A_distribution,
            net_psi=self.net_psi,
            sigma_distribution=self.sigma_distribution,
            omega=self.omega,
            device=self.device,
        )
        self.secondary_field_calculator = SecondaryFieldCalculator(
            net_J=self.net_J,
            sigma_distribution=self.sigma_distribution,
            device=self.device,
        )
        return self.net_J

    def _ensure_solved(self):
        if self.net_J is None:
            raise RuntimeError("Solver has not been run. Call solve() or load_pretrained_psi() first.")

    def get_J_at_points(self, points: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return J_amp(points) by default; pass return_complex=True for phasor J."""
        self._ensure_solved()
        return self.net_J.get_J(points, **kwargs)

    def get_J_magnitude_at_points(self, points: torch.Tensor) -> torch.Tensor:
        self._ensure_solved()
        return self.net_J.get_J_magnitude(points)

    def get_primary_B_at_points(self, points: torch.Tensor) -> torch.Tensor:
        """Return curl(A0) in T."""
        return self.A_distribution.get_curl_A(points)

    def get_secondary_B_at_points(self, sensor_points: torch.Tensor, **kwargs) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        Return secondary magnetic field B_s at sensor points.

        Default return is real amplitude B_s_amp in T.  Pass return_complex=True
        to compute the complex phasor field.
        """
        self._ensure_solved()
        if self.secondary_field_calculator is None:
            raise RuntimeError("SecondaryFieldCalculator has not been initialized.")
        return self.secondary_field_calculator.compute_Bs(sensor_points, **kwargs)

    def get_total_B_at_points(self, sensor_points: torch.Tensor, include_primary: bool = True, **kwargs):
        secondary_result = self.get_secondary_B_at_points(sensor_points, **kwargs)
        if isinstance(secondary_result, dict):
            if not include_primary:
                return secondary_result
            B_s = secondary_result["B_secondary"]
            B_primary = self.get_primary_B_at_points(sensor_points)
            if B_s.is_complex():
                B_primary = B_primary.to(B_s.dtype)
            result = dict(secondary_result)
            result["B_total"] = B_primary + B_s
            return result

        B_s = secondary_result
        if not include_primary:
            return B_s
        B_primary = self.get_primary_B_at_points(sensor_points)
        if B_s.is_complex():
            B_primary = B_primary.to(B_s.dtype)
        return B_primary + B_s

    def get_training_history(self) -> Dict[str, list[float]]:
        return {key: list(values) for key, values in self.training_history.items()}

    def load_pretrained_psi(
        self,
        model_path_psi: str,
        hidden_layers_psi: Sequence[int] = (64, 64, 64, 64),
        activation: str = "tanh",
        input_scale: float = 10.0,
    ):
        """
        Load only the psi model, then rebuild NetJ and SecondaryFieldCalculator
        from the current sigma_distribution and A_distribution.

        hidden_layers_psi, activation, and input_scale are fallback values for
        old checkpoints that do not store architecture metadata.
        """
        checkpoint = torch.load(model_path_psi, map_location=self.device, weights_only=False)
        hidden_layers_psi = list(checkpoint.get("hidden_layers", hidden_layers_psi))
        activation = checkpoint.get("activation", activation)
        input_scale = float(checkpoint.get("input_scale", input_scale))
        self.net_psi = NetPsi(
            sigma_distribution=self.sigma_distribution,
            A_distribution=self.A_distribution,
            omega=self.omega,
            hidden_layers=hidden_layers_psi,
            activation=activation,
            input_scale=input_scale,
            device=self.device,
        )
        checkpoint = self.net_psi.load_checkpoint(checkpoint, load_omega=False)
        checkpoint_omega = checkpoint.get("omega")
        if checkpoint_omega is not None and not math.isclose(float(checkpoint_omega), float(self.omega), rel_tol=1e-9):
            warnings.warn(
                "Loaded psi checkpoint omega differs from this solver omega; "
                f"checkpoint={float(checkpoint_omega):.12g}, solver={float(self.omega):.12g}. "
                "NetJ uses the solver omega.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.net_J = NetJ(
            A_distribution=self.A_distribution,
            net_psi=self.net_psi,
            sigma_distribution=self.sigma_distribution,
            omega=self.omega,
            device=self.device,
        )
        self.secondary_field_calculator = SecondaryFieldCalculator(
            net_J=self.net_J,
            sigma_distribution=self.sigma_distribution,
            device=self.device,
        )
        self.training_history["psi_loss"] = self.net_psi.loss_history
        return self.net_J

    def to(self, device: str):
        self.device = select_device(device)
        self.sigma_distribution = self.sigma_distribution.to(self.device)
        self.A_distribution = self.A_distribution.to(self.device)
        if self.B_distribution is not None:
            self.B_distribution = self.B_distribution.to(self.device)
        if self.net_psi is not None:
            self.net_psi = self.net_psi.to(self.device)
        if self.net_J is not None:
            self.net_J = self.net_J.to(self.device)
        if self.secondary_field_calculator is not None:
            self.secondary_field_calculator = self.secondary_field_calculator.to(self.device)
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")
