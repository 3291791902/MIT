"""
Verification helpers for the refactored MIT forward solver.

The checks match the real-amplitude convention:

    J_amp = -sigma * (omega*A0 + grad(psi))

and secondary fields are computed from J_amp by Biot-Savart integration unless
return_complex=True is explicitly requested.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch

try:
    from .secondary_field import SecondaryFieldCalculator
    from .sigma_distribution import SigmaDistribution
except ImportError:  # pragma: no cover - script-style imports.
    from secondary_field import SecondaryFieldCalculator
    from sigma_distribution import SigmaDistribution


def _prepare_points(points: torch.Tensor, device: str, requires_grad: bool = False) -> torch.Tensor:
    if isinstance(points, torch.Tensor):
        points = points.to(device=device, dtype=torch.float32)
    else:
        points = torch.as_tensor(points, dtype=torch.float32, device=device)
    if points.dim() != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if not torch.isfinite(points).all():
        raise ValueError("points must not contain NaN or Inf")
    if requires_grad and not points.requires_grad:
        points = points.clone().requires_grad_(True)
    return points


def _component_gradient(
    component: torch.Tensor,
    points: torch.Tensor,
    axis: int,
    create_graph: bool = True,
) -> torch.Tensor:
    if not component.requires_grad:
        return torch.zeros(points.shape[0], dtype=points.dtype, device=points.device)
    grad = torch.autograd.grad(
        component.sum(),
        points,
        create_graph=create_graph,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if grad is None:
        return torch.zeros(points.shape[0], dtype=points.dtype, device=points.device)
    return grad[:, axis]


def compute_vector_divergence(
    vector_field: torch.Tensor,
    points: torch.Tensor,
    create_graph: bool = True,
) -> torch.Tensor:
    """Return div(vector_field) with shape (N,)."""
    div = torch.zeros(points.shape[0], dtype=points.dtype, device=points.device)
    for axis in range(3):
        div = div + _component_gradient(vector_field[:, axis], points, axis, create_graph=create_graph)
    return div


def compute_error_metrics(residual: torch.Tensor) -> Dict[str, float]:
    """Return RMSE, max, mean absolute error, and L2 norm for a residual."""
    residual = residual.detach().flatten()
    if residual.numel() == 0:
        return {"rmse": 0.0, "max_error": 0.0, "mean_abs_error": 0.0, "l2_norm": 0.0}
    abs_res = torch.abs(residual)
    return {
        "rmse": torch.sqrt(torch.mean(abs_res ** 2)).item(),
        "max_error": torch.max(abs_res).item(),
        "mean_abs_error": torch.mean(abs_res).item(),
        "l2_norm": torch.sqrt(torch.sum(abs_res ** 2)).item(),
    }


def compute_relative_error(approx: torch.Tensor, exact: torch.Tensor, eps: float = 1e-12) -> Dict[str, float]:
    """Return RMSE and RMSE normalized by the RMS magnitude of exact."""
    diff = approx - exact
    rmse = torch.sqrt(torch.mean(torch.abs(diff.flatten()) ** 2)).item()
    exact_rms = torch.sqrt(torch.mean(torch.abs(exact.flatten()) ** 2)).item()
    return {
        "rmse": rmse,
        "global_rel_error": rmse / (exact_rms + eps),
        "max_abs_error": torch.max(torch.abs(diff)).item() if diff.numel() else 0.0,
    }


def verify_A_distribution(
    A_distribution,
    test_points: torch.Tensor,
    B_reference=None,
    check_divergence: bool = True,
    device: str = "cpu",
) -> Dict:
    """
    Verify prescribed A0.

    test_points has shape (N, 3).  If B_reference is supplied it may be an
    object with interpolate_B(points) or get_B(points), or a tensor with shape
    (N, 3).  No A|boundary=0 condition is checked.
    """
    points = _prepare_points(test_points, device, requires_grad=True)
    errors: Dict[str, Dict] = {}

    with torch.enable_grad():
        if check_divergence:
            div_A = A_distribution.compute_divergence(points)
            errors["div_A"] = compute_error_metrics(div_A)

        if B_reference is not None:
            curl_A = A_distribution.get_curl_A(points)
            if isinstance(B_reference, torch.Tensor):
                B_exact = B_reference.to(device)
            elif hasattr(B_reference, "interpolate_B"):
                B_exact = B_reference.interpolate_B(points, requires_grad=False, out_of_bounds="raise")
            elif hasattr(B_reference, "get_B"):
                B_exact = B_reference.get_B(points)
            else:
                raise ValueError("B_reference must be a tensor or B distribution object")
            errors["curl_A"] = compute_error_metrics(curl_A - B_exact)

    return errors


def compute_div_sigma_grad_psi(sigma_dist, net_psi, points: torch.Tensor) -> torch.Tensor:
    points = points.clone().requires_grad_(True)
    sigma = sigma_dist.interpolate_conductivity(points, requires_grad=True, out_of_bounds="raise")
    psi = net_psi.net(points)
    if psi.requires_grad:
        grad_psi = torch.autograd.grad(
            psi.sum(),
            points,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
    else:
        grad_psi = None
    if grad_psi is None:
        grad_psi = torch.zeros_like(points)
    return compute_vector_divergence(sigma.unsqueeze(-1) * grad_psi, points, create_graph=True)


def compute_div_sigma_omega_A(sigma_dist, A_distribution, omega: float, points: torch.Tensor) -> torch.Tensor:
    points = points.clone().requires_grad_(True)
    sigma = sigma_dist.interpolate_conductivity(points, requires_grad=True, out_of_bounds="raise")
    A = A_distribution.get_A(points)
    if getattr(A_distribution, "mode", None) == "function" and not A.requires_grad:
        raise RuntimeError(
            "A_distribution.from_function returned values without autograd history. "
            "Use torch operations in func(points) when divergence is required."
        )
    return compute_vector_divergence(sigma.unsqueeze(-1) * omega * A, points, create_graph=True)


def verify_psi_solution(
    net_psi,
    sigma_dist,
    A_distribution,
    omega: float,
    test_points_inside: torch.Tensor,
    test_points_boundary: Optional[torch.Tensor] = None,
    test_normals: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> Dict:
    """Verify psi PDE residual and insulating boundary residual."""
    if hasattr(net_psi.net, "eval"):
        net_psi.net.eval()
    inside = _prepare_points(test_points_inside, device, requires_grad=True)
    errors: Dict[str, Dict] = {}

    with torch.enable_grad():
        pde = (
            compute_div_sigma_grad_psi(sigma_dist, net_psi, inside)
            + compute_div_sigma_omega_A(sigma_dist, A_distribution, omega, inside)
        )
        errors["pde_psi"] = compute_error_metrics(pde)

        if test_points_boundary is not None and test_normals is not None:
            boundary = _prepare_points(test_points_boundary, device, requires_grad=True)
            normals = test_normals.to(device)
            grad_psi = net_psi.get_grad_psi(boundary, create_graph=True, retain_graph=True)
            A_boundary = A_distribution.get_A(boundary)
            residual = torch.sum((omega * A_boundary + grad_psi) * normals, dim=1)
            errors["boundary_psi"] = compute_error_metrics(residual)

    if hasattr(net_psi.net, "train"):
        net_psi.net.train()
    return errors


def _manual_J(sigma_dist, A_distribution, net_psi, omega: float, points: torch.Tensor, create_graph: bool):
    points = points.clone().requires_grad_(True)
    sigma = sigma_dist.interpolate_conductivity(
        points,
        requires_grad=create_graph,
        out_of_bounds="raise",
    )
    A = A_distribution.get_A(points)
    grad_psi = net_psi.get_grad_psi(points, create_graph=create_graph, retain_graph=True)
    return -sigma.unsqueeze(-1) * (omega * A + grad_psi), points


def verify_J_solution(
    net_J,
    sigma_dist,
    A_distribution,
    net_psi,
    omega: float,
    test_points: torch.Tensor,
    test_points_boundary: Optional[torch.Tensor] = None,
    test_normals: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> Dict:
    """Verify J consistency, div(J), and optional J dot n boundary residual."""
    points = _prepare_points(test_points, device, requires_grad=False)
    errors: Dict[str, Dict] = {}

    with torch.enable_grad():
        J_from_net = net_J.get_J(points)
        J_manual, _ = _manual_J(sigma_dist, A_distribution, net_psi, omega, points, create_graph=False)
        errors["J_consistency"] = compute_error_metrics(J_from_net - J_manual)

        J_for_div, div_points = _manual_J(sigma_dist, A_distribution, net_psi, omega, points, create_graph=True)
        errors["div_J"] = compute_error_metrics(compute_vector_divergence(J_for_div, div_points, create_graph=True))

        J_magnitude = torch.norm(J_from_net.detach(), dim=1)
        errors["J_magnitude_stats"] = {
            "mean": torch.mean(J_magnitude).item() if J_magnitude.numel() else 0.0,
            "std": torch.std(J_magnitude).item() if J_magnitude.numel() > 1 else 0.0,
            "min": torch.min(J_magnitude).item() if J_magnitude.numel() else 0.0,
            "max": torch.max(J_magnitude).item() if J_magnitude.numel() else 0.0,
        }

        if test_points_boundary is not None and test_normals is not None:
            boundary = _prepare_points(test_points_boundary, device, requires_grad=False)
            normals = test_normals.to(device)
            J_boundary = net_J.get_J(boundary)
            errors["J_dot_n"] = compute_error_metrics(torch.sum(J_boundary * normals, dim=1))

    return errors


class _ConstantNetJ:
    def __init__(self, J_value, device: str = "cpu"):
        self.J_value = torch.tensor(J_value, dtype=torch.float32, device=device)
        self.device = device

    def get_J(self, points, return_complex: bool = False, create_graph: bool = False):
        values = self.J_value.to(points.device, points.dtype).expand(points.shape[0], 3)
        if return_complex:
            return values.to(torch.complex64) * (-1j)
        return values

    def to(self, device: str):
        self.device = device
        self.J_value = self.J_value.to(device)
        return self


class _UniformBCylinderCurrentNetJ:
    """Analytic azimuthal current induced by uniform B_z with psi=0."""

    def __init__(
        self,
        conductivity: float,
        B0: float,
        frequency: float,
        device: str = "cpu",
    ):
        self.conductivity = float(conductivity)
        self.B0 = float(B0)
        self.frequency = float(frequency)
        self.omega = 2.0 * math.pi * self.frequency
        self.device = device

    def get_J(self, points, return_complex: bool = False, create_graph: bool = False):
        del create_graph
        points = points.to(self.device)
        scale = 0.5 * self.conductivity * self.omega * self.B0
        J = torch.zeros_like(points)
        # A = 0.5 * B x r = (-B0*y/2, B0*x/2, 0), so J = -sigma*omega*A.
        J[:, 0] = scale * points[:, 1]
        J[:, 1] = -scale * points[:, 0]
        if return_complex:
            cdtype = torch.complex128 if J.dtype == torch.float64 else torch.complex64
            return (1j) * J.to(cdtype)
        return J

    def to(self, device: str):
        self.device = device
        return self


def _single_voxel_sigma(device: str = "cpu") -> SigmaDistribution:
    sigma = SigmaDistribution(
        coord_range=((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)),
        grid_size=(1, 1, 1),
        device=device,
    )
    mask = torch.ones((1, 1, 1), dtype=torch.bool, device=device)
    sigma.set_conductivity_in_mask(mask, 1.0)
    return sigma


def _cylinder_sigma(
    radius: float,
    height: float,
    coord_half_width: float,
    coord_half_height: float,
    grid_size,
    device: str,
) -> SigmaDistribution:
    try:
        from .distribution import Cylinder
    except ImportError:  # pragma: no cover - script-style imports.
        from distribution import Cylinder

    sigma = SigmaDistribution(
        coord_range=(
            (-coord_half_width, coord_half_width),
            (-coord_half_width, coord_half_width),
            (-coord_half_height, coord_half_height),
        ),
        grid_size=grid_size,
        device=device,
    )
    sigma.set_conductivity_in_shape(
        Cylinder(center=(0.0, 0.0, 0.0), radius=radius, height=height, axis="z"),
        1.0,
    )
    return sigma


def verify_azimuthal_current_cylinder_midplane_symmetry(
    device: str = "cpu",
    radius: float = 0.006,
    height: float = 0.012,
    grid_size=(24, 24, 12),
    n_sensor_per_dim: int = 17,
    quad_order: int = 3,
    eps: float = 1e-30,
) -> Dict:
    """
    Verify that an analytic azimuthal cylinder current produces axial B_s on z=0.

    For a rotationally symmetric ring-current distribution, the midplane field
    should satisfy sqrt(Bx^2 + By^2) / (|Bz| + eps) ~= 0.  The numerical result
    is a voxelized symmetry check for the Biot-Savart implementation.
    """
    coord_half_width = 0.015
    coord_half_height = 0.008
    sigma = _cylinder_sigma(radius, height, coord_half_width, coord_half_height, grid_size, device)
    net_J = _UniformBCylinderCurrentNetJ(conductivity=1.0, B0=1.0, frequency=1.0, device=device)
    calc = SecondaryFieldCalculator(net_J, sigma, device=device)

    xy = torch.linspace(-0.014, 0.014, n_sensor_per_dim, device=device)
    grid_x, grid_y = torch.meshgrid(xy, xy, indexing="xy")
    sensor_points = torch.stack(
        [grid_x.flatten(), grid_y.flatten(), torch.zeros(grid_x.numel(), device=device)],
        dim=1,
    )
    B = calc.compute_Bs(
        sensor_points,
        quad_order=quad_order,
        min_distance=0.5 * min(sigma.dx, sigma.dy, sigma.dz),
        source_chunk_size=65536,
        sensor_chunk_size=512,
    )
    B_perp = torch.sqrt(B[:, 0] ** 2 + B[:, 1] ** 2)
    ratio = B_perp / (torch.abs(B[:, 2]) + eps)
    return {
        "midplane_perp_to_Bz_ratio_mean": torch.mean(ratio).item(),
        "midplane_perp_to_Bz_ratio_max": torch.max(ratio).item(),
        "Bz_abs_mean_T": torch.mean(torch.abs(B[:, 2])).item(),
        "Bz_abs_max_T": torch.max(torch.abs(B[:, 2])).item(),
        "n_sensor_points": int(sensor_points.shape[0]),
        "n_source_cells": int(sigma.mask.sum().item()),
    }


def compare_uniform_cylinder_induction_scales(
    device: str = "cpu",
    radius: float = 0.01,
    height: float = 0.03,
    sensor_distance: float = 0.05,
    weak_params: Optional[Dict[str, float]] = None,
    copper_params: Optional[Dict[str, float]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compare weak-induction parameters against the previous copper/1T/10kHz case.

    The estimate uses the analytic psi=0 azimuthal current under uniform B_z and
    the same Biot-Savart voxel integral used by the solver.  It is a scale check,
    not a full coupled electromagnetic solution.
    """
    weak_params = weak_params or {"conductivity": 1.0e3, "B0": 1.0e-3, "frequency": 1.0e3}
    copper_params = copper_params or {"conductivity": 5.8e7, "B0": 1.0, "frequency": 1.0e4}
    sigma = _cylinder_sigma(
        radius=radius,
        height=height,
        coord_half_width=0.02,
        coord_half_height=0.02,
        grid_size=(16, 16, 16),
        device=device,
    )
    sensor_points = torch.tensor(
        [
            [sensor_distance, 0.0, 0.0],
            [0.0, sensor_distance, 0.0],
            [0.0, 0.0, sensor_distance],
        ],
        dtype=torch.float32,
        device=device,
    )
    source_points = sigma.get_inside_points()
    results = {}
    for label, params in [("weak", weak_params), ("copper_reference", copper_params)]:
        net_J = _UniformBCylinderCurrentNetJ(device=device, **params)
        J = net_J.get_J(source_points)
        calc = SecondaryFieldCalculator(net_J, sigma, device=device)
        B = calc.compute_Bs(sensor_points, quad_order=2, source_chunk_size=65536, sensor_chunk_size=64)
        results[label] = {
            "conductivity_S_per_m": float(params["conductivity"]),
            "B0_T": float(params["B0"]),
            "frequency_Hz": float(params["frequency"]),
            "J_mean_A_per_m2": torch.norm(J, dim=1).mean().item(),
            "J_max_A_per_m2": torch.norm(J, dim=1).max().item(),
            "Bs_sensor_mean_T": torch.norm(B, dim=1).mean().item(),
            "Bs_sensor_max_T": torch.norm(B, dim=1).max().item(),
        }
    results["ratio_copper_to_weak"] = {
        "J_max": results["copper_reference"]["J_max_A_per_m2"] / (results["weak"]["J_max_A_per_m2"] + 1e-300),
        "Bs_sensor_max": results["copper_reference"]["Bs_sensor_max_T"] / (
            results["weak"]["Bs_sensor_max_T"] + 1e-300
        ),
    }
    return results


def verify_secondary_field_tests(device: str = "cpu") -> Dict:
    """
    Run minimal Biot-Savart tests:
    zero current, single-voxel far field, and quadrature convergence.
    """
    sigma = _single_voxel_sigma(device)
    sensor = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float32, device=device)

    zero_calc = SecondaryFieldCalculator(_ConstantNetJ((0.0, 0.0, 0.0), device), sigma, device=device)
    B_zero = zero_calc.compute_Bs(sensor, quad_order=3)
    zero_error = torch.max(torch.abs(B_zero)).item()

    J0 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    calc = SecondaryFieldCalculator(_ConstantNetJ(J0.tolist(), device), sigma, device=device)
    B_far = calc.compute_Bs(sensor, quad_order=4)
    R = sensor - torch.zeros_like(sensor)
    V = (sigma.x_max - sigma.x_min) * (sigma.y_max - sigma.y_min) * (sigma.z_max - sigma.z_min)
    B_expected = (4 * math.pi * 1e-7) / (4 * math.pi) * V * torch.cross(J0.expand_as(R), R, dim=1) / (
        torch.norm(R, dim=1, keepdim=True) ** 3
    )
    far_error = compute_relative_error(B_far, B_expected)

    conv_sensor = torch.tensor([[2.0, 1.5, 3.0]], dtype=torch.float32, device=device)
    values = []
    for order in [1, 2, 3, 4]:
        values.append(calc.compute_Bs(conv_sensor, quad_order=order))
    reference = values[-1]
    convergence = []
    for order, value in zip([1, 2, 3, 4], values):
        convergence.append(
            {
                "quad_order": order,
                "B_norm": torch.norm(value).item(),
                "diff_from_order_4": torch.norm(value - reference).item(),
            }
        )

    symmetry = verify_azimuthal_current_cylinder_midplane_symmetry(device=device)

    return {
        "Bs_zero_current_error": zero_error,
        "Bs_single_voxel_far_field_error": far_error["global_rel_error"],
        "Bs_single_voxel_far_field_rmse": far_error["rmse"],
        "Bs_quad_convergence": convergence,
        "Bs_azimuthal_cylinder_midplane_symmetry": symmetry,
    }


def verify_full_solution(
    solver,
    test_points_inside: torch.Tensor,
    test_points_boundary: Optional[torch.Tensor] = None,
    test_normals: Optional[torch.Tensor] = None,
    run_Bs_tests: bool = True,
    device: str = "cpu",
) -> Dict:
    """Verify A, psi, J, and optional secondary-field tests for a solved solver."""
    errors = {"A_errors": None, "psi_errors": None, "J_errors": None, "Bs_errors": None, "summary": {}}

    if solver.A_distribution is not None:
        errors["A_errors"] = verify_A_distribution(
            solver.A_distribution,
            test_points_inside,
            B_reference=solver.B_distribution,
            device=device,
        )

    if solver.net_psi is not None:
        errors["psi_errors"] = verify_psi_solution(
            solver.net_psi,
            solver.sigma_distribution,
            solver.A_distribution,
            solver.omega,
            test_points_inside,
            test_points_boundary,
            test_normals,
            device,
        )

    if solver.net_J is not None:
        errors["J_errors"] = verify_J_solution(
            solver.net_J,
            solver.sigma_distribution,
            solver.A_distribution,
            solver.net_psi,
            solver.omega,
            test_points_inside,
            test_points_boundary,
            test_normals,
            device,
        )

    if run_Bs_tests:
        errors["Bs_errors"] = verify_secondary_field_tests(device=device)

    errors["summary"] = _compute_summary(errors)
    return errors


def _compute_summary(errors: Dict) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    if errors.get("A_errors"):
        A = errors["A_errors"]
        summary["A_div_rmse"] = A.get("div_A", {}).get("rmse", float("nan"))
        if "curl_A" in A:
            summary["A_curl_B_rmse"] = A["curl_A"].get("rmse", float("nan"))
    if errors.get("psi_errors"):
        P = errors["psi_errors"]
        summary["psi_pde_rmse"] = P.get("pde_psi", {}).get("rmse", float("nan"))
        summary["psi_boundary_rmse"] = P.get("boundary_psi", {}).get("rmse", float("nan"))
    if errors.get("J_errors"):
        J = errors["J_errors"]
        summary["J_consistency_rmse"] = J.get("J_consistency", {}).get("rmse", float("nan"))
        summary["div_J_rmse"] = J.get("div_J", {}).get("rmse", float("nan"))
        summary["J_dot_n_rmse"] = J.get("J_dot_n", {}).get("rmse", float("nan"))
    if errors.get("Bs_errors"):
        B = errors["Bs_errors"]
        summary["Bs_zero_current_error"] = B.get("Bs_zero_current_error", float("nan"))
        summary["Bs_single_voxel_far_field_error"] = B.get("Bs_single_voxel_far_field_error", float("nan"))
        symmetry = B.get("Bs_azimuthal_cylinder_midplane_symmetry")
        if symmetry:
            summary["Bs_midplane_perp_to_Bz_ratio_mean"] = symmetry.get(
                "midplane_perp_to_Bz_ratio_mean", float("nan")
            )
            summary["Bs_midplane_perp_to_Bz_ratio_max"] = symmetry.get(
                "midplane_perp_to_Bz_ratio_max", float("nan")
            )
    return summary


def print_verification_report(errors: Dict, title: str = "Verification Report"):
    """Print a compact verification report."""
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)

    if errors.get("A_errors"):
        print("\n[Vector Potential A]")
        for key, metrics in errors["A_errors"].items():
            print(f"  {key}: RMSE={metrics['rmse']:.6e}, Max={metrics['max_error']:.6e}")

    if errors.get("psi_errors"):
        print("\n[Scalar Potential psi]")
        for key, metrics in errors["psi_errors"].items():
            print(f"  {key}: RMSE={metrics['rmse']:.6e}, Max={metrics['max_error']:.6e}")

    if errors.get("J_errors"):
        print("\n[Current Density J]")
        for key, metrics in errors["J_errors"].items():
            if key == "J_magnitude_stats":
                print(
                    "  J_magnitude_stats: "
                    f"mean={metrics['mean']:.6e}, std={metrics['std']:.6e}, "
                    f"min={metrics['min']:.6e}, max={metrics['max']:.6e}"
                )
            else:
                print(f"  {key}: RMSE={metrics['rmse']:.6e}, Max={metrics['max_error']:.6e}")

    if errors.get("Bs_errors"):
        print("\n[Secondary Field Bs]")
        B = errors["Bs_errors"]
        print(f"  Bs_zero_current_error: {B['Bs_zero_current_error']:.6e}")
        print(f"  Bs_single_voxel_far_field_error: {B['Bs_single_voxel_far_field_error']:.6e}")
        print("  Bs_quad_convergence:")
        for item in B["Bs_quad_convergence"]:
            print(
                f"    order {item['quad_order']}: "
                f"|B|={item['B_norm']:.6e}, diff_from_order_4={item['diff_from_order_4']:.6e}"
            )
        if "Bs_azimuthal_cylinder_midplane_symmetry" in B:
            s = B["Bs_azimuthal_cylinder_midplane_symmetry"]
            print("  Azimuthal cylinder midplane symmetry:")
            print(f"    mean sqrt(Bx^2+By^2)/(|Bz|+eps): {s['midplane_perp_to_Bz_ratio_mean']:.6e}")
            print(f"    max  sqrt(Bx^2+By^2)/(|Bz|+eps): {s['midplane_perp_to_Bz_ratio_max']:.6e}")

    if errors.get("summary"):
        print("\n[Summary]")
        for key, value in errors["summary"].items():
            print(f"  {key:35s}: {value:.6e}")

    print("=" * 70)
