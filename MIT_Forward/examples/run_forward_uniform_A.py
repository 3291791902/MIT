"""
Run the refactored MIT forward solver with a prescribed uniform-B vector potential.

The script trains psi, evaluates current density and secondary magnetic field,
runs a compact verification suite, and writes visualization outputs.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - handled at runtime.
    go = None

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from MIT_Forward.A_distribution import ADistribution
from MIT_Forward.distribution import Cylinder
from MIT_Forward.sigma_distribution import SigmaDistribution
from MIT_Forward.solver import EddyCurrentSolver
from MIT_Forward.utils import select_device
from MIT_Forward.verify import compare_uniform_cylinder_induction_scales, verify_full_solution
from MIT_Forward.visualization import _as_numpy, _sanitize_value, create_forward_visualization_report


CYLINDER_RADIUS = 0.01
CYLINDER_HEIGHT = 0.03


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive finite number")
    return parsed


def _azimuth_values(n_phi: int, device: str) -> torch.Tensor:
    if n_phi < 2:
        raise ValueError("n_phi must be >= 2")
    return torch.linspace(0.0, 2.0 * np.pi, n_phi + 1, device=device)[:-1]


def _cylindrical_points(radii: torch.Tensor, phis: torch.Tensor, z: float) -> torch.Tensor:
    rr, pp = torch.meshgrid(radii, phis, indexing="ij")
    return torch.stack(
        [
            rr.flatten() * torch.cos(pp.flatten()),
            rr.flatten() * torch.sin(pp.flatten()),
            torch.full_like(rr.flatten(), float(z)),
        ],
        dim=1,
    )


def _write_line_plot(
    series,
    x_label: str,
    y_label: str,
    title: str,
    stem: str,
    output_dir: Path,
    formats: Sequence[str],
    y_zero_line: bool = False,
    vertical_lines=(),
) -> Dict[str, str]:
    files: Dict[str, str] = {}
    if "png" in formats:
        path = output_dir / f"{stem}.png"
        fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
        for item in series:
            ax.plot(item["x"], item["y"], label=item["name"], linestyle=item.get("linestyle", "-"))
            if "y_lower" in item and "y_upper" in item:
                ax.fill_between(item["x"], item["y_lower"], item["y_upper"], alpha=0.18)
        for line in vertical_lines:
            ax.axvline(
                float(line["x"]),
                color=line.get("color", "black"),
                linewidth=line.get("linewidth", 0.9),
                linestyle=line.get("linestyle", ":"),
                label=line.get("name"),
            )
        if y_zero_line:
            ax.axhline(0.0, color="black", linewidth=0.9, linestyle=":")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        files["png"] = str(path)
    if "html" in formats:
        if go is None:
            raise RuntimeError("Plotly is not installed; HTML visualization is unavailable")
        path = output_dir / f"{stem}.html"
        fig = go.Figure()
        for item in series:
            fig.add_trace(
                go.Scatter(
                    x=item["x"],
                    y=item["y"],
                    mode="lines",
                    name=item["name"],
                    line={"dash": "dash" if item.get("linestyle") == "--" else "solid"},
                )
            )
            if "y_lower" in item and "y_upper" in item:
                fig.add_trace(
                    go.Scatter(
                        x=np.concatenate([item["x"], item["x"][::-1]]),
                        y=np.concatenate([item["y_upper"], item["y_lower"][::-1]]),
                        fill="toself",
                        mode="lines",
                        line={"width": 0},
                        name=f"{item['name']} +/- std",
                        showlegend=False,
                        opacity=0.2,
                    )
                )
        for line in vertical_lines:
            fig.add_vline(
                x=float(line["x"]),
                line_dash="dot",
                line_color=line.get("color", "black"),
                annotation_text=line.get("name"),
            )
        if y_zero_line:
            fig.add_hline(y=0.0, line_dash="dot", line_color="black")
        fig.update_layout(
            title=title,
            xaxis_title=x_label,
            yaxis_title=y_label,
            template="plotly_white",
        )
        fig.write_html(path)
        files["html"] = str(path)
    return files


def _plot_current_radial_profile_for_uniform_A(
    net_J,
    cylinder_radius: float,
    sigma_value: float,
    B0: float,
    frequency: float,
    z: float = 0.0,
    n_radial: int = 80,
    n_phi: int = 181,
    radial_extent_factor: float = 1.5,
    output_dir: str | Path = "outputs/run_forward_uniform_A",
    formats: Sequence[str] = ("png", "html"),
) -> Dict[str, str]:
    """
    Plot the uniform-B cylinder radial |J| profile for this example.

    The theory curve is |J(r)| = 0.5*sigma*omega*|B0|*r inside the cylinder
    and zero outside it.  The extended domain shows whether the learned
    current vanishes in the non-conducting exterior.
    """
    if cylinder_radius <= 0:
        raise ValueError("cylinder_radius must be positive")
    if not math.isfinite(float(radial_extent_factor)) or radial_extent_factor < 1.0:
        raise ValueError("radial_extent_factor must be a finite value >= 1.0")
    if n_radial < 2:
        raise ValueError("n_radial must be >= 2")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    r_max = float(radial_extent_factor) * float(cylinder_radius)

    (x_min, x_max), (y_min, y_max), _ = net_J.sigma_distribution.coord_range
    radial_domain_limit = min(-float(x_min), float(x_max), -float(y_min), float(y_max))
    if r_max > radial_domain_limit:
        max_factor = radial_domain_limit / float(cylinder_radius)
        raise ValueError(
            "radial_extent_factor samples outside the conductivity grid; "
            f"use a value <= {max_factor:.6g}"
        )

    radii = torch.linspace(0.0, r_max, n_radial, device=net_J.device)
    phis = _azimuth_values(n_phi, net_J.device)
    points = _cylindrical_points(radii, phis, z)
    with torch.enable_grad():
        current = net_J.get_J(points, create_graph=False)
    current_norm = torch.norm(current, dim=1).reshape(n_radial, n_phi)
    mean_norm = current_norm.mean(dim=1)
    std_norm = current_norm.std(dim=1) if n_phi > 1 else torch.zeros_like(mean_norm)

    omega = 2.0 * np.pi * float(frequency)
    theory_inside = 0.5 * float(sigma_value) * abs(omega * float(B0)) * radii
    theory = torch.where(radii <= float(cylinder_radius), theory_inside, torch.zeros_like(radii))
    r_np = _as_numpy(radii)
    mean_np = _as_numpy(mean_norm)
    std_np = _as_numpy(std_norm)

    return _write_line_plot(
        [
            {
                "x": r_np,
                "y": mean_np,
                "y_lower": np.maximum(mean_np - std_np, 0.0),
                "y_upper": mean_np + std_np,
                "name": "Numerical azimuthal mean |J|",
            },
            {
                "x": r_np,
                "y": _as_numpy(theory),
                "name": "Theory inside cylinder, zero outside",
                "linestyle": "--",
            },
        ],
        x_label="r [m]",
        y_label="|J| [A/m^2]",
        title=f"Radial current-density profile at z={z:g} m",
        stem="J_radial_profile",
        output_dir=output_dir,
        formats=formats,
        vertical_lines=({"x": float(cylinder_radius), "name": "Cylinder radius"},),
    )


def _plot_current_angle_diagnostics_for_uniform_A(
    solver,
    fixed_radius: float,
    z: float = 0.0,
    n_phi: int = 181,
    quad_order: int = 2,
    source_chunk_size: int = 32768,
    sensor_chunk_size: int = 512,
    min_distance: float | None = None,
    eps: float = 1e-30,
    output_dir: str | Path = "outputs/run_forward_uniform_A",
    formats: Sequence[str] = ("png", "html"),
) -> Dict[str, str]:
    """
    Plot uniform-B cylinder angle diagnostics versus azimuth.

    angle_to_xy_plane = atan2(|J_z|, sqrt(J_x^2 + J_y^2)).
    angle_to_tangent is measured between J_xy and the tangent line e_phi, so
    clockwise and counterclockwise tangential currents both give 0 degrees.
    angle_to_z_axis is atan2(sqrt(B_s,x^2 + B_s,y^2), |B_s,z|), so either
    axial sign is treated as zero-degree alignment with the z axis.
    """
    if not math.isfinite(float(fixed_radius)) or fixed_radius <= 0:
        raise ValueError("fixed_radius must be a positive finite value")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    phis = _azimuth_values(n_phi, solver.device)
    radii = torch.tensor([float(fixed_radius)], dtype=torch.float32, device=solver.device)
    points = _cylindrical_points(radii, phis, z)
    with torch.enable_grad():
        current = solver.net_J.get_J(points, create_graph=False)

    jxy_norm = torch.sqrt(current[:, 0] ** 2 + current[:, 1] ** 2)
    angle_to_xy = torch.rad2deg(torch.atan2(torch.abs(current[:, 2]), jxy_norm + eps))

    e_phi = torch.stack([-torch.sin(phis), torch.cos(phis)], dim=1)
    tangent_dot = torch.sum(current[:, :2] * e_phi, dim=1)
    cos_to_tangent = torch.abs(tangent_dot) / (jxy_norm + eps)
    cos_to_tangent = torch.clamp(cos_to_tangent, 0.0, 1.0)
    angle_to_tangent = torch.rad2deg(torch.acos(cos_to_tangent))

    if min_distance is None:
        sigma = solver.sigma_distribution
        min_distance = 0.5 * min(sigma.dx, sigma.dy, sigma.dz)
    B_secondary = solver.get_secondary_B_at_points(
        points,
        quad_order=quad_order,
        source_chunk_size=source_chunk_size,
        sensor_chunk_size=sensor_chunk_size,
        min_distance=min_distance,
    )
    B_secondary = B_secondary.real if B_secondary.is_complex() else B_secondary
    Bxy_norm = torch.sqrt(B_secondary[:, 0] ** 2 + B_secondary[:, 1] ** 2)
    angle_to_z_axis = torch.rad2deg(torch.atan2(Bxy_norm, torch.abs(B_secondary[:, 2]) + eps))

    phi_deg = _as_numpy(torch.rad2deg(phis))
    stem = f"J_angle_diagnostics_r{_sanitize_value(float(fixed_radius))}"
    return _write_line_plot(
        [
            {
                "x": phi_deg,
                "y": _as_numpy(angle_to_xy),
                "name": "Angle between J and xy plane",
            },
            {
                "x": phi_deg,
                "y": _as_numpy(angle_to_tangent),
                "name": "Angle between J_xy and tangent line",
            },
            {
                "x": phi_deg,
                "y": _as_numpy(angle_to_z_axis),
                "name": "Angle between B_s and z axis",
            },
        ],
        x_label="azimuth phi [deg]",
        y_label="angle [deg]",
        title=f"Current and B_s angle diagnostics at r={fixed_radius:g} m, z={z:g} m",
        stem=stem,
        output_dir=output_dir,
        formats=formats,
        y_zero_line=True,
    )


def _create_uniform_A_visualization_report(
    solver,
    output_dir: Path,
    formats: Sequence[str],
    current_slice_value: float,
    secondary_slice_value: float,
    n_current: int,
    n_secondary: int,
    quad_order: int,
    conductivity: float,
    B0: float,
    frequency: float,
    n_radial: int,
    n_phi: int,
    radial_extent_factor: float,
    angle_radius: float | None,
) -> Dict[str, Dict[str, str]]:
    files = create_forward_visualization_report(
        solver,
        output_dir=output_dir,
        plane="z",
        current_slice_value=current_slice_value,
        secondary_slice_value=secondary_slice_value,
        n_current=n_current,
        n_secondary=n_secondary,
        quad_order=quad_order,
        formats=formats,
    )
    files["current_radial_profile"] = _plot_current_radial_profile_for_uniform_A(
        solver.net_J,
        cylinder_radius=CYLINDER_RADIUS,
        sigma_value=conductivity,
        B0=B0,
        frequency=frequency,
        z=current_slice_value,
        n_radial=n_radial,
        n_phi=n_phi,
        radial_extent_factor=radial_extent_factor,
        output_dir=output_dir,
        formats=formats,
    )
    if angle_radius is None:
        angle_radius = 0.8 * CYLINDER_RADIUS
    files["current_angle_diagnostics"] = _plot_current_angle_diagnostics_for_uniform_A(
        solver,
        fixed_radius=float(angle_radius),
        z=current_slice_value,
        n_phi=n_phi,
        quad_order=quad_order,
        output_dir=output_dir,
        formats=formats,
    )
    return files


def _parse_args():
    parser = argparse.ArgumentParser(description="Run a uniform-primary-field MIT forward example.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Execution device.")
    parser.add_argument("--epochs", type=_positive_int, default=500, help="Number of psi training epochs.")
    parser.add_argument("--conductivity", type=_positive_float, default=1.0e3, help="Cylinder conductivity in S/m.")
    parser.add_argument("--B0", type=_positive_float, default=1.0e-3, help="Uniform primary B_z amplitude in T.")
    parser.add_argument("--frequency", type=_positive_float, default=1.0e3, help="Excitation frequency in Hz.")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent.parent / "outputs" / "run_forward_uniform_A"),
        help="Directory for figures.",
    )
    parser.add_argument(
        "--viz-grid",
        type=_positive_int,
        default=41,
        help="Grid size for sigma and current visualizations.",
    )
    parser.add_argument(
        "--secondary-viz-grid",
        type=_positive_int,
        default=25,
        help="Grid size for secondary-B visualization.",
    )
    parser.add_argument("--angle-radius", type=float, default=None, help="Radius for current-angle diagnostics in m.")
    parser.add_argument(
        "--radial-samples",
        type=_positive_int,
        default=80,
        help="Number of radii in the radial |J| plot.",
    )
    parser.add_argument(
        "--radial-extent-factor",
        type=float,
        default=1.5,
        help="Maximum radial-profile radius as a multiple of the cylinder radius.",
    )
    parser.add_argument(
        "--angle-samples",
        type=_positive_int,
        default=181,
        help="Number of azimuth samples in angle plots.",
    )
    parser.add_argument(
        "--quad-order",
        type=_positive_int,
        default=2,
        help="Gauss-Legendre order for secondary-B integration.",
    )
    parser.add_argument("--no-html", action="store_true", help="Disable Plotly HTML output and write PNG only.")
    parser.add_argument("--seed", type=int, default=7, help="Torch random seed.")
    return parser.parse_args()


def _build_sigma_distribution(device: str, conductivity: float) -> SigmaDistribution:
    sigma_dist = SigmaDistribution(
        coord_range=((-0.02, 0.02), (-0.02, 0.02), (-0.02, 0.02)),
        grid_size=(12, 12, 12),
        device=device,
    )
    sigma_dist.set_conductivity_in_shape(
        Cylinder(center=(0.0, 0.0, 0.0), radius=CYLINDER_RADIUS, height=CYLINDER_HEIGHT, axis="z"),
        conductivity=conductivity,
    )
    return sigma_dist


def _print_summary(summary):
    print("Verification summary:")
    for key, value in summary.items():
        print(f"  {key}: {value:.6e}")


def main():
    args = _parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = select_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Running MIT forward example")
    print(f"  Device: {device}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Conductivity: {args.conductivity:.6e} S/m")
    print(f"  Primary B0: {args.B0:.6e} T")
    print(f"  Frequency: {args.frequency:.6e} Hz")
    print(f"  Output directory: {output_dir}")

    sigma_dist = _build_sigma_distribution(device, args.conductivity)
    A_dist = ADistribution.from_uniform_B(
        B_value=(0.0, 0.0, args.B0),
        origin=(0.0, 0.0, 0.0),
        device=device,
    )

    solver = EddyCurrentSolver(
        sigma_distribution=sigma_dist,
        A_distribution=A_dist,
        frequency=args.frequency,
        device=device,
    )

    solver.solve(
        hidden_layers_psi=[128, 128, 128, 128],
        activation="silu",
        n_epochs_psi=args.epochs,
        batch_size_inside_psi=128,
        batch_size_boundary_psi=64,
        learning_rate_psi=1e-4,
        beta4=1.0,
        beta5=1.0,
        beta_gauge=1e-4,
        print_every=max(1, args.epochs // 10),
        verbose=True,
    )

    sensor_points = torch.tensor(
        [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]],
        dtype=torch.float32,
        device=device,
    )
    B_secondary = solver.get_secondary_B_at_points(
        sensor_points,
        quad_order=args.quad_order,
        source_chunk_size=32768,
        sensor_chunk_size=64,
    )
    print("Secondary magnetic-field amplitude at sensors [T]:")
    print(B_secondary.detach().cpu())

    inside_eval, J_eval, J_eval_mag = solver.net_J.evaluate_inside_object(512)
    print("Current-density amplitude scale inside the conductor:")
    if len(inside_eval) > 0:
        print(f"  mean |J|: {J_eval_mag.mean().item():.6e} A/m^2")
        print(f"  max  |J|: {J_eval_mag.max().item():.6e} A/m^2")
    print(f"  max sensor |B_s|: {torch.norm(B_secondary, dim=1).max().item():.6e} T")

    inside_points = sigma_dist.sample_inside_points(64, avoid_boundary=True)
    if len(inside_points) == 0:
        inside_points = sigma_dist.sample_inside_points(64)
    boundary_points, boundary_normals = sigma_dist.sample_boundary_points(64)
    verification = verify_full_solution(
        solver,
        inside_points,
        boundary_points,
        boundary_normals,
        run_Bs_tests=True,
        device=device,
    )
    _print_summary(verification["summary"])

    scale_comparison = compare_uniform_cylinder_induction_scales(device=device)
    print("Weak-induction scale comparison against copper/1T/10kHz reference:")
    for label in ["weak", "copper_reference"]:
        values = scale_comparison[label]
        print(
            f"  {label}: sigma={values['conductivity_S_per_m']:.3e} S/m, "
            f"B0={values['B0_T']:.3e} T, f={values['frequency_Hz']:.3e} Hz, "
            f"max |J|={values['J_max_A_per_m2']:.3e} A/m^2, "
            f"max sensor |B_s|={values['Bs_sensor_max_T']:.3e} T"
        )
    ratio = scale_comparison["ratio_copper_to_weak"]
    print(
        "  copper_reference / weak ratios: "
        f"max |J|={ratio['J_max']:.3e}, max sensor |B_s|={ratio['Bs_sensor_max']:.3e}"
    )

    formats = ("png",) if args.no_html else ("png", "html")
    files = _create_uniform_A_visualization_report(
        solver,
        output_dir=output_dir,
        formats=formats,
        current_slice_value=0.0,
        secondary_slice_value=0.0,
        n_current=args.viz_grid,
        n_secondary=args.secondary_viz_grid,
        quad_order=args.quad_order,
        conductivity=args.conductivity,
        B0=args.B0,
        frequency=args.frequency,
        n_radial=args.radial_samples,
        n_phi=args.angle_samples,
        radial_extent_factor=args.radial_extent_factor,
        angle_radius=args.angle_radius,
    )
    print("Visualization outputs:")
    for group, group_files in files.items():
        for fmt, path in group_files.items():
            print(f"  {group} ({fmt}): {path}")


if __name__ == "__main__":
    main()
