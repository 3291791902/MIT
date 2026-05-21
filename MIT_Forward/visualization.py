"""
Visualization utilities for MIT forward-solver outputs.

The module writes static PNG figures with Matplotlib and interactive HTML
figures with Plotly.  All tensor inputs are converted to CPU arrays before
plotting, so the functions work with CPU or CUDA solver objects.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLANE_AXES = {
    "x": (0, 1, 2),
    "y": (1, 0, 2),
    "z": (2, 0, 1),
}


def _as_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _ensure_output_dir(output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def _normal_formats(formats: Iterable[str]) -> Tuple[str, ...]:
    normalized = tuple(fmt.lower() for fmt in formats)
    allowed = {"png", "html"}
    invalid = set(normalized) - allowed
    if invalid:
        raise ValueError(f"Unsupported visualization format(s): {sorted(invalid)}")
    return normalized


def _sanitize_value(value: float) -> str:
    if not math.isfinite(float(value)):
        raise ValueError("value must be finite")
    text = f"{value:.6g}".replace("-", "m").replace(".", "p")
    return text


def _plotly_go():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - handled at runtime.
        raise RuntimeError("Plotly is not installed; HTML visualization is unavailable") from exc
    return go


def _plane_metadata(coord_range, plane: str, value: float, n: int, device: str):
    if n < 1:
        raise ValueError("n must be a positive integer")
    plane = plane.lower()
    if plane not in PLANE_AXES:
        raise ValueError("plane must be one of 'x', 'y', or 'z'")
    fixed_axis, axis_u, axis_v = PLANE_AXES[plane]
    ranges = list(coord_range)
    u = torch.linspace(ranges[axis_u][0], ranges[axis_u][1], n, device=device)
    v = torch.linspace(ranges[axis_v][0], ranges[axis_v][1], n, device=device)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")
    points = torch.zeros((n * n, 3), dtype=torch.float32, device=device)
    points[:, fixed_axis] = float(value)
    points[:, axis_u] = grid_u.flatten()
    points[:, axis_v] = grid_v.flatten()
    labels = ("xyz"[axis_u], "xyz"[axis_v])
    u_min, u_max = float(ranges[axis_u][0]), float(ranges[axis_u][1])
    v_min, v_max = float(ranges[axis_v][0]), float(ranges[axis_v][1])
    if n > 1:
        du = (u_max - u_min) / (n - 1)
        dv = (v_max - v_min) / (n - 1)
        extent = (u_min - 0.5 * du, u_max + 0.5 * du, v_min - 0.5 * dv, v_max + 0.5 * dv)
    else:
        extent = (u_min, u_max, v_min, v_max)
    return points, grid_u, grid_v, labels, extent, axis_u, axis_v


def sample_slice_points(
    coord_range,
    plane: str = "z",
    value: float = 0.0,
    n: int = 64,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Return an (n*n, 3) tensor of points on a coordinate-aligned slice.

    coord_range uses the project convention
    ((x_min, x_max), (y_min, y_max), (z_min, z_max)).
    """
    points, *_ = _plane_metadata(coord_range, plane, value, n, device)
    return points


def _plot_heatmap_png(
    values: np.ndarray,
    extent,
    labels: Tuple[str, str],
    title: str,
    colorbar_label: str,
    path: Path,
    quiver_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
):
    fig, ax = plt.subplots(figsize=(7.0, 5.8), constrained_layout=True)
    image = ax.imshow(values, origin="lower", extent=extent, aspect="auto", cmap="viridis")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(colorbar_label)
    ax.set_xlabel(f"{labels[0]} [m]")
    ax.set_ylabel(f"{labels[1]} [m]")
    ax.set_title(title)
    if quiver_data is not None:
        grid_u, grid_v, vec_u, vec_v = quiver_data
        ax.quiver(grid_u, grid_v, vec_u, vec_v, color="white", alpha=0.85, scale=None)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_heatmap_html(
    values: np.ndarray,
    grid_u: np.ndarray,
    grid_v: np.ndarray,
    labels: Tuple[str, str],
    title: str,
    colorbar_label: str,
    path: Path,
    quiver_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
):
    go = _plotly_go()
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=grid_u[0, :],
            y=grid_v[:, 0],
            z=values,
            colorscale="Viridis",
            colorbar={"title": colorbar_label},
        )
    )
    if quiver_data is not None:
        qu, qv, vu, vv = quiver_data
        scale = np.nanmax(np.sqrt(vu ** 2 + vv ** 2))
        if np.isfinite(scale) and scale > 0:
            length = 0.035 * max(np.max(grid_u) - np.min(grid_u), np.max(grid_v) - np.min(grid_v))
            vu = vu / scale * length
            vv = vv / scale * length
            x_lines = []
            y_lines = []
            for x0, y0, dx, dy in zip(qu.flatten(), qv.flatten(), vu.flatten(), vv.flatten()):
                x_lines.extend([x0, x0 + dx, None])
                y_lines.extend([y0, y0 + dy, None])
            fig.add_trace(go.Scatter(x=x_lines, y=y_lines, mode="lines", line={"color": "white", "width": 1}))
    fig.update_layout(
        title=title,
        xaxis_title=f"{labels[0]} [m]",
        yaxis_title=f"{labels[1]} [m]",
        template="plotly_white",
    )
    fig.write_html(path)


def _write_heatmap(
    values: np.ndarray,
    grid_u: np.ndarray,
    grid_v: np.ndarray,
    extent,
    labels: Tuple[str, str],
    title: str,
    colorbar_label: str,
    stem: str,
    output_dir: Path,
    formats: Sequence[str],
    quiver_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, str]:
    files: Dict[str, str] = {}
    if "png" in formats:
        path = output_dir / f"{stem}.png"
        _plot_heatmap_png(values, extent, labels, title, colorbar_label, path, quiver_data)
        files["png"] = str(path)
    if "html" in formats:
        path = output_dir / f"{stem}.html"
        _plot_heatmap_html(values, grid_u, grid_v, labels, title, colorbar_label, path, quiver_data)
        files["html"] = str(path)
    return files


def plot_sigma_slice(
    sigma_distribution,
    plane: str = "z",
    value: float = 0.0,
    n: int = 64,
    output_dir: str | Path = "outputs/visualization",
    formats: Sequence[str] = ("png", "html"),
) -> Dict[str, str]:
    """Plot a conductivity slice.  Output units are S/m."""
    formats = _normal_formats(formats)
    output_dir = _ensure_output_dir(output_dir)
    points, grid_u, grid_v, labels, extent, *_ = _plane_metadata(
        sigma_distribution.coord_range, plane, value, n, sigma_distribution.device
    )
    sigma = sigma_distribution.interpolate_conductivity(points, out_of_bounds="raise").reshape(n, n)
    stem = f"sigma_{plane.lower()}{_sanitize_value(value)}"
    return _write_heatmap(
        _as_numpy(sigma),
        _as_numpy(grid_u),
        _as_numpy(grid_v),
        extent,
        labels,
        f"Conductivity slice ({plane}={value:g} m)",
        "sigma [S/m]",
        stem,
        output_dir,
        formats,
    )


def _field_quantity(field: torch.Tensor, quantity: str) -> torch.Tensor:
    quantity = quantity.lower()
    if quantity == "magnitude":
        return torch.norm(field, dim=1)
    component_map = {"x": 0, "y": 1, "z": 2}
    if quantity in component_map:
        return field[:, component_map[quantity]]
    raise ValueError("quantity must be 'magnitude', 'x', 'y', or 'z'")


def _quiver_sample(
    grid_u: torch.Tensor,
    grid_v: torch.Tensor,
    field: torch.Tensor,
    axis_u: int,
    axis_v: int,
    n: int,
    max_arrows: int,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if max_arrows <= 0:
        return None
    stride = max(1, int(np.ceil(n / np.sqrt(max_arrows))))
    while ((n + stride - 1) // stride) ** 2 > max_arrows:
        stride += 1
    field_grid = field.reshape(n, n, 3)
    return (
        _as_numpy(grid_u[::stride, ::stride]),
        _as_numpy(grid_v[::stride, ::stride]),
        _as_numpy(field_grid[::stride, ::stride, axis_u]),
        _as_numpy(field_grid[::stride, ::stride, axis_v]),
    )


def plot_current_slice(
    net_J,
    coord_range,
    plane: str = "z",
    value: float = 0.0,
    n: int = 64,
    quantity: str = "magnitude",
    quiver: bool = True,
    max_arrows: int = 20,
    output_dir: str | Path = "outputs/visualization",
    formats: Sequence[str] = ("png", "html"),
) -> Dict[str, str]:
    """
    Plot current-density amplitude on a slice.  Output units are A/m^2.

    When quiver=True, arrows show only the in-plane components of J on the
    selected slice.
    """
    formats = _normal_formats(formats)
    output_dir = _ensure_output_dir(output_dir)
    points, grid_u, grid_v, labels, extent, axis_u, axis_v = _plane_metadata(
        coord_range, plane, value, n, net_J.device
    )
    with torch.enable_grad():
        current = net_J.get_J(points, create_graph=False)
    values = _field_quantity(current, quantity).reshape(n, n)
    quiver_data = _quiver_sample(grid_u, grid_v, current, axis_u, axis_v, n, max_arrows) if quiver else None
    stem = f"J_{quantity}_{plane.lower()}{_sanitize_value(value)}"
    return _write_heatmap(
        _as_numpy(values),
        _as_numpy(grid_u),
        _as_numpy(grid_v),
        extent,
        labels,
        f"Current density {quantity} ({plane}={value:g} m)"
        + (" with in-plane J arrows" if quiver else ""),
        "J [A/m^2]" if quantity == "magnitude" else f"J_{quantity} [A/m^2]",
        stem,
        output_dir,
        formats,
        quiver_data=quiver_data,
    )


def plot_secondary_B_slice(
    solver,
    plane: str = "z",
    value: float = 0.0,
    n: int = 41,
    quantity: str = "z",
    quiver: bool = False,
    max_arrows: int = 18,
    quad_order: int = 2,
    source_chunk_size: int = 32768,
    sensor_chunk_size: int = 512,
    min_distance: Optional[float] = None,
    output_dir: str | Path = "outputs/visualization",
    formats: Sequence[str] = ("png", "html"),
) -> Dict[str, str]:
    """
    Plot secondary magnetic-field amplitude on a slice.  Output units are T.

    The default scalar quantity is B_s,z, not |B_s|.  This is intentional for
    midplane checks of azimuthal/ring currents, where the physical field is
    expected to be dominated by the axial component.  When quiver=True, arrows
    show only the in-plane components of B_s and the title says so explicitly.

    If min_distance is not provided, a half-cell visualization clamp is used to
    avoid singular source/sensor coincidences on slices through the conductor.
    Core Biot-Savart calculations remain unregularized by default.
    """
    formats = _normal_formats(formats)
    output_dir = _ensure_output_dir(output_dir)
    sigma = solver.sigma_distribution
    if min_distance is None:
        min_distance = 0.5 * min(sigma.dx, sigma.dy, sigma.dz)
    points, grid_u, grid_v, labels, extent, axis_u, axis_v = _plane_metadata(
        sigma.coord_range, plane, value, n, solver.device
    )
    B_secondary = solver.get_secondary_B_at_points(
        points,
        quad_order=quad_order,
        source_chunk_size=source_chunk_size,
        sensor_chunk_size=sensor_chunk_size,
        min_distance=min_distance,
    )
    B_plot = B_secondary.real if B_secondary.is_complex() else B_secondary
    values = _field_quantity(B_plot, quantity).reshape(n, n)
    quiver_data = _quiver_sample(
        grid_u,
        grid_v,
        B_plot,
        axis_u,
        axis_v,
        n,
        max_arrows,
    ) if quiver else None
    stem = f"Bs_{quantity}_{plane.lower()}{_sanitize_value(value)}"
    return _write_heatmap(
        _as_numpy(values),
        _as_numpy(grid_u),
        _as_numpy(grid_v),
        extent,
        labels,
        f"Secondary magnetic field B_s,{quantity} ({plane}={value:g} m)"
        + (" with in-plane B_s arrows" if quiver else ""),
        "|B_s| [T]" if quantity == "magnitude" else f"B_s,{quantity} [T]",
        stem,
        output_dir,
        formats,
        quiver_data=quiver_data,
    )


def create_forward_visualization_report(
    solver,
    output_dir: str | Path = "outputs/visualization",
    plane: str = "z",
    current_slice_value: float = 0.0,
    secondary_slice_value: Optional[float] = None,
    n_current: int = 49,
    n_secondary: int = 33,
    quad_order: int = 2,
    formats: Sequence[str] = ("png", "html"),
) -> Dict[str, Dict[str, str]]:
    """Create a compact set of generic conductivity, current, and secondary-field plots."""
    output_dir = _ensure_output_dir(output_dir)
    if secondary_slice_value is None:
        secondary_slice_value = current_slice_value
    files = {
        "sigma": plot_sigma_slice(
            solver.sigma_distribution,
            plane=plane,
            value=current_slice_value,
            n=n_current,
            output_dir=output_dir,
            formats=formats,
        ),
        "current": plot_current_slice(
            solver.net_J,
            solver.sigma_distribution.coord_range,
            plane=plane,
            value=current_slice_value,
            n=n_current,
            quantity="magnitude",
            quiver=True,
            output_dir=output_dir,
            formats=formats,
        ),
        "secondary_B": plot_secondary_B_slice(
            solver,
            plane=plane,
            value=secondary_slice_value,
            n=n_secondary,
            quantity="z",
            quiver=False,
            quad_order=quad_order,
            output_dir=output_dir,
            formats=formats,
        ),
    }
    return files
