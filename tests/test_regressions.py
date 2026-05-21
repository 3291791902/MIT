import math
import tempfile
import unittest

import torch

from gendata.convert_forward_to_training import (
    _normalize_grid_size,
    convert_file,
    convert_payload_to_training,
    resample_conductivity,
)
from MIT_Forward.A_distribution import ADistribution
from MIT_Forward.B_distribution import BDistribution
from MIT_Forward.current_distribution import CurrentDistribution
from MIT_Forward.distribution import Cuboid, Ellipsoid, Sphere
from MIT_Forward.net_psi import NetPsi
from MIT_Forward.secondary_field import SecondaryFieldCalculator
from MIT_Forward.sigma_distribution import SigmaDistribution
from MIT_Forward.solver import EddyCurrentSolver
from MIT_Forward.verify import _UniformBCylinderCurrentNetJ, compute_div_sigma_omega_A
from MIT_Forward.visualization import _plane_metadata, _quiver_sample
from gendata.generator import (
    ConductivityCase,
    DatasetConfig,
    FORWARD_FORMAT_NAME,
    MITForwardDataGenerator,
    SecondaryFieldConfig,
    SensorArray,
    SolveConfig,
    _describe_A_distribution,
    _model_path_for_case,
)


class _Float32NetJ:
    def get_J(self, points, return_complex=False, create_graph=False):
        values = torch.zeros((points.shape[0], 3), dtype=torch.float32, device=points.device)
        values[:, 1] = 1.0
        if return_complex:
            return (-1j) * values.to(torch.complex64)
        return values

    def to(self, device):
        return self


class _ConstantPsi(torch.nn.Module):
    def forward(self, coords):
        return torch.zeros(coords.shape[0], dtype=coords.dtype, device=coords.device)


class RegressionTests(unittest.TestCase):
    def test_grid_size_and_coord_range_are_validated(self):
        with self.assertRaises(ValueError):
            SigmaDistribution(((-1, 1), (-1, 1), (-1, 1)), (2, 0, 2))
        with self.assertRaises(ValueError):
            SigmaDistribution(((1, -1), (-1, 1), (-1, 1)), (2, 2, 2))
        with self.assertRaises(TypeError):
            SigmaDistribution(((-1, 1), (-1, 1), (-1, 1)), (2.5, 2, 2))

    def test_single_point_value_access_returns_unbatched_values(self):
        point = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 2.5)
        self.assertEqual(sigma.get_conductivity_at_point(point).dim(), 0)
        self.assertEqual(tuple(sigma.get_conductivity_at_point(point.unsqueeze(0)).shape), (1,))

        current = CurrentDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        current.set_current_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), (1.0, 2.0, 2.0))
        self.assertEqual(tuple(current.get_current_at_point(point).shape), (3,))
        self.assertEqual(tuple(current.get_current_at_point(point.unsqueeze(0)).shape), (1, 3))
        self.assertEqual(current.get_current_magnitude_at_point(point).dim(), 0)
        self.assertEqual(tuple(current.get_current_magnitude_at_point(point.unsqueeze(0)).shape), (1,))

    def test_interpolate_clamp_and_zero_support_backward(self):
        sigma = SigmaDistribution(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), (2, 2, 2))
        sigma.data = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)

        for out_of_bounds in ("clamp", "zero"):
            points = torch.tensor(
                [[0.25, 0.25, 0.25], [1.2, 0.4, 0.4]],
                dtype=torch.float32,
                requires_grad=True,
            )
            values = sigma.interpolate_conductivity(points, requires_grad=True, out_of_bounds=out_of_bounds)
            values.sum().backward()
            self.assertIsNotNone(points.grad)
            self.assertTrue(torch.isfinite(points.grad).all())

    def test_netpsi_empty_loss_supports_backward(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        net_psi = NetPsi(
            sigma_distribution=sigma,
            A_distribution=ADistribution.from_uniform_B(),
            omega=1.0,
            hidden_layers=[4],
        )
        empty = torch.zeros((0, 3), dtype=torch.float32)
        loss = net_psi.compute_loss(empty, empty, empty)
        self.assertTrue(loss.requires_grad)
        loss.backward()

    def test_netpsi_gauge_loss_backpropagates_to_network_parameters(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        net_psi = NetPsi(
            sigma_distribution=sigma,
            A_distribution=ADistribution.from_uniform_B(),
            omega=1.0,
            hidden_layers=[4],
        )
        with torch.no_grad():
            net_psi.net.layers[-1].bias.fill_(1.0)
        inside = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        empty = torch.zeros((0, 3), dtype=torch.float32)
        loss, components = net_psi.compute_loss(
            inside,
            empty,
            empty,
            beta4=0.0,
            beta5=0.0,
            beta_gauge=1.0,
            return_components=True,
        )
        self.assertGreater(float(components["loss_gauge"]), 0.0)
        loss.backward()
        grad_norm = sum(
            float(param.grad.detach().abs().sum())
            for param in net_psi.net.parameters()
            if param.grad is not None
        )
        self.assertGreater(grad_norm, 0.0)

    def test_netpsi_gradient_returns_zeros_for_input_independent_output(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        net_psi = NetPsi(
            sigma_distribution=sigma,
            A_distribution=ADistribution.from_uniform_B(),
            omega=1.0,
            hidden_layers=[4],
        )
        net_psi.net = _ConstantPsi()
        coords = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)
        self.assertTrue(torch.equal(net_psi.compute_gradient(coords), torch.zeros_like(coords)))

    def test_thin_mask_boundary_normals_do_not_cancel(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (2, 2, 1))
        sigma.set_conductivity_in_mask(torch.ones((2, 2, 1), dtype=torch.bool), 1.0)
        self.assertTrue(torch.all(torch.linalg.norm(sigma.boundary_normals[sigma.boundary_mask], dim=1) > 0))
        self.assertTrue(torch.all(sigma.boundary_normals[:, :, :, 2] != 0))
        points, normals = sigma.get_boundary_points_and_normals()
        self.assertEqual(points.shape[1], 3)
        self.assertTrue(torch.any(normals[:, 2] > 0))
        self.assertTrue(torch.any(normals[:, 2] < 0))

    def test_boundary_mask_jitter_is_tangential_to_normals(self):
        sigma = SigmaDistribution(((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)), (1, 1, 1))
        center = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        normal = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
        sigma.set_boundary_normals_manually(center, normal)

        torch.manual_seed(3)
        points, normals = sigma.sample_boundary_points(1, jitter=True)
        normal_component = torch.sum((points - center) * normals, dim=1)
        self.assertTrue(torch.allclose(normal_component, torch.zeros_like(normal_component), atol=1e-6))

    def test_secondary_field_handles_low_precision_sigma_data(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        sigma.data = sigma.data.half()
        calc = SecondaryFieldCalculator(_Float32NetJ(), sigma)
        sensor = torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float32)
        field = calc.compute_Bs(sensor, quad_order=1)
        self.assertEqual(field.shape, (1, 3))
        self.assertTrue(torch.isfinite(field).all())

    def test_secondary_field_promotes_nonfloating_sigma_data(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        sigma.data = sigma.data.to(torch.int32)
        calc = SecondaryFieldCalculator(_Float32NetJ(), sigma)
        cache = calc.precompute_sources(quad_order=1)
        self.assertEqual(cache["points"].dtype, torch.float32)
        field = calc.compute_Bs(torch.tensor([[2.0, 0.0, 0.0]]), quad_order=1)
        self.assertTrue(torch.isfinite(field).all())

    def test_sensor_array_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            SensorArray([[0.0, 0.0, 0.0]], [[float("nan"), 0.0, 1.0]])
        with self.assertRaises(ValueError):
            SensorArray([[float("inf"), 0.0, 0.0]], [[0.0, 0.0, 1.0]])

    def test_describe_uniform_A_allows_missing_optional_tensors(self):
        info = _describe_A_distribution(ADistribution(mode="uniform_B"))
        self.assertEqual(info["mode"], "uniform_B")
        self.assertNotIn("B_value_T", info)
        self.assertNotIn("origin_m", info)

    def test_A_distribution_function_and_grid_metadata_round_trip(self):
        a_func = ADistribution.from_function(
            lambda points: torch.zeros_like(points),
            coord_range=((0, 1), (0, 1), (0, 1)),
            metadata={"name": "zero"},
        )
        self.assertEqual(a_func.metadata["name"], "zero")
        self.assertEqual(a_func.metadata["coord_range"], ((0, 1), (0, 1), (0, 1)))

        values = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
        a_grid = ADistribution.from_grid(
            ((0, 1), (0, 1), (0, 1)),
            (1, 1, 1),
            values,
            metadata={"source": "test"},
        )
        info = _describe_A_distribution(a_grid)
        self.assertFalse(info["data_serialized"])
        self.assertFalse(info["mask_serialized"])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/A.pt"
            a_grid.save(path)
            loaded = ADistribution.load(path)
            self.assertEqual(loaded.metadata["source"], "test")

    def test_A_distribution_poincare_uniform_B_matches_closed_form(self):
        b_dist = BDistribution(((-1, 1), (-1, 1), (-1, 1)), (2, 2, 2))
        b_dist.set_uniform_B_in_region((0.0, 0.0, 1.0))
        a_dist = ADistribution.from_B_poincare(b_dist, origin=(0.0, 0.0, 0.0), n_quad=4)
        points = torch.tensor([[0.2, -0.1, 0.0], [0.0, 0.3, 0.2]], dtype=torch.float32)
        expected = ADistribution.from_uniform_B().get_A(points)
        self.assertTrue(torch.allclose(a_dist.get_A(points), expected, atol=1e-6))
        a_dist.to("cpu")
        self.assertEqual(a_dist._poincare_nodes.device.type, "cpu")

    def test_A_distribution_poincare_does_not_embed_input_B_distribution(self):
        b_dist = BDistribution(((-1, 1), (-1, 1), (-1, 1)), (2, 2, 2))
        b_dist.set_uniform_B_in_region((0.0, 0.0, 1.0))
        original_device = b_dist.device
        original_data_ptr = b_dist.data.data_ptr()

        a_dist = ADistribution.from_B_poincare(b_dist, origin=(0.0, 0.0, 0.0), n_quad=2, device="cpu")

        self.assertIsNot(a_dist._poincare_B_distribution, b_dist)
        self.assertEqual(b_dist.device, original_device)
        self.assertEqual(b_dist.data.data_ptr(), original_data_ptr)

    def test_solver_accepts_auto_device(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        solver = EddyCurrentSolver(
            sigma_distribution=sigma,
            A_distribution=ADistribution.from_uniform_B(),
            frequency=1.0,
            device="auto",
        )
        self.assertIn(solver.device, {"cpu", "cuda"})

    def test_solver_rejects_empty_conductor_mask(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        solver = EddyCurrentSolver(sigma, ADistribution.from_uniform_B(), frequency=1.0)
        with self.assertRaisesRegex(ValueError, "no active conductor cells"):
            solver.solve(n_epochs_psi=0, verbose=False)

    def test_training_history_returns_copy(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        solver = EddyCurrentSolver(sigma, ADistribution.from_uniform_B(), frequency=1.0)
        solver.training_history["psi_loss"] = [1.0, 2.0]
        history = solver.get_training_history()
        history["psi_loss"].append(3.0)
        history["new_key"] = [4.0]
        self.assertEqual(solver.training_history, {"psi_loss": [1.0, 2.0]})

    def test_netpsi_checkpoint_restores_architecture_metadata_in_solver_loader(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        a_dist = ADistribution.from_uniform_B()
        solver = EddyCurrentSolver(sigma, a_dist, frequency=1.0)
        solver.solve(
            hidden_layers_psi=[8],
            activation="silu",
            input_scale=3.0,
            n_epochs_psi=0,
            verbose=False,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/psi.pt"
            solver.net_psi.save(path)
            loader = EddyCurrentSolver(sigma, a_dist, frequency=1.0)
            loader.load_pretrained_psi(path)
            self.assertEqual(loader.net_psi.hidden_layers, [8])
            self.assertEqual(loader.net_psi.activation, "silu")
            self.assertTrue(math.isclose(loader.net_psi.input_scale, 3.0))

    def test_solver_loader_warns_when_checkpoint_omega_differs(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        a_dist = ADistribution.from_uniform_B()
        solver = EddyCurrentSolver(sigma, a_dist, frequency=1.0)
        solver.solve(hidden_layers_psi=[8], n_epochs_psi=0, verbose=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/psi.pt"
            solver.net_psi.save(path)
            loader = EddyCurrentSolver(sigma, a_dist, frequency=2.0)
            with self.assertWarnsRegex(RuntimeWarning, "omega differs"):
                loader.load_pretrained_psi(path)

    def test_sphere_and_ellipsoid_surface_normals_do_not_crash(self):
        sigma = SigmaDistribution(((-1, 1), (-1, 1), (-1, 1)), (5, 5, 5))
        for shape in [
            Sphere(center=(0.0, 0.0, 0.0), radius=0.75),
            Ellipsoid(center=(0.0, 0.0, 0.0), semi_axes=(0.75, 0.5, 0.6)),
        ]:
            points, normals = shape.get_surface_points_and_normals(sigma.grid_coords, sigma.cell_size)
            self.assertGreater(len(points), 0)
            self.assertTrue(torch.isfinite(normals).all())

    def test_grid_A_curl_is_available_inside_no_grad(self):
        grid_size = (4, 4, 4)
        coord_range = ((-1, 1), (-1, 1), (-1, 1))
        probe = SigmaDistribution(coord_range, grid_size)
        coords = probe.grid_coords.reshape(*grid_size, 3)
        values = torch.zeros((*grid_size, 3), dtype=torch.float32)
        values[..., 0] = -0.5 * coords[..., 1]
        values[..., 1] = 0.5 * coords[..., 0]
        a_dist = ADistribution.from_grid(coord_range, grid_size, values)
        points = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3]], dtype=torch.float32)
        with torch.no_grad():
            curl = a_dist.compute_curl(points)
            div = a_dist.compute_divergence(points)
        self.assertTrue(torch.allclose(curl, torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]), atol=1e-5))
        self.assertTrue(torch.allclose(div, torch.zeros(2), atol=1e-5))

    def test_verify_rejects_function_A_without_autograd_history(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        a_dist = ADistribution.from_function(
            lambda points: torch.zeros((points.shape[0], 3), dtype=points.dtype, device=points.device),
            coord_range=sigma.coord_range,
        )
        points = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "without autograd history"):
            compute_div_sigma_omega_A(sigma, a_dist, 1.0, points)

    def test_shape_boundary_data_is_cleared_between_shapes(self):
        sigma = SigmaDistribution(((-1, 1), (-1, 1), (-1, 1)), (6, 6, 6))
        sigma.set_conductivity_in_shape(Cuboid((-0.9, -0.9, -0.9), (0.9, 0.9, 0.9)), 1.0)
        sigma.delete_value_in_shape(Cuboid((-0.9, -0.9, -0.9), (0.9, 0.9, 0.9)))
        sigma.set_conductivity_in_shape(Cuboid((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2)), 1.0)
        boundary_points, _ = sigma.get_boundary_points_and_normals()
        self.assertGreater(len(boundary_points), 0)
        self.assertTrue(torch.all(torch.abs(boundary_points) <= 0.5))

    def test_uniform_cylinder_complex_current_matches_netj_sign_convention(self):
        net = _UniformBCylinderCurrentNetJ(conductivity=1.0, B0=1.0, frequency=1.0)
        points = torch.tensor([[0.25, 0.5, 0.0]], dtype=torch.float32)
        j_real = net.get_J(points)
        j_complex = net.get_J(points, return_complex=True)
        self.assertTrue(torch.allclose(j_complex, (1j) * j_real.to(j_complex.dtype)))

    def test_netj_complex_current_matches_real_amplitude_convention(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        solver = EddyCurrentSolver(sigma, ADistribution.from_uniform_B(), frequency=1.0)
        solver.solve(hidden_layers_psi=[4], n_epochs_psi=0, verbose=False)
        points = torch.tensor([[0.25, 0.0, 0.0]], dtype=torch.float32)
        j_real = solver.net_J.get_J(points)
        j_complex = solver.net_J.get_J(points, return_complex=True)
        self.assertTrue(torch.allclose(j_complex, (1j) * j_real.to(j_complex.dtype)))

    def test_precomputed_sources_use_compute_dtype_for_float16_sigma(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        sigma.data = sigma.data.half()
        calc = SecondaryFieldCalculator(_Float32NetJ(), sigma)
        cache = calc.precompute_sources(quad_order=1)
        self.assertEqual(cache["points"].dtype, torch.float32)
        calc.compute_Bs(torch.tensor([[2.0, 0.0, 0.0]]), quad_order=1)
        self.assertIs(calc._source_cache, cache)

    def test_visualization_slice_layout_matches_xy_coordinates(self):
        _, grid_u, grid_v, _, extent, _, _ = _plane_metadata(((-1, 2), (-3, 4), (-5, 6)), "z", 0.0, 4, "cpu")
        values = grid_u + 10.0 * grid_v
        self.assertTrue(torch.allclose(values[0, :], grid_u[0, :] + 10.0 * grid_v[0, 0]))
        self.assertTrue(torch.allclose(values[:, 0], grid_u[0, 0] + 10.0 * grid_v[:, 0]))
        for actual, expected in zip(extent, (-1.5, 2.5, -4.166666666666667, 5.166666666666667)):
            self.assertAlmostEqual(actual, expected)

    def test_quiver_sample_respects_max_arrows(self):
        n = 49
        axis = torch.linspace(-1.0, 1.0, n)
        grid_u, grid_v = torch.meshgrid(axis, axis, indexing="xy")
        field = torch.zeros((n * n, 3), dtype=torch.float32)
        quiver = _quiver_sample(grid_u, grid_v, field, 0, 1, n, max_arrows=20)
        self.assertIsNotNone(quiver)
        self.assertLessEqual(quiver[0].size, 20)

    def test_frequency_and_print_every_are_validated(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        with self.assertRaises(ValueError):
            EddyCurrentSolver(sigma, ADistribution.from_uniform_B(), frequency=0.0)
        with self.assertRaises(ValueError):
            EddyCurrentSolver(sigma, ADistribution.from_uniform_B(), frequency=float("nan"))
        solver = EddyCurrentSolver(sigma, ADistribution.from_uniform_B(), frequency=1.0)
        with self.assertRaises(ValueError):
            solver.solve(n_epochs_psi=1, print_every=0, verbose=False)
        with self.assertRaises(ValueError):
            solver.solve(n_epochs_psi=0, loss_scale_psi=float("nan"), verbose=False)

    def test_dataset_and_solve_configs_validate_edge_cases_early(self):
        SolveConfig(use_fixed_dataset=False, fixed_dataset_inside_psi=0, fixed_dataset_boundary_psi=0)
        with self.assertRaises(ValueError):
            SolveConfig(use_fixed_dataset=True, fixed_dataset_inside_psi=0)
        with self.assertRaises(ValueError):
            DatasetConfig(measurement_mode="invalid")
        with self.assertRaises(ValueError):
            DatasetConfig(target_mode="box_region")
        with self.assertRaises(TypeError):
            DatasetConfig(base_seed=1.5)
        with self.assertRaises(ValueError):
            DatasetConfig(auxiliary_points_m=[[float("nan"), 0.0, 0.0]])

    def test_model_path_template_leaves_unknown_placeholders_untouched(self):
        path = _model_path_for_case("psi_{sample_id}_{epoch}_{sample_index}.pt", "case/1", 7, 8)
        self.assertEqual(path, "psi_case_1_{epoch}_7.pt")

    def test_generator_base_seed_restores_torch_rng_state(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        sensors = SensorArray([[2.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])
        generator = MITForwardDataGenerator(
            A_distribution=ADistribution.from_uniform_B(),
            frequency_hz=1.0,
            sensors=sensors,
            solve_config=SolveConfig(n_epochs_psi=0, verbose=False),
            secondary_field_config=SecondaryFieldConfig(quad_order=1),
            dataset_config=DatasetConfig(base_seed=123),
        )

        torch.manual_seed(999)
        before_state = torch.random.get_rng_state()
        with tempfile.TemporaryDirectory() as tmpdir:
            generator.generate([ConductivityCase("case", sigma)], f"{tmpdir}/dataset.pt")
        after_state = torch.random.get_rng_state()
        self.assertTrue(torch.equal(before_state, after_state))

    def test_generator_complex_measurement_saves_secondary_vectors_as_real_imag(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        sensors = SensorArray([[2.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])
        generator = MITForwardDataGenerator(
            A_distribution=ADistribution.from_uniform_B(),
            frequency_hz=1.0,
            sensors=sensors,
            solve_config=SolveConfig(n_epochs_psi=0, hidden_layers_psi=[4], verbose=False),
            secondary_field_config=SecondaryFieldConfig(quad_order=1),
            dataset_config=DatasetConfig(
                measurement_mode="complex_component",
                save_secondary_B_vectors=True,
            ),
            device="cpu",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            payload = generator.generate([ConductivityCase("case", sigma)], f"{tmpdir}/dataset.pt")

        self.assertEqual(tuple(payload["sensor_values"].shape), (1, 1, 2))
        self.assertEqual(tuple(payload["secondary_B_vectors_T"].shape), (1, 1, 3, 2))

    def test_generator_rejects_target_cropping_config(self):
        sigma = SigmaDistribution(((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)), (1, 1, 1))
        sigma.set_conductivity_in_mask(torch.ones((1, 1, 1), dtype=torch.bool), 1.0)
        sensors = SensorArray([[2.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "full-grid raw forward data"):
            MITForwardDataGenerator(
                A_distribution=ADistribution.from_uniform_B(),
                frequency_hz=1.0,
                sensors=sensors,
                solve_config=SolveConfig(n_epochs_psi=0, verbose=False),
                secondary_field_config=SecondaryFieldConfig(quad_order=1),
                dataset_config=DatasetConfig(
                    target_mode="box_region",
                    target_box_bounds_m=((-0.1, 0.1), (-0.1, 0.1), (-0.1, 0.1)),
                ),
            )

    def test_converter_writes_pure_training_data(self):
        payload = {
            "format_name": FORWARD_FORMAT_NAME,
            "global_metadata": {
                "source_grid": {
                    "bounds_m": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
                    "shape": [2, 2, 2],
                }
            },
            "sensor_values": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "conductivity": torch.arange(16, dtype=torch.float32).reshape(2, 2, 2, 2),
            "conductivity_mask": torch.ones((2, 2, 2, 2), dtype=torch.bool),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = f"{tmpdir}/raw.pt"
            output_path = f"{tmpdir}/training.pt"
            torch.save(payload, input_path)
            converted = convert_file(
                input_path,
                output_path,
                target_bounds=((0.25, 0.75), (0.25, 0.75), (0.25, 0.75)),
                grid_size=(1, 1, 1),
            )
            saved = torch.load(output_path, map_location="cpu", weights_only=False)
        self.assertEqual(set(saved.keys()), {"sensor_values", "conductivity"})
        self.assertEqual(tuple(converted["sensor_values"].shape), (2, 2))
        self.assertEqual(tuple(converted["conductivity"].shape), (2, 1, 1, 1))

    def test_converter_trilinear_resampling_matches_linear_field(self):
        source_bounds = ((0.0, 2.0), (0.0, 2.0), (0.0, 2.0))
        axis = torch.tensor([0.5, 1.5], dtype=torch.float32)
        x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
        conductivity = (x + 2.0 * y + 3.0 * z).reshape(1, 2, 2, 2)
        converted = resample_conductivity(
            conductivity,
            source_bounds=source_bounds,
            target_bounds=((0.5, 1.5), (0.5, 1.5), (0.5, 1.5)),
            grid_size=(1, 1, 1),
        )
        self.assertTrue(torch.allclose(converted, torch.tensor([[[[6.0]]]]), atol=1e-6))

    def test_converter_grid_size_rejects_non_integral_values(self):
        with self.assertRaises(TypeError):
            _normalize_grid_size((1.5, 2, 3))
        with self.assertRaises(TypeError):
            _normalize_grid_size((True, 2, 3))

    def test_converter_legacy_full_grid_to_pure_payload(self):
        payload = {
            "format_name": "MIT_INVERSE_TRAINING_DATA",
            "global_metadata": {
                "coord_range_m": [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]],
                "grid_size": [2, 2, 2],
            },
            "sample_ids": ["a"],
            "sensor_values": torch.ones((1, 3)),
            "conductivity": torch.ones((1, 2, 2, 2)),
            "conductivity_mask": torch.ones((1, 2, 2, 2), dtype=torch.bool),
        }
        converted = convert_payload_to_training(payload)
        self.assertEqual(set(converted.keys()), {"sensor_values", "conductivity"})
        self.assertEqual(tuple(converted["conductivity"].shape), (1, 2, 2, 2))

    def test_converter_legacy_flattened_conductivity_uses_grid_metadata(self):
        payload = {
            "format_name": "MIT_INVERSE_TRAINING_DATA",
            "global_metadata": {
                "coord_range_m": [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]],
                "grid_size": [2, 2, 2],
            },
            "sensor_values": torch.ones((1, 3)),
            "conductivity": torch.arange(8, dtype=torch.float32).reshape(1, 8),
        }
        converted = convert_payload_to_training(payload)
        self.assertEqual(tuple(converted["conductivity"].shape), (1, 2, 2, 2))
        self.assertTrue(torch.equal(converted["conductivity"].reshape(1, 8), payload["conductivity"]))

    def test_inverse_training_loads_pure_training_payload_without_mask(self):
        from MIT_Inverse.training import load_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/pure.pt"
            torch.save(
                {
                    "sensor_values": torch.ones((2, 3)),
                    "conductivity": torch.tensor(
                        [
                            [[[0.0, 2.0]]],
                            [[[3.0, 0.0]]],
                        ],
                        dtype=torch.float32,
                    ),
                },
                path,
            )
            x, y, mask, target_shape, payload = load_dataset(path)
        self.assertEqual(tuple(x.shape), (2, 3))
        self.assertEqual(tuple(y.shape), (2, 2))
        self.assertEqual(tuple(mask.shape), (2, 2))
        self.assertEqual(target_shape, (1, 1, 2))
        self.assertEqual(payload["sample_ids"], ["sample_0000", "sample_0001"])

    def test_inverse_training_device_and_sample_id_validation(self):
        from MIT_Inverse.training import load_dataset, select_device

        with self.assertRaisesRegex(ValueError, "device must"):
            select_device("invalid")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/bad_ids.pt"
            torch.save(
                {
                    "sample_ids": ["only_one"],
                    "sensor_values": torch.ones((2, 3)),
                    "conductivity": torch.ones((2, 1, 1, 1)),
                },
                path,
            )
            with self.assertRaisesRegex(ValueError, "sample_ids length"):
                load_dataset(path)

    def test_inverse_training_rejects_raw_forward_payload(self):
        from MIT_Inverse.training import load_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/raw.pt"
            torch.save(
                {
                    "format_name": FORWARD_FORMAT_NAME,
                    "sensor_values": torch.ones((2, 3)),
                    "conductivity": torch.ones((2, 1, 1, 1)),
                },
                path,
            )
            with self.assertRaisesRegex(ValueError, "convert it first"):
                load_dataset(path)

    def test_fcnn_forward_shape_uses_default_architecture_arguments(self):
        from MIT_Inverse.FCNN import FCNN

        model = FCNN(input_dim=3, output_dim=2, hidden_width=4, hidden_depth=1)
        output = model(torch.ones((5, 3), dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (5, 2))

    def test_inverse_training_loads_model_class_dynamically(self):
        from MIT_Inverse.FCNN import FCNN
        from MIT_Inverse.training import load_model_class

        self.assertIs(load_model_class("MIT_Inverse.FCNN:FCNN"), FCNN)
        with self.assertRaisesRegex(ValueError, "module.path:ClassName"):
            load_model_class("MIT_Inverse.FCNN.FCNN")
        with self.assertRaisesRegex(TypeError, "torch.nn.Module"):
            load_model_class("builtins:int")

    def test_inverse_train_cli_parses_powershell_style_model_kwargs(self):
        from MIT_Inverse.train import _json_dict

        self.assertEqual(_json_dict("{hidden_width:8,hidden_depth:1}"), {"hidden_width": 8, "hidden_depth": 1})


if __name__ == "__main__":
    unittest.main()
