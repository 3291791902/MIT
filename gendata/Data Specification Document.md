# MIT Data Specification

## Overview

This document defines the `.pt` files used by `gendata`.
Files are written with `torch.save(payload, path)` and loaded with
`torch.load(path, map_location="cpu", weights_only=False)`.
All physical quantities use SI units.

The project now separates two file types:

- detailed forward-calculation data from `gendata.generator.MITForwardDataGenerator`;
- pure inverse-training data from `gendata.convert_forward_to_training`.

## Detailed Forward Data

Detailed forward data stores the expensive forward-solver result and enough
metadata to derive many different training targets later.

Required top-level keys:

| Key | Type | Meaning |
| --- | --- | --- |
| `format_name` | `str` | Always `"MIT_FORWARD_CALCULATION_DATA"`. |
| `format_version` | `int` | Current value is `1`. |
| `created_at` | `str` | UTC ISO-8601 creation timestamp. |
| `global_metadata` | `dict` | Dataset-wide units, grid, sensor, frequency, solver, and output settings. |
| `sample_ids` | `list[str]` | Sample identifiers in tensor order. Length is `N`. |
| `sensor_values` | `torch.Tensor` | Sensor measurements. Shape depends on `measurement_mode`. |
| `conductivity` | `torch.Tensor` | Full source conductivity grid in S/m, shape `[N, nx, ny, nz]`. |
| `conductivity_mask` | `torch.bool` | Active conductor mask matching `conductivity`. |
| `sample_metadata` | `list[dict]` | Per-sample metadata in tensor order. Length is `N`. |

Optional top-level keys are present only if requested:

| Key | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `secondary_B_vectors_T` | `torch.Tensor` | real: `[N, Ns, 3]`; complex: `[N, Ns, 3, 2]` | Full secondary magnetic field at sensor positions. Complex last dimension is `[real, imag]`. |
| `loss_history` | `list[torch.Tensor]` | each item `[epochs]` | Scalar-potential PINN loss history for each sample. |
| `secondary_field_metadata` | `list[dict]` | length `N` | Biot-Savart integration metadata, excluding the field tensor itself. |
| `auxiliary_points_m` | `torch.Tensor` | `[Na, 3]` | User-requested auxiliary evaluation points. |
| `auxiliary_J_A_per_m2` | `torch.Tensor` | `[N, Na, 3]` | Current density at `auxiliary_points_m`. |
| `auxiliary_primary_B_T` | `torch.Tensor` | `[N, Na, 3]` | Primary magnetic flux density at `auxiliary_points_m`. |
| `auxiliary_secondary_B_T` | `torch.Tensor` | `[N, Na, 3]` | Secondary magnetic flux density at `auxiliary_points_m`. |

`global_metadata` contains at least:

| Key | Type | Meaning |
| --- | --- | --- |
| `units` | `dict` | Unit names for length, conductivity, magnetic flux density, frequency, angular frequency, and current density. |
| `frequency_Hz` | `float` | Excitation frequency in Hz. |
| `omega_rad_per_s` | `float` | Angular frequency. |
| `coord_range_m` | `list[list[float]]` | Full source conductivity-grid bounds `[[xmin,xmax],[ymin,ymax],[zmin,zmax]]`. |
| `grid_size` | `list[int]` | Full source conductivity-grid size `[nx, ny, nz]`. |
| `cell_size_m` | `list[float]` | Source cell size `[dx, dy, dz]`. |
| `sensor_names` | `list[str]` | Sensor names in tensor order. |
| `sensor_positions_m` | `torch.Tensor` | Sensor positions with shape `[Ns, 3]`. |
| `sensor_directions` | `torch.Tensor` | Unit sensor directions with shape `[Ns, 3]`. |
| `A_distribution` | `dict` | Serializable description of the prescribed vector potential. |
| `solve_config` | `dict` | Arguments used for `EddyCurrentSolver.solve`. |
| `secondary_field_config` | `dict` | Arguments used for secondary-field integration. |
| `dataset_config` | `dict` | Raw output options. |
| `source_grid` | `dict` | Full source conductivity-grid metadata. |
| `measurement_mode` | `str` | Measurement encoding used by `sensor_values`. |
| `user_metadata` | `dict` | User-supplied dataset-level metadata. |

`global_metadata["target"]` is retained as a compatibility alias for
`global_metadata["source_grid"]`.

`global_metadata["A_distribution"]` is descriptive metadata. For grid-backed
vector potentials it records bounds and grid size, but does not embed the full
grid values or mask.

## Pure Training Data

Pure training data is intentionally minimal. It contains only the input tensor
and output tensor needed by inverse models.

Required top-level keys:

| Key | Type | Meaning |
| --- | --- | --- |
| `sensor_values` | `torch.Tensor` | Fixed-sensor measurements, usually shape `[N, Ns]`. |
| `conductivity` | `torch.Tensor` | Conductivity labels in S/m, shape `[N, nx, ny, nz]` after optional crop/resampling. |

No metadata, mask, solver settings, loss history, or secondary-field vectors are
stored in pure training files.

`MIT_Inverse/FCNN.py` supports pure files directly. Since pure files do not
carry `conductivity_mask`, FCNN infers the active mask as `conductivity > 0`.
Since pure files do not carry `sample_ids`, FCNN generates `sample_0000`,
`sample_0001`, and so on for display.

## Sensor Values

Let:

- `N` be the number of samples;
- `Ns` be the number of sensors;
- `p_s` be sensor `s` position;
- `u_s` be sensor `s` unit direction;
- `B_secondary(p_s)` be the secondary magnetic flux density from `MIT_Forward`.

The scalar sensor component is:

```text
sensor_value[n, s] = dot(B_secondary_n(p_s), u_s)
```

Supported raw `measurement_mode` values:

| Value | `sensor_values` dtype | `sensor_values` shape | Meaning |
| --- | --- | --- | --- |
| `real_component` | `torch.float32` | `[N, Ns]` | Real-amplitude secondary-field component in T. |
| `complex_component` | `torch.float32` | `[N, Ns, 2]` | Complex phasor component in T. Last dimension is `[real, imag]`. |
| `real_component_plus_vector` | `torch.float32` | `[N, Ns]` | Same scalar values as `real_component`; `secondary_B_vectors_T` is also saved. |

## Raw To Training Conversion

Use `gendata/convert_forward_to_training.py` to create pure training files:

```powershell
python gendata/convert_forward_to_training.py `
  --input gendata/outputs/single_gaussian_loc_raw.pt `
  --output gendata/outputs/single_gaussian_loc_training.pt `
  --target-bounds -0.010 0.010 -0.008 0.008 -0.011 0.011 `
  --grid-size 16 12 18
```

Conversion rules:

- input may be current raw data (`MIT_FORWARD_CALCULATION_DATA`) or legacy
  training data (`MIT_INVERSE_TRAINING_DATA`);
- output always contains exactly `sensor_values` and `conductivity`;
- if `--target-bounds` is omitted, the full source grid bounds are used;
- if `--grid-size` is omitted, the input conductivity grid size is used;
- if the target bounds or grid size differ from the source, conductivity is
  resampled at target cell centers with trilinear interpolation;
- target bounds must stay inside the source conductivity-grid bounds.

The single-Gaussian location training dataset uses:

```text
target bounds: x=[-0.010, 0.010], y=[-0.008, 0.008], z=[-0.011, 0.011] m
target grid:   [16, 12, 18]
```

These bounds are slightly larger than the conductive cuboid
`x=[-0.008,0.008]`, `y=[-0.006,0.006]`, `z=[-0.009,0.009]`.

## Loading Examples

Pure training data:

```python
import torch

dataset = torch.load("gendata/outputs/single_gaussian_loc_training.pt", map_location="cpu", weights_only=False)
X = dataset["sensor_values"]
y = dataset["conductivity"]
```

Detailed raw data:

```python
import torch

raw = torch.load("gendata/outputs/single_gaussian_loc_raw.pt", map_location="cpu", weights_only=False)
assert raw["format_name"] == "MIT_FORWARD_CALCULATION_DATA"
```

## Legacy Compatibility

Older files with `format_name == "MIT_INVERSE_TRAINING_DATA"` are accepted by
the converter and by FCNN. They may contain metadata, `conductivity_mask`, and
sample IDs, but converted pure training files do not keep those fields.
